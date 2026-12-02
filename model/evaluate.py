"""Evaluate the released PPO policy on every account in a private RL split."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from paths import DATA, PROJECT
from uncapped_policy import Candidates, Policy
from uncapped_rollout import Scenarios
from uncapped_train import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "checkpoints/ppo/best.pt")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_num_threads(1)
    dist.init_process_group("nccl")
    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        actor = Policy().cuda().eval()
        actor.load_state_dict(ckpt["policy"])
        with np.load(DATA / "market/panel.npz") as market:
            scenarios = Scenarios(args.split, dict(market))
        report = evaluate(scenarios, actor, Candidates(), dist.get_rank(), dist.get_world_size())
        if dist.get_rank() == 0:
            print(json.dumps({"best_epoch": ckpt["epoch"], **report}, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
