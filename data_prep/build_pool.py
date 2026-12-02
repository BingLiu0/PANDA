"""Generate one independent training-only alternative on the baseline account/date grid."""
import argparse
from pathlib import Path
import numpy as np
from generate import make, ROOT, RNG_SEED

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['sft', 'rl'])
    parser.add_argument('trial', type=int, choices=range(1, 5))
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    stage_seed = RNG_SEED + 10 * (args.stage == 'rl')
    make(args.stage, 'train', 10000, stage_seed, dict(np.load(ROOT / 'market/panel.npz')),
         pool_seed=stage_seed + 8000 + args.trial,
         output_root=args.work / str(args.trial))
