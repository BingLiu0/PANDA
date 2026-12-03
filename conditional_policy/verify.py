"""Check the release files and run the original 56-position CUDA regression fixture."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
parser = argparse.ArgumentParser()
parser.add_argument("--files-only", action="store_true")
args = parser.parse_args()
for name, digest in manifest["sha256"].items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Checksum mismatch: {name}")
print(f"Verified {len(manifest['sha256'])} files.")
if args.files_only:
    sys.exit(0)

os.environ["PORTFOLIO_PROJECT"] = str(root)
os.environ["PANDA_PROJECT"] = str(root)
sys.path.insert(0, str((root / manifest["entry"]).parent))
import numpy as np
import torch
from conditional_sft import ConditionalPolicy
torch.set_num_threads(1)
model = ConditionalPolicy()
rng = np.random.default_rng(28119)
b,t = 4,14
market = torch.as_tensor(rng.normal(0,.3,(b,t,10,59)).astype("f4"),device="cuda")
w = torch.as_tensor(rng.dirichlet(np.ones(11),size=(b,t)).astype("f4"),device="cuda")
actions = torch.zeros((b,t),dtype=torch.long,device="cuda")
keys = torch.zeros((b,t,3),dtype=torch.long,device="cuda")
prev = w.clone()
actions[:,::3]=1
keys[:,::3,0]=11
prev[:,::3]=0
prev[:,::3,-1]=1
go,key = model.predict((market,w,actions,keys,prev))
fixture = hashlib.sha256(key.cpu().numpy().astype("<i8").tobytes()+go.cpu().numpy().astype("u1").tobytes()).hexdigest()

if fixture != manifest["fixture"]:
    raise RuntimeError(f"Prediction mismatch: {fixture}")
print(f"Matched {manifest['fixture_steps']} positions: {fixture}")
