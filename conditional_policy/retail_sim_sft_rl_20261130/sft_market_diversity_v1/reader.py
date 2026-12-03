"""Read versioned SFT windows and the production decoder's native teacher-forcing batches."""
import sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
PROJECT=OUT.parents[1]
BASE=PROJECT/"retail_sim_sft_rl_return_20261201"
if not BASE.is_dir():BASE=PROJECT/"模拟账户SFT与RL_收益增强_20261201"
PANELS={"train":BASE/"market/panel.npz","pretrain":OUT/"pretrain/panel.npz"}
sys.path.insert(0,str(BASE))
from dataset import sft_sample

SPLITS=("pretrain","train","validation","test")

def read_windows(split):
    if split not in SPLITS:raise ValueError(split)
    folder=OUT/"data"/split
    with np.load(folder/"trajectories.npz") as f:arrays=dict(f)
    arrays["complete_codes"]=np.load(folder/"complete_codes.npz")["tokens"]
    with np.load(PANELS.get(split,PANELS["train"])) as f:panel=dict(f)
    if split in ("pretrain","train"):
        arrays["trade_code_weight"]=np.load(folder/"field_targets.npz")["trade_code_weight"]
    else:arrays["trade_code_weight"]=arrays["action"].astype(np.float32)
    return panel,arrays

def window(panel,arrays,i,start,length):
    if i<0 or i>=len(arrays["group"]):raise IndexError(i)
    sample=sft_sample(panel,arrays,i,start,length)
    sample["trade_code_weight"]=arrays["trade_code_weight"][i,start:start+length]
    return sample

def structure_rows(split, components, seed):
    """One account and slot per distinct training event, in shuffled order."""
    if split not in ("train","pretrain") or components not in (1,2,3):raise ValueError((split,components))
    rng=np.random.default_rng(seed)
    with np.load(OUT/"data"/split/"structure_events.npz") as index:
        selected=rng.permutation(np.flatnonzero(index["count"].clip(max=3)==components))
        offsets=index["offsets"]
        ix=rng.integers(offsets[selected],offsets[selected+1])
        return np.column_stack([index["accounts"][ix],index["group_slot_code"][selected,1]])

def open_native(split, formal_tape=None):
    if split not in SPLITS:raise ValueError(split)
    from build import TEACHER
    sys.path.insert(0,str(TEACHER/"ar_generator"))
    from data import Trajectories,Tape,tensor
    folder=OUT/"data"/split
    if split=="pretrain":
        class EarlierMarket:
            def features(self,days,pools):
                layout=np.load(OUT/"pretrain/layout.npz")
                assert np.array_equal(days,layout["day"]) and np.array_equal(pools,layout["pool"])
                return tensor(np.load(OUT/"pretrain/market_features.npy"))
        tape=EarlierMarket()
        tape.panel=dict(np.load(PANELS["pretrain"]))
    else:tape=formal_tape if formal_tape is not None else Tape()
    corpus=Trajectories(split,tape,folder=folder)
    if split in ("pretrain","train"):
        with np.load(folder/"field_targets.npz") as f:corpus.trade_code_weight=tensor(f["trade_code_weight"])
    else:corpus.trade_code_weight=corpus.a.float()
    return corpus
