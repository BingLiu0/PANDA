from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'simple_trade_50'
sys.path.insert(0, str(OLD))
from common import fit, capture, load_policy, FRONT
from reader import OUT as CORPUS, PANELS
import numpy as np
import torch
def write(name, obj):
    fit.write(ROOT/name, obj)
def panel(split):
    with np.load(PANELS[split]) as z:
        return {k:z[k] for k in ('bars','dates','symbols','lengths','delayed','fill','at_open')}
