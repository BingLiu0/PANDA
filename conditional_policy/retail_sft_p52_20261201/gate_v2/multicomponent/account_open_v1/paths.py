from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT.parents[1] / 'retail_sim_sft_rl_return_20261201'
sys.path[:0] = [str(ROOT),str(ROOT/'deps'),str(DATA),str(DATA/'codec')]
