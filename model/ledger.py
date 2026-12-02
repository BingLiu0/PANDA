"""Batched portfolio valuation and peak-to-trough drawdown."""
import numpy as np


def drift(w, stock_ratio):
    amount=w.copy()
    amount[:,:-1]*=stock_ratio
    value=amount.sum(1)
    return amount/value[:,None],value


def mark(nav,peak,mdd):
    np.maximum(peak,nav,out=peak)
    np.maximum(mdd,1-nav/peak,out=mdd)
