"""Ablate the singleton logit bonus after A has already selected TRADE."""
import torch
from multi_policy import MultiPolicy
class NoBiasPolicy(MultiPolicy):
    def choose_count(self,x,ix,shape):
        # Column 81 is the frozen A head's unadjusted logit(two) minus logit(one).
        return 1+(x[:,81].half()>0).long()
