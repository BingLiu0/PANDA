"""Load the selected portfolio checkpoint plus the project-matched validation reader."""
import json
from pathlib import Path
import torch
from fit_shape import model,fit,BASE
from evaluate import validate

def load_selected():
    lock=json.loads((BASE/'shape_selection.json').read_text())
    arm=lock['primary_val_strict']
    selection=lock['arms'][arm]['strict']
    p=BASE if arm=='history' else BASE/arm
    f=p/f"epoch_{selection['epoch']:02}.pt"
    assert fit.digest(f)==selection['sha256']
    ck=torch.load(f,weights_only=True,map_location='cpu')
    m=model(arm);m.load_state_dict(ck['model'],strict=True);m.eval()
    return m,ck['threshold'],selection

if __name__=='__main__':
    m,threshold,selection=load_selected()
    val=fit.open_native('validation',fit.Tape())
    stats=validate(m,val)
    assert abs(stats['threshold']-threshold)<1.e-6
    assert stats['confirmation']['hits']==selection['strict_hits']
    print(f"epoch={selection['epoch']} strict={selection['strict_hits']}/{stats['confirmation']['expert']} threshold={threshold:.6f} sha256={selection['sha256']}")
