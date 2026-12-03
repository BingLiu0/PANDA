"""Post-TRADE count prediction. Keep A's original action score and tokenizer."""
from pathlib import Path
import sys
import json
from unittest.mock import patch
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'A_targeted_50'))
from repair_model import FrozenA
from extras import replay
import inference
from structure import CountHead

class MultiPolicy(replay.Policy):
    def __init__(self,arm='multi'):
        self.arm='multi'
        self.base=FrozenA()
        self.old=self.base.policy
        self.front=self.old.front
        self.config=json.loads((HERE/'lock.json').read_text())
        self.count=CountHead(self.config['input']).cuda().eval()
        self.count.load_state_dict(torch.load(HERE/'best.pt',weights_only=True))
        self.last_old=None

    def choose_count(self,r,ix,shape):
        margin,conditional=self.count(r.half())
        return torch.where(margin>=self.config['threshold'],conditional.argmax(1)+2,1)

    @torch.inference_mode()
    def predict(self,batch):
        # The reference action score depends on BOTH original size and original confidence.
        # Run the locked reference first; a new size choice cannot change that decision.
        capture_original=inference.capture
        frozen_inputs=self.front.inputs
        saved={}
        def inputs(args):
            out=frozen_inputs(args)
            saved['assets'],saved['context']=out[:2]
            return out
        def capture(front,args):
            features=capture_original(front,args)
            saved['features']=features
            return features
        with patch.object(self.front,'inputs',side_effect=inputs), patch.object(inference,'capture',capture):
            score,go,original=self.old.sequence(*batch)
        self.last_old=original
        ix=torch.where(go.reshape(-1))[0]
        if not len(ix):
            return score,go,original
        r={k:v.flatten(0,1)[ix] for k,v in saved['features'].items()}
        x,_,_,single,first,second,q,_,_=self.base.base(r)
        size=self.choose_count(x,ix,go.shape)
        out=torch.zeros((len(ix),3),dtype=torch.long,device=ix.device)
        dual=size==2
        out[:,0]=torch.where(dual,first+1+12*(second+1),single+1)
        out[:,1]=torch.where(dual,q.argmax(1),0)
        complex_=size>=3
        if complex_.any():
            sub=ix[complex_]
            votes=F.one_hot(size[complex_]-1,num_classes=11).float()
            out[complex_]=self.front.native._generate(saved['assets'].flatten(0,1)[sub],
                saved['context'].flatten(0,1)[sub],count_logits_override=votes)
        code=original.clone().reshape(-1,3);code[ix]=out
        return score,go,code.reshape_as(original)
