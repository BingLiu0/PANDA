"""Build the 59 market features for each of the ten ordered stock slots."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import numpy as np
import torch
from torch.nn.functional import layer_norm
from safetensors.torch import load_file
from kronos_runtime.model import Kronos, KronosTokenizer

class MarketEncoder:
    def __init__(self):
        root=Path(__file__).resolve().parent/'pretrained'
        def load(cls,name):
            d=root/name
            model=cls(**json.loads((d/'config.json').read_text()))
            model.load_state_dict(load_file(str(d/'model.safetensors')),strict=True)
            return model.cuda().eval().requires_grad_(False)
        self.kronos=load(Kronos,'Kronos-base')
        self.tokenizer=load(KronosTokenizer,'Kronos-Tokenizer-base')
        proj=np.random.default_rng(7821).normal(0,1/np.sqrt(1664),(1664,48)).astype('f4')
        self.projection=torch.as_tensor(proj,device='cuda')

    @torch.inference_mode()
    def encode(self,bars,bar_start_unix,visible_prices):
        bars=np.asarray(bars,dtype=np.float64)
        if bars.ndim!=4 or bars.shape[1:]!=(10,32,6) or len(bars)==0:
            raise ValueError('Expected [batch,10,32,6] five-minute OHLC, volume and traded value')
        n=len(bars)
        times=np.asarray(bar_start_unix)
        if times.shape==(32,): times=np.broadcast_to(times,(n,32))
        if times.shape!=(n,32) or times.dtype.kind not in 'iu' or (np.diff(times,axis=1)<=0).any():
            raise ValueError('Expected 32 increasing Unix timestamps (seconds) per account')
        vis=np.asarray(visible_prices,dtype=float)
        if vis.shape!=(n,10) or not np.isfinite(vis).all() or (vis<=0).any():
            raise ValueError('Expected positive visible prices [batch,10]')
        if not np.isfinite(bars).all() or (bars[...,:4]<=0).any() or (bars[...,4:]<0).any() or (bars[:,:,-1,4]<=0).any():
            raise ValueError('Missing or invalid OHLCVA window')
        c=bars[...,3];v=bars[...,4];changes=np.diff(np.log(c),axis=-1)
        ret=np.log(vis[:,:,None]/c[:,:,[ -1,-2,-4,-8,-16,-32]])*100
        other=np.stack([changes.std(-1)*100,changes[:,:,-8:].std(-1)*100,
            np.log(c[:,:,-1]/c.max(-1))*100,np.log(c[:,:,-1]/c.min(-1))*100,
            np.log(v[:,:,-1]/v.mean(-1))],axis=-1)
        tech=np.arcsinh(np.concatenate([ret,other],axis=-1).astype('f4'))
        dates=[datetime.fromtimestamp(int(s),ZoneInfo('America/New_York')) for s in times.ravel()]
        cal=np.array([[d.minute,d.hour,d.weekday(),d.day,d.month] for d in dates],dtype='i8').reshape(n,32,5)
        cal=np.repeat(cal,10,axis=0)
        x=bars.reshape(-1,32,6);x=np.clip((x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-5),-5,5).astype('f4')
        chunks=[]
        for start in range(0,len(x),96):
            sl=slice(start,start+96)
            left,right=self.tokenizer.encode(torch.as_tensor(x[sl],device='cuda'),half=True)
            _,h=self.kronos.decode_s1(left,right,torch.as_tensor(cal[sl],device='cuda'))
            h=h.half().float()
            z=torch.cat((h.mean(1),h[:,-1]),dim=1).half().float()@self.projection
            chunks.append(layer_norm(z,(48,)).cpu().numpy())
        return np.concatenate([tech,np.concatenate(chunks).reshape(n,10,48)],axis=-1)
