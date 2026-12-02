"""Build a timezone-aware regular-session panel. Every stored bar has actual prints."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import exchange_calendars as xc
from concurrent.futures import ThreadPoolExecutor

from dataset import ROOT
def build():
    calendar=xc.get_calendar("XNYS")
    schedule=calendar.schedule.loc['2024-05-01':'2026-10-31']
    dates=schedule.index.strftime('%Y-%m-%d').tolist()
    symbols=sorted({s.split('/')[0] for s in (ROOT/'source/available_files.txt').read_text().splitlines()})
    opening=pd.DatetimeIndex(schedule.open).as_unit('s').asi8
    closing=pd.DatetimeIndex(schedule.close).as_unit('s').asi8
    lengths=((closing-opening)//300).astype(int)
    shape=(len(dates),78,len(symbols))
    bars=np.full((*shape,6),np.nan,np.float32)
    fills=np.full(shape,np.nan,np.float32)
    at_open=fills.copy(); delayed=fills.copy()
    counts=np.zeros(shape,np.uint8)
    rawroot=ROOT/'source/minute'
    files=(ROOT/'source/available_files.txt').read_text().splitlines()
    def process(filename):
        file=rawroot/filename
        sym=filename.split('/')[0]
        data=pd.read_csv(file)
        ts=pd.DatetimeIndex(pd.to_datetime(data.t,utc=True)).as_unit('s').asi8
        day=np.searchsorted(opening,ts,side='right')-1
        valid=(day>=0)&(ts<closing[day])&((ts-opening[day])%60==0)
        x=data.loc[valid].copy()
        d=day[valid]
        minute=(ts[valid]-opening[d])//60
        x['key']=d*78+minute//5
        if x.t.duplicated().any() or not x.t.is_monotonic_increasing: raise ValueError(filename)
        ok=(x[['open','high','low','close','vwap']]>0).all(axis=1)&(x.volume>0)&(x.high>=x[['open','low','close']].max(axis=1))&(x.low<=x[['open','close']].min(axis=1))
        y=x.loc[ok].copy()
        y['amount']=y.vwap*y.volume
        group=y.groupby('key',sort=True)
        a=group.agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum','amount':'sum'})
        keys=a.index.to_numpy(); j=symbols.index(sym)
        bars[keys//78,keys%78,j]=a.to_numpy()
        counts[keys//78,keys%78,j]=group.size().to_numpy()
        f=x.loc[ok & (minute%5==1)]
        k=f.key.to_numpy()
        fills[k//78,k%78,j]=f.open
        for offset,column,asset in [(0,'open',at_open),(3,'close',delayed)]:
            selected=x.loc[ok & (minute%5==offset)]
            ix=selected.key.to_numpy()
            asset[ix//78,ix%78,j]=selected[column]
        return (filename,hashlib.sha256(file.read_bytes()).hexdigest())
    with ThreadPoolExecutor(5) as ex:
        hashes=list(ex.map(process,files))
    (ROOT/'source/raw_sha256.txt').write_text(''.join(f'{h}  {f}\n' for f,h in hashes))
    (ROOT / "market").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT/'market/panel.npz',dates=dates,symbols=symbols,bars=bars,fill=fills,count=counts,at_open=at_open,delayed=delayed,opening=opening,lengths=lengths)
    print(len(dates),len(symbols),len(files),np.isfinite(fills).sum(),flush=True)
if __name__=='__main__':build()
