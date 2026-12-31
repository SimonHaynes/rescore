"""Learn the relative strength of candidate barlines on non-target score statistics."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from rescore.transcriber import score_meter as meter
from benchmarks.written_attacks import publish
from benchmarks.written_eval import CACHE
from benchmarks.written_learn import fit
from benchmarks.written_meter_data import OUTPUT

MODEL=CACHE/"models"/"meter-symbolic.npz"

def log_prior(corpus=OUTPUT):
    with np.load(corpus,allow_pickle=False) as z:
        n,d=z["signature"].T
    observed=n*8/d
    return np.log(np.mean(observed[:,None]==meter.LENGTH,axis=0).clip(1e-6))


def perturb(events,rng,noise):
    """Random crop, missed attacks, onset scatter and uncertainty of played durations."""
    x=events.copy()
    if noise:
        crop=rng.uniform(0.,.12,2)
        lo,hi=np.quantile(x[:,0], [crop[0],1.-crop[1]])
        x=x[(x[:,0]>=lo)&(x[:,0]<=hi)]
        retained=rng.uniform(.54,.95)
        count=rng.binomial(x[:,1].astype(int),retained)
        x[:,1]=count
        x[:,2]=np.minimum(count,rng.binomial(x[:,2].astype(int),retained))
        x[:,3]=np.minimum(count,rng.binomial(x[:,3].astype(int),retained))
        x=x[count>0]
        if len(x)<6:return events.copy()
        x[:,0]+=rng.normal(0.,rng.uniform(.025,.085),len(x))
        x=x[np.argsort(x[:,0])]
        x[:,4:]*=rng.lognormal(rng.uniform(-.62,.01),.32,(len(x),1))
        x[:,4:]+=rng.uniform(0.,.09,(len(x),1))
    return x


def descriptors(corpus=OUTPUT, views=3):
    digest=hashlib.sha256(Path(corpus).read_bytes()+Path(meter.__file__).read_bytes()+Path(__file__).read_bytes())
    path=CACHE/"meter"/f"rank-{digest.hexdigest()[:15]}-{views}.npz"
    if not path.is_file():
        with np.load(corpus,allow_pickle=False) as z:
            values,edges,signatures=z['events'],z['index'],z['signature']
        rng=np.random.default_rng(19245)
        matrices=[]; labels=[]
        for i,(a,b) in enumerate(zip(edges,edges[1:])):
            n,d=signatures[i]
            y=((meter.LENGTH==n*8/d)&(meter.PHASE==0))
            for j in range(views):
                sample=perturb(values[a:b],rng,j>0)
                matrices.append(meter.features(sample))
                labels.append(y)
            if i%250==0:print(i,len(signatures),flush=True)
        publish(path, x=np.stack(matrices), y=np.stack(labels))
    with np.load(path,allow_pickle=False) as z:
        return z["x"], z["y"]


def train(views=3, dest=MODEL):
    x,y=descriptors(views=views)
    print("features",x.shape,"labels",int(y.sum()),flush=True)
    target=y.ravel().astype(np.uint8)
    params=fit(x.reshape(len(target),-1),target,iterations=85,leaves=10)
    publish(dest,log_prior=log_prior(),**params)
    print("saved",dest,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views",type=int,default=3)
    parser.add_argument("--dest",type=Path,default=MODEL)
    train(**vars(parser.parse_args()))
