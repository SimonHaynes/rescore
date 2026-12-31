"""Test shared instrument classifiers on the same pitch candidates and split."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rescore.transcriber import score_parts as parts
from benchmarks.written_attacks import publish
from benchmarks.written_auxiliary import available
from benchmarks.written_eval import CACHE,WORK,records,reference,save
from benchmarks.written_notes import read_notes
from benchmarks.written_timbre import targets,features,model_path


def data(row):
    path=CACHE/"instrument-study"/(row["audio_sha256"]+".npz")
    if not path.exists():
        notes=read_notes(row)
        ref=reference(row)
        x=features(row,notes,"spatial")
        y=targets(ref,notes)
        times=np.array([[n[k] for k in ("start","end","pitch","odds")] for n in notes])
        nxt=parts.successors(*times[:,:3].T)
        publish(path,x=x,y=y,seconds=times,successor=nxt,nref=len(ref))
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def branch(x,succ):
    prior=np.full(len(x),-1)
    mask=succ>=0
    prior[succ[mask]]=np.flatnonzero(mask)
    adj=np.zeros_like(x)
    adj[mask]+=x[succ[mask]]
    adj[prior>=0]+=x[prior[prior>=0]]
    return np.column_stack((x,adj*.5))


def dataset(rows,context):
    x,y=[],[]
    for row in rows:
        keep=row["y"].any(1)
        block=branch(row["x"],row["successor"]) if context else row["x"]
        x.append(block[keep])
        y.append(row["y"][keep])
    return np.vstack(x),np.vstack(y)


def classify(x,y,context,seed=19,epochs=(8,20,40,75)):
    torch.manual_seed(seed)
    mean=x.mean(0)
    std=x.std(0).clip(.025)
    xx=torch.from_numpy(((x-mean)/std).clip(-6,6))
    yy=torch.from_numpy(y.astype(np.float32))
    print("training",x.shape,seed,flush=True)
    net=nn.Sequential(nn.Linear(x.shape[1],128),nn.SiLU(),nn.Dropout(.22),
                      nn.Linear(128,80),nn.SiLU(),nn.Dropout(.18),nn.Linear(80,y.shape[1]))
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.04)
    dist=nn.BCEWithLogitsLoss()
    for epoch in range(1,max(epochs)+1):
        net.train()
        for idx in torch.randperm(len(x)).split(256):
            loss=dist(net(xx[idx]),yy[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in epochs:
            params={"mean":mean,"std":std,"context":int(context)}
            for k,layer in enumerate((net[0],net[3],net[6])):
                params[f"w{k}"]=layer.weight.detach().numpy().T.copy()
                params[f"b{k}"]=layer.bias.detach().numpy().copy()
            net.eval()
            check=net(xx[:100]).sigmoid().detach().numpy()
            np.testing.assert_allclose(check,parts.neural(x[:100],params),atol=2e-6)
            yield epoch,params


def metric(rows,probs):
    """Fast label screen. Final selections are always scored after XML export."""
    out=[]
    for r,prob in zip(rows,probs,strict=True):
        pitch=r["seconds"][:,2].astype(int)
        bounded=parts.constrain(pitch,prob)
        order=np.argsort(-bounded,axis=1)[:,:2]
        labels=np.take_along_axis(r["y"],order,axis=1)
        second=np.take_along_axis(bounded,order,axis=1)[:,1]
        scores=[]
        for cut in (1.,.45,.35,.28,.2):
            extra=(second>=cut)&(r["seconds"][:,3]>=.5)
            h=labels[:,0].sum()+(labels[:,1]&extra).sum()
            scores.append(200*h/(len(prob)+r["nref"]+extra.sum()))
        out.append(scores)
    return np.mean(out,axis=0).round(3).tolist()


def run(full, final):
    train_rows=records("train","dev") if final else records("train")
    train_rows+=list(available(full))
    train=[data(row) for row in train_rows]
    dev=[] if final else [data(row) for row in records("dev")]
    print(f"{len(train)} train {len(dev)} validation recordings",flush=True)
    stage=("full" if full else "pilot")+("-all" if final else "-dev")
    path=CACHE/"models"
    results={}
    if dev:
        with np.load(model_path("spatial","extended-dev")) as z:
            model=dict(z)
        boosted=[parts.probabilities(r["x"],model,int(model["features"])) for r in dev]
        results["trees"]=metric(dev,boosted)
        print("trees",results["trees"],flush=True)
    for use_context in (False,True):
        x,y=dataset(train,use_context)
        for epoch,params in classify(x,y,use_context):
            name=f"{'neighbors' if use_context else 'local'}-{epoch}"
            publish(path/f"instrument-{stage}-{name}.npz",**params)
            if dev:
                net=[parts.neural(branch(r["x"],r["successor"]) if use_context else r["x"],params) for r in dev]
                mix=[(a+b)/2 for a,b in zip(net,boosted,strict=True)]
                results[name]=metric(dev,net)
                results[name+"+trees"]=metric(dev,mix)
                print(name,results[name],results[name+"+trees"],flush=True)
    save(WORK/f"instruments-{stage}.json",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--final",action="store_true")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
