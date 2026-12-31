"""Ablate continuous onset consensus across different pitches in a chord."""

import json
import numpy as np

from rescore.transcriber import score_attacks
from benchmarks.written_eval import CACHE,WORK,attack_metrics,save,mean


def align(at,p,pr,sigma):
    sort=np.argsort(at)
    t=at[sort]
    lo,hi=np.searchsorted(t,[at-2*sigma,at+2*sigma])
    count=hi-lo
    row=np.repeat(np.arange(len(at)),count)
    other=sort[np.repeat(lo-np.cumsum(count)+count,count)+np.arange(len(row))]
    delta=at[other]-at[row]
    w=np.exp(-.5*(delta/sigma)**2)*pr[other]**1.5*(p[other]!=p[row])
    return np.bincount(row,delta*w)/(np.bincount(row,w)+.18+pr*.3)


def evaluate():
    rows=json.loads((WORK/"levels.json").read_text())
    stats={}
    for row in rows:
        if row["split"]=="train":
            continue
        with np.load(CACHE/"timing"/(row["id"]+".npz")) as z:
            p,pr,at,ref=(z[k] for k in ("p","prob","at","ref"))
        truth=[{"start":a,"end":b,"pitch":int(k)} for a,b,k in ref]
        scores=stats.setdefault(row["split"],{})
        keep=score_attacks.select(at,p,pr,at,.28)
        for width in (.025,.045,.065):
            adjust=align(at,p,pr,width)
            for factor in (0.,.5,1.,1.5):
                if factor==0 and width!=.025:
                    continue
                starts=list(zip((at+adjust*factor)[keep],p[keep],strict=True))
                metrics=attack_metrics(truth,starts)
                scores.setdefault(f"{width:.3f}/{factor:.1f}",[]).append(metrics)
    out={k:{name:mean(clips) for name,clips in scores.items()} for k,scores in stats.items()}
    save(WORK/"synchrony.json",out)
    for k,scores in out.items():
        print(k,{name:s["f1"] for name,s in scores.items()})

if __name__=="__main__":
    evaluate()
