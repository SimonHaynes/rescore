"""Test local pulse-count revisions on already cached baseline clocks."""
from __future__ import annotations

import argparse,json
from functools import lru_cache

import numpy as np
from scipy.signal import find_peaks
from scipy.special import expit

from rescore.transcriber import score_bars as bars, score_clock as clock, score_meter as meter
from benchmarks.written_activations import path_for
from benchmarks.written_alignment import accents,metrics
from benchmarks.written_auxiliary import available
from benchmarks.written_eval import CACHE,WORK,records,beat_grid,save
from benchmarks.written_meter import MODEL
from benchmarks.written_meter_eval import prepared


def base(row,model):
    old=CACHE/"meter"/"clocks"/"c651242341a4"/(row["audio_sha256"]+'.npz')
    if old.exists():
        with np.load(old,allow_pickle=False) as data:
            grid=beat_grid(row)
            beats=data["beats"]
            scale=float(data["scale"])
            events=data["events"]
    else:
        grid,scale,beats,events=prepared(row)
    times=np.asarray(grid["raw_downbeats"])
    score=meter.rhythm_scores(events,model)-model["log_prior"]+6*meter.downbeat_scores(times,beats)
    i=score.argmax()
    sig=meter.grouped(meter.LENGTH[i],scale,grid['meter'])
    return beats,sig,meter.OFFSET[i],times


def soft(row):
    with np.load(path_for(row),allow_pickle=False) as data:
        logits=data["downbeat"]
    i=find_peaks(logits, distance=7,height=-3.)[0]
    return i/50,expit(logits[i])


def compare(row,model,full):
    beats,sig,phase,times=base(row,model)
    observation=accents(row)
    size=sig[0]*4/sig[1]
    def assess(b,p,n):
        x=observation.copy()
        x[:,2]=(x[:,2]+p)%(4*x[:,3]/x[:,4])
        a=metrics(x,b,sig)
        return [a['bar_phase'],a['in_phase'],a['stable'],n]
    vals={'base':assess(beats,phase,0)}
    for kind,(t,weights) in [('cues',(times,None)),('soft',soft(row))]:
        for penalty in ([1.0,1.6,2.3,3.2,4.5,6.] if full else [2.3,3.2]):
            b,p,n=bars.revise(beats,t,size,phase,mass=weights,penalty=penalty)
            vals[f"{kind}-{penalty}"]=assess(b,p,n)
    print(row['id'][:19],*[f"{k} {v[0]:.1f}/{v[1]:.1f} {v[3]}" for k,v in vals.items() if k in ('base','soft-2.3','cues-3.2')],flush=True)
    return dict(id=row['id'],scores=vals)


def run(split,tag='pulse',full=False):
    with np.load(MODEL,allow_pickle=False) as archive:model=dict(archive)
    rows=records(split) if split!='auxiliary' else list(available(full=True))
    results=[compare(row,model,full) for row in rows]
    summary={k:np.round(np.mean([r['scores'][k] for r in results],axis=0),3).tolist() for k in results[0]['scores']}
    for k,v in summary.items():print(split,k,*v,flush=True)
    save(WORK/f'bars-{tag}-{split}.json',dict(summary=summary,recordings=results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=('train','dev','auxiliary','transfer'))
    p.add_argument('--tag',default='pulse')
    p.add_argument('--full',action='store_true')
    run(**vars(p.parse_args()))
