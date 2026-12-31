"""Isolate time-signature and barline errors from free-shift score comparisons."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.signal import find_peaks

from rescore.transcriber import score_clock as clock, score_meter as meter, score_tracking
from benchmarks.written_activations import path_for
from benchmarks.written_alignment import accents
from benchmarks.written_attacks import publish
from benchmarks.written_auxiliary import available
from benchmarks.written_eval import CACHE, WORK, beat_grid, records, save
from benchmarks.written_meter import MODEL
from benchmarks.written_notes import read_notes


def prepared(row):
    """Cache a reference-free rhythmic profile of the recording."""
    grid=beat_grid(row)
    dig=hashlib.sha256()
    for mod in (clock,score_tracking):
        dig.update(Path(mod.__file__).read_bytes())
    weights=CACHE/"models"/"attacks-control-dev.npz"
    dig.update(weights.read_bytes())
    path=CACHE/"meter"/"clocks"/dig.hexdigest()[:12]/(row['audio_sha256']+'.npz')
    if not path.exists():
        with np.load(weights,allow_pickle=False) as params:
            notes=read_notes(row,params=dict(params))
        raw=np.asarray(grid['beats'])
        scale=clock.pulse_scale(notes,raw,grid['meter'],adaptive=True)
        _,t,w=clock.clusters(notes)
        base=clock.retime(raw,scale)
        tracked=score_tracking.track(t,w,base,periodic=.25)
        beats=clock.refine(tracked,t,w)
        events=meter.aggregate(notes,beats)
        publish(path,scale=scale,beats=beats,events=events)
    with np.load(path,allow_pickle=False) as params:
        return grid, float(params['scale']),params['beats'],params['events']


def soft_votes(row,beats):
    path=path_for(row)
    if not path.exists():
        return None
    with np.load(path,allow_pickle=False) as f:
        logits=f["downbeat"]
    peaks=find_peaks(logits, distance=7,height=-3.)[0]
    return meter.downbeat_scores(peaks/50,beats,expit(logits[peaks]))


def evidence(row,model):
    grid,scale,beats,events=prepared(row)
    weights=meter.rhythm_scores(events,model)
    votes=meter.downbeat_scores(grid.get('raw_downbeats',[]),beats)
    soft=soft_votes(row,beats)
    if soft is None:soft=votes
    default=clock.signature(grid,scale)
    baseline=(meter.LENGTH==default[0]*8/default[1])
    old=np.where(baseline,0.,-1e3)-.001*meter.PHASE
    choices={
        'old':old, 'within':old+votes, 'rhythm':weights,
        'audio':votes, 'together':weights+3*votes,
        'logits':weights+3*soft,'strong':weights+6*soft,
        'prior':weights+3*soft+1.2*baseline,
        'balanced':weights-model["log_prior"]+6*votes,
    }
    # Only the evaluation below reads the reference. Each candidate row is
    # measured in its own meter, with no free shift of the chosen barline.
    truth=accents(row)
    pos=clock.beat_position(truth[:,0],beats)
    num,den=truth[:,3],truth[:,4]
    mlen=4*num/den
    phase=truth[:,2]
    compare=pos[:,None]-phase[:,None]-meter.OFFSET
    distance=(compare+mlen[:,None]/2)%mlen[:,None]-mlen[:,None]/2
    signatures=np.array([meter.grouped(n,scale,grid['meter']) for n in meter.LENGTH])
    correct=(signatures[:,0]==num[:,None])&(signatures[:,1]==den[:,None])
    mask=np.mean(correct,axis=0)
    strict=np.mean(correct&(np.abs(distance)<=.13),axis=0)
    ratio=np.ptp(truth[:,1])/max(.01,np.ptp(pos))
    best_idx={k:int(np.argmax(s)) for k,s in choices.items()}
    best_idx['ceiling']=int(np.argmax(strict+.01*mask))
    return dict(id=row['id'],true=[int(num[0]),int(den[0])],scale=scale,bpm=round(60/np.median(np.diff(beats))),
                ratio=round(float(ratio),3),raw=grid['meter'], indices=best_idx,
                meter={k:float(mask[i]) for k,i in best_idx.items()},
                placement={k:float(strict[i]) for k,i in best_idx.items()},
                predicted={k:f'{int(meter.LENGTH[i])}/{int(meter.PHASE[i])}' for k,i in best_idx.items()},
                scores=dict(rhythm=weights.tolist(),beats=votes.tolist(),logits=soft.tolist(),
                            prior=baseline.astype(float).tolist(),correct=mask.tolist(),placement=strict.tolist()))


def run(split,model=MODEL,tag='symbolic',limit=None):
    rows=list(available(full=True)) if split=='auxiliary' else records(split)
    stats=[]
    with np.load(model,allow_pickle=False) as archive:params=dict(archive)
    for j,row in enumerate(rows[:limit]):
        item=evidence(row,params)
        stats.append(item)
        print(row['id'][:10],item['true'],item['bpm'],item['ratio'],*[item['predicted'][k] for k in
              ('old','rhythm','audio','together','logits','prior','ceiling')],flush=True)
        if (j+1)%10==0:save(WORK/f"meter-{tag}-{split}.partial.json",stats)
    summary={k:{metric:round(100*float(np.mean([r[metric][k] for r in stats])),3)
                for metric in ('meter','placement')} for k in stats[0]['meter']}
    for name,v in summary.items():print(split,name,v,flush=True)
    save(WORK/f"meter-{tag}-{split}.json",dict(summary=summary,recordings=stats))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=['train','auxiliary','dev','transfer'])
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--tag",default='symbolic')
    p.add_argument("--limit",type=int)
    run(**vars(p.parse_args()))
