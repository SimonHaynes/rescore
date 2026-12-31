"""Compare competing interpretations of the same tracked pulse offline."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import numpy as np
from rescore.transcriber import score_meter as meter, score_clock as clock, score_tracking
from benchmarks.written_alignment import accents
from benchmarks.written_attacks import publish
from benchmarks.written_auxiliary import available
from benchmarks.written_eval import WORK, CACHE, beat_grid, records, save
from benchmarks.written_meter import MODEL
from benchmarks.written_notes import read_notes


def candidate(notes,grid,scale):
    _,t,w=clock.clusters(notes)
    guide=clock.retime(np.array(grid['beats']),scale)
    tracked=score_tracking.track(t,w,guide,periodic=.25)
    beats=clock.refine(tracked,t,w)
    return beats,meter.aggregate(notes,beats)


def source(row,notes,grid,scale):
    # A reference-free local cache, kept separate from the selection report.
    cached=CACHE/'meter'/'candidates'/'v1'/str(scale)/(row['audio_sha256']+'.npz')
    if not cached.exists():
        beats,events=candidate(notes,grid,scale)
        publish(cached,beats=beats,events=events)
    with np.load(cached,allow_pickle=False) as z:
        return z['beats'],z['events']


def describe(notes,grid,scale,beats,events,model):
    rhythm=meter.rhythm_scores(events,model)-model['log_prior']
    raw_down=grid.get("raw_downbeats",[])
    votes=meter.downbeat_scores(raw_down,beats)
    score=rhythm+6*votes
    best=int(np.argmax(score))
    # Rhythm complexity of individual lines is unknown at this stage.
    # Concentration of ensemble entries indicates how fine a unit is needed.
    q=events[:,0]
    w=np.sqrt(events[:,1])
    power=clock.periodicity(q,w,(.25,1/3,.5,1,2,3,4,6,8))
    rhythm_fit=np.average(np.exp(-.5*((q*4-np.rint(q*4))/.16)**2),weights=w)
    s=np.array([n['start'] for n in notes])
    e=np.array([n['end'] for n in notes])
    durations=clock.beat_position(e,beats)-clock.beat_position(s,beats)
    bpm=60/np.median(np.diff(beats))
    sig=meter.grouped(meter.LENGTH[best],scale,grid['meter'])
    return dict(scale=scale,score=float(score[best]),down=float(votes[best]),bpm=float(bpm),
        phase=float(meter.OFFSET[best]),barsize=float(meter.QUARTERS[best]),
        signature=list(sig),entries=power.tolist(),rhythm_fit=float(rhythm_fit),
        duration=np.quantile(durations,[.1,.25,.5,.75,.9]).tolist(),
        attacks_per_quarter=float(len(q)/max(1.,np.ptp(q))))


def assess(row,models,params,scope):
    notes=read_notes(row,params=params);grid=beat_grid(row)
    scale=clock.pulse_scale(notes,grid['beats'],grid['meter'],adaptive=True)
    options=[scale]
    if scope=='slow':
        if scale!=.5 or 60/np.median(np.diff(grid['beats']))>120:return None
        options.append(1.)
    else:
        options.extend(v for v in (.25,.5,1.,1.5,2.,3.) if v!=scale and .45<=v/scale<=2.2)
    detected=[]
    for factor in options:
        beats,events=source(row,notes,grid,factor)
        detected.append((describe(notes,grid,factor,beats,events,models),beats))
    x=accents(row)
    for profile,beats in detected:
        truth_span=np.ptp(x[:,1])
        audit=clock.beat_position(x[:,0],beats)
        ratio=truth_span/max(.1,np.ptp(audit))
        phase=audit-x[:,2]-profile['phase']
        size=profile['barsize']
        gap=np.abs((phase+size/2)%size-size/2)
        sig=(x[:,3]==profile['signature'][0])&(x[:,4]==profile['signature'][1])
        profile.update(ratio=float(ratio),bar_phase=float(np.mean(sig&(gap<.13))))
    data=[k for k,b in detected]
    print(row['id'][:16],*[f"{v['scale']:.2f} {v['ratio']:.2f} {v['score']:.2f} {v['barsize']} {v['down']:.2f}" for v in data],flush=True)
    return dict(id=row['id'],symphony=row['symphony'],grid=int(grid['meter']),candidates=data)


def run(scope):
    with np.load(MODEL,allow_pickle=False) as f:model=dict(f)
    with np.load(CACHE/'models'/'attacks-control-dev.npz',allow_pickle=False) as f:params=dict(f)
    for split in ('train','dev','auxiliary','transfer'):
        rows=list(available(True)) if split=='auxiliary' else records(split)
        group=[]
        for row in rows:
            value=assess(row,model,params,scope)
            if value is not None:group.append(value)
        save(WORK/f'pulse-{scope}-{split}.json',group)
        print('saved',split,len(group),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scope',choices=('slow','all'))
    run(**vars(p.parse_args()))
