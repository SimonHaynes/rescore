"""Phrase-level notation choices for a fully observed performance."""
from __future__ import annotations

import numpy as np

from . import score_clock
from .score_clock import DIV


def returning_tempo(clock):
    """Mark a sustained contrasting tempo and its return without tracking local rubato."""
    if len(clock['tempo_marks'])!=1 or clock['bars']<18:
        return
    bars=np.r_[0.,np.cumsum(clock['beat_durations'])][::clock['beats']]
    size=clock['beats']*4/clock['beat_type']
    minimum=max(6,int(np.ceil(30/np.median(np.diff(bars)))))
    if len(bars)-1<3*minimum:
        return
    changes=score_clock.tempo_marks(bars,size,change=.07,least_bars=minimum)
    if len(changes)!=3 or abs(np.log(changes[-1][1]/changes[0][1]))>.035:
        return
    changes[-1][1]=changes[0][1]
    clock['tempo_marks']=changes
    clock['bpm']=changes[0][1]
    clock['tempo_unit']=score_clock.tempo_unit(clock['beats'],clock['beat_type'],clock['bpm'])


def closing_run(notes, beats, ticks, bar_ticks):
    """Look for a final, progressively slowing single arpeggio ending on a downbeat.

    Repeated notes, a new chord in the middle, a change of direction or a
    stopping point off the downbeat all preclude this interpretation.
    """
    if len(notes)<8 or len(beats)<10:
        return None
    at=np.array([n['start'] for n in notes])
    pitch=np.array([n['pitch'] for n in notes])
    order=np.argsort(at,kind='stable')
    pos=len(order)-1
    direction=0
    while pos>=1 and len(order)-pos<=12:
        i,j=order[pos-1:pos+1]
        step=pitch[j]-pitch[i]
        dt=at[j]-at[i]
        if not (0<abs(step)<=12 and .085<dt<1.7) or (direction and direction*step<0):
            break
        if pos>=2 and at[i]-at[order[pos-2]]<.085:
            break
        direction=step
        pos-=1
    ids=order[pos:]
    if not 5<=len(ids)<=12 or np.ptp(pitch[ids])<10:
        return None
    gaps=np.diff(at[ids])
    ratio=gaps[1:]/gaps[:-1]
    if (ratio.min()<.78 or ratio.max()>1.52 or
            np.median(gaps[-2:])<1.25*np.median(gaps[:2]) or
            np.corrcoef(gaps,np.arange(len(gaps)))[0,1]<.78):
        return None
    first=at[ids[0]]
    q=score_clock.beat_position(first,beats)
    ix=int(q)
    if ix<3:
        return None
    tempo=np.median(np.diff(beats)[max(0,ix-8):ix])
    length=np.median(gaps[:2])/tempo
    values=np.array([12,24,48])
    step=int(values[np.argmin(np.abs(values-length*DIV))])
    if abs(length*DIV/step-1)>.24:
        return None
    start=int(round(q*DIV/step))*step
    end=start+(len(ids)-1)*step
    if end%bar_ticks or start<0 or (pos>0 and np.max(ticks[order[:pos]])>=start):
        return None
    # The independent final release must be later than the run itself.
    last=max(n['end'] for n in notes)
    if last-at[ids[-1]]<tempo:
        return None
    return ids,start,step,end,tempo


def close(notes, beats, ticks, clock):
    """Settle a cadential figure, returning the detected run for the duration pass."""
    size=clock['beats']*4/clock['beat_type']
    bar_ticks=int(size*DIV)
    result=closing_run(notes,beats,ticks,bar_ticks)
    if result is None:
        return beats,ticks,None
    ids,first,step,last,tempo=result
    onset=np.array([notes[i]['start'] for i in ids])
    release=max(n['end'] for n in notes)
    # Let the final chord occupy whole written bars with a fermata. Avoid
    # printing a new empty bar because of a fraction of a beat of decay.
    extra=max(1,int(round((release-onset[-1])/(tempo*size))))
    count=last//bar_ticks+extra
    target=count*size
    old=np.arange(len(beats))
    keep=old<first/DIV
    q=first/DIV+np.arange(len(ids))*step/DIV
    x=np.r_[old[keep],q,target]
    y=np.r_[beats[keep],onset,release]
    if np.any(np.diff(x)<=0) or np.any(np.diff(y)<=0):
        return beats,ticks,None
    total=count*bar_ticks
    fixed=ticks.copy()
    fixed[ids]=np.rint(q*DIV).astype(int)
    if np.any(fixed>=total):
        return beats,ticks,None
    playback=score_clock.interpolate(np.arange(count*clock['beats']+1)*4/clock['beat_type'],x,y)
    revised=score_clock.interpolate(np.arange(int(np.ceil(target))+1),x,y)
    clock['bars']=count
    clock['beat_durations']=np.diff(playback).round(7).tolist()
    clock['tempo_marks']=[m for m in clock['tempo_marks'] if m[0]<count]
    return revised,fixed,(ids,step,first//bar_ticks)


def final_values(notes,ticks,durations,total,run):
    """Keep a held bass and its continuing harmony independent of the moving figure."""
    if run is None:
        return durations
    ids,step,_=run
    stop=notes[ids[-1]]['start']
    release=max(n['end'] for n in notes)
    d=durations.copy()
    sustained=np.array([n['start']<notes[ids[0]]['start'] and n['end']>stop and
                        n.get('quiet',n['end'])>=release-.3 and n['odds']>.45 for n in notes])
    d[sustained]=total-ticks[sustained]
    d[ids[:-1]]=step
    d[ids[-1]]=total-ticks[ids[-1]]
    return d
