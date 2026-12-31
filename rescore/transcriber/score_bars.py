"""Revise pulse counts using later barlines, without adding printed tempo events."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from . import score_clock as clock


def cues(times, beats, mass=None):
    """Binned downbeat support on a half-quarter lattice."""
    positions = 2 * clock.beat_position(np.asarray(times), beats)
    n = 2 * (len(beats)-1)+1
    center = np.rint(positions).astype(int)
    j = center[:,None] + np.arange(-1,2)
    weight = np.exp(-.5*((positions[:,None]-j)/.275)**2)
    if mass is not None:
        weight *= np.asarray(mass)[:,None]
    valid = (j>=0)&(j<n)
    votes = np.bincount(j[valid],weight[valid],minlength=n)
    return np.minimum(votes,1.)


def bar_path(beats, votes, span, initial, *, penalty=3.2, smooth=.6, anchor=.6):
    """Maximise accent evidence while charging for an inserted or omitted pulse.

    A normal bar advances by span quavers. A persistent change of phase can
    justify a local correction. Compare its physical length with the nearby
    tempo to choose the least disruptive interval for that correction.
    """
    n=len(votes)
    step=np.arange(-span//2,span//2+1)+span
    step=step[(step>=2)&(2*step>=span)]
    delta=step-span
    time=clock.beat_seconds(np.arange(n)*.5,beats)
    period=median_filter(np.diff(time,prepend=time[0]-(time[1]-time[0])),size=span*5+1,mode="nearest")
    where=np.arange(n)[:,None]-step
    earlier=where.clip(0)
    seconds=time[:,None]-time[earlier]
    typical=.5*(period[:,None]+period[earlier])
    ratio=np.log((seconds/typical).clip(.2)/span)
    alternative=ratio-np.log(step/span)
    improvement=np.clip((alternative**2-ratio**2)/.125,-1.,1.)
    cost=(penalty+.45*abs(delta)-smooth*improvement)*(delta!=0)
    cost[where<0]=np.inf
    value=np.full(n,-np.inf)
    back=np.full(n,-1,int)
    value[:span]=votes[:span]+anchor*(np.arange(span)==initial)
    # A batch shorter than the smallest permitted bar has no internal edges.
    for a in range(span,n,int(step[0])):
        i=np.arange(a,min(n,a+step[0]))
        scores=value[earlier[i]]-cost[i]
        best=np.argmax(scores,axis=1)
        value[i]=votes[i]+scores[np.arange(len(best)),best]
        back[i]=earlier[i,best]
    last=np.arange(max(0,n-span),n)
    pos=last[np.argmax(value[last]+anchor*(last%span==initial))]
    idx=[]
    while pos>=0:
        idx.append(pos)
        pos=back[pos]
    return np.asarray(idx[::-1])


def revise(beats, downbeats, size, phase, *, mass=None, penalty=3.2, smooth=.6, anchor=.6):
    """Restore evenly counted *written* measures while retaining rubato for audition."""
    beats=np.asarray(beats,dtype=float)
    span=int(round(size*2))
    if len(beats)<max(16,8*size) or len(downbeats)<6 or span<3:
        return beats,phase,0
    initial=int(round(phase*2))%span
    votes=cues(downbeats,beats,mass)
    path=bar_path(beats,votes,span,initial,penalty=penalty,smooth=smooth,anchor=anchor)
    count=int(np.count_nonzero(np.diff(path)!=span))
    if not count:
        return beats,phase,0
    # Preserve the complete first and last partial bars by linear extension.
    first=float(path[0]/2)
    old=np.r_[first-size,path/2,path[-1]/2+size]
    new=first+np.arange(-1,len(path)+1)*size
    end=round(new[-1]+len(beats)-1-old[-1])
    target=clock.interpolate(np.arange(end+1),new,old)
    return clock.beat_seconds(target,beats),first,count
