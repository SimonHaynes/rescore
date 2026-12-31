"""Infer bar length and bar position from the complete sequence of attacks.

The rhythm model sees the same six measurements on acoustic and written
passages. It has no access to titles, movement identities, labels or excerpts
of the work being transcribed. The audio downbeats are a separate observation.
"""
from __future__ import annotations

import numpy as np

from . import score_clock as clock
from .evidence import tree_scores

# Unique bar lengths in quavers. Common and cut time share a bar length, as do
# 3/4 and 6/8. Resolve the beat grouping separately from the bar boundaries.
LENGTHS = (3, 4, 6, 8)
LENGTH = np.repeat(LENGTHS, LENGTHS)
PHASE = np.concatenate([np.arange(n) for n in LENGTHS])
QUARTERS = LENGTH / 2
OFFSET = PHASE / 2


def aggregate(notes, beats):
    """Summarise mass, bass activity, repetition and sustain per attack cluster."""
    group, times, _ = clock.clusters(notes)
    q = clock.beat_position(times, beats)
    onset = np.array([n["start"] for n in notes])
    off = np.array([n["end"] for n in notes])
    duration = (clock.beat_position(off, beats) - clock.beat_position(onset, beats)).clip(.03, 8.)
    pitch = np.array([n["pitch"] for n in notes])
    rows = []
    previous = set()
    order = np.argsort(group, kind="stable")
    cuts = np.r_[0, np.cumsum(np.bincount(group))]
    for j, pos in enumerate(q):
        ids = order[cuts[j]:cuts[j+1]]
        pitches = set(pitch[ids])
        rows.append((pos, len(pitches), sum(p < 55 for p in pitches), len(pitches & previous),
                     np.median(duration[ids]), duration[ids].max()))
        previous = pitches
    return np.asarray(rows, float)


def _activity(events):
    q, count, bass, repeat, typical, longest = events.T
    dt = np.diff(q).clip(0., 4.)
    # Do not grant the first event a guaranteed accent or favour the last note.
    boundary = np.median(dt) if len(dt) else 0.
    return np.stack((np.ones(len(q)), np.sqrt(count), np.sqrt(bass), np.sqrt(repeat),
                     np.sqrt((count-repeat).clip(0.)), np.sqrt(typical.clip(0, 4)),
                     np.sqrt(longest.clip(0, 6)), np.r_[boundary, dt]**.5,
                     np.r_[dt, boundary]**.5, np.sqrt(count*longest.clip(0., 6.))),axis=1)


def features(events):
    """Score every bar-length and half-quarter shift in one feature matrix.

    The density profile exposes regularly strong beats. Periodic correlations
    and neighbouring offsets distinguish a main stress from a secondary beat.
    A global shift only permutes the candidates.
    """
    events = np.asarray(events, dtype=float)
    times = events[:, 0]
    u = np.rint(2*times).astype(int)
    exact = np.exp(-.5*((times-.5*u)/.105)**2)
    strength = _activity(events)
    weights = strength*exact[:,None]
    total = weights.sum(0)
    scale = np.maximum(total, .08*total[0]+1e-5)
    bins = np.zeros((u.max()-u.min()+1, weights.shape[1]))
    np.add.at(bins, u-u.min(), weights)
    centered = bins-bins.mean(0)
    corr = np.zeros((17,bins.shape[1]))
    for lag in range(1,17):
        left,right = centered[:-lag],centered[lag:]
        if len(left)>0:
            norm = np.sqrt(np.sum(left*left,axis=0)*np.sum(right*right,axis=0))
            corr[lag] = (left*right).sum(0)/(norm+.01) * min(1.,len(left)/12)
    # Relative concentration around the binary grid and at compound subdivisions.
    power = clock.periodicity(times, strength[:,1], (.5,1,2,3,4,6))
    all_features=[]
    for n in LENGTHS:
        phase = u%n
        sums = np.zeros((n,weights.shape[1]))
        np.add.at(sums, phase, weights)
        profile = sums*n/scale
        neighbours = .5*(np.roll(profile,1,axis=0)+np.roll(profile,-1,axis=0))
        secondary = np.roll(profile,n//2,axis=0)
        on_beat = .5*(np.roll(profile,2,axis=0)+np.roll(profile,-2,axis=0))
        # Lag-specific correlations provide contrast with multiples and
        # competing metres. Keep the feature order independent of the period.
        level = np.r_[n, power, corr[n], corr[n*2], corr[n//2], corr[max(1,n-2)],
                      corr[n+2], corr[n] - corr[list(LENGTHS)].mean(0),
                      profile.max(0), profile.std(0)]
        novelty = profile-profile.max(0)
        feat = np.column_stack((np.broadcast_to(level,(n,len(level))), profile, novelty,
                                profile-neighbours, profile-secondary, profile-on_beat))
        all_features.append(feat)
    return np.vstack(all_features).astype(np.float32)


def rhythm_scores(events, model):
    p = tree_scores(features(events), model).clip(1e-6,1-1e-6)
    return np.log(p)-np.log1p(-p)


def downbeat_scores(times, beats, mass=None):
    """A broad, bounded accent vote, with no assumption that every bar was found."""
    times=np.asarray(times, dtype=float)
    if not len(times):
        return np.zeros(len(LENGTH))
    mass=np.ones(len(times)) if mass is None else np.asarray(mass,float)
    q = clock.beat_position(times,beats)
    distance = (q[:,None]-OFFSET+QUARTERS/2)%QUARTERS-QUARTERS/2
    agreement = np.exp(-.5*(distance/.14)**2)
    # Chance agreement is higher in short bars.
    chance = np.sqrt(2*np.pi)*.14/QUARTERS
    vote = (mass@agreement/max(.001,mass.sum())-chance)/(1-chance)
    return vote * min(1., mass.sum()/3)


def grouped(n, scale, meter):
    if n == 3:
        return 3,8
    if n == 4:
        return 2,4
    if n == 6:
        return (6,8) if scale==1.5 else (3,4)
    return 4,4


def ranked(notes, grid, beats, scale, model, *, meter=None, weight=6.0):
    """Return the strongest hypothesis, its score and the separate downbeat vote."""
    default = clock.signature(grid,scale,meter)
    if len(notes)<8:
        return default,0.,-np.inf,0.
    events=aggregate(notes,beats)
    if np.ptp(events[:,0])<5:
        return default,0.,-np.inf,0.
    # A collection dominated by common time gives 4/4 a strong head start
    # even before hearing an accent. Compare bar lengths on equal prior odds.
    scores = rhythm_scores(events,model) - model["log_prior"]
    votes = downbeat_scores(grid.get("raw_downbeats",[]),beats)
    scores = scores + weight*votes
    if meter:
        mask=LENGTH==meter[0]*8/meter[1]
        if not mask.any():
            return meter,0.,-np.inf,0.
        scores=np.where(mask,scores,-np.inf)
    best=int(np.argmax(scores))
    return (meter or grouped(LENGTH[best],scale,grid["meter"]),float(OFFSET[best]),
            float(scores[best]),float(votes[best]))


def infer(notes, grid, beats, scale, model, *, meter=None, weight=6.0):
    """Return a signature and the quarter-note offset of its strongest downbeat."""
    return ranked(notes, grid, beats, scale, model, meter=meter, weight=weight)[:2]


def reconsider(notes, grid, beats, scale, model, tracking, times, mass):
    """Compare a very slow binary reading to a four-beat reading of the same bar.

    Keep the original interpretation unless the alternative is substantially
    better supported by both written rhythm and independent audio accents.
    """
    from .score_tracking import track

    sig,phase,score,vote=ranked(notes,grid,beats,scale,model)
    if (sig!=(2,4) or scale!=.5 or np.median(np.diff(beats))<=1.
            or not np.isfinite(score) or len(grid.get("raw_downbeats",[]))<6):
        return beats,scale,sig,phase
    guide=clock.retime(np.asarray(grid["beats"]),1.)
    candidate=clock.refine(track(times,mass,guide,periodic=tracking or 0.,adhesion=1.6),times,mass)
    other,offset,value,agreement=ranked(notes,grid,candidate,1.,model)
    if other==(4,4) and value>score+np.log(10.) and agreement>vote+.1:
        return candidate,1.,other,offset
    return beats,scale,sig,phase
