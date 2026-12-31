"""Instrument likelihoods and bidirectional voice continuity for a full score."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.special import expit, softmax

from . import score_clock
from .evidence import tree_scores
from .orchestral import STEP
from ..score.registers import ORCHESTRA

NAMES = tuple(ORCHESTRA)
LOW = np.array([v[1] for v in ORCHESTRA.values()])
HIGH = np.array([v[2] for v in ORCHESTRA.values()])


def register(notes):
    """Relative height in the chord and the local texture, including neighbours."""
    pitch = np.array([n["pitch"] for n in notes])
    at = np.array([n["start"] for n in notes])
    length = np.array([n["end"] - n["start"] for n in notes])
    group, times, mass = score_clock.clusters(notes)
    low = np.full(len(times), 120)
    high = np.zeros(len(times))
    np.minimum.at(low, group, pitch)
    np.maximum.at(high, group, pitch)
    chord = np.zeros((len(times), 128))
    chord[group,pitch] = 1
    below = np.cumsum(chord, axis=1)[group, pitch] - 1
    above = chord.sum(1)[group] - below - 1
    cols = [pitch, pitch-low[group], high[group]-pitch, below, above, length,
            mass[group], chord[group,pitch-12], chord[group,pitch+12]]
    # Time-weighted pitch distribution around the note. A bass entry may be
    # identified by its place within a phrase even when others enter later.
    times = np.r_[times, np.inf]
    for distance in (.36, 1.5):
        a, b = np.searchsorted(times, (at-distance, at+distance))
        counts = np.pad(np.cumsum(chord,axis=0),((1,0),(0,0)))
        active = counts[b]-counts[a]
        total = active.sum(1).clip(1)
        rank = np.cumsum(active,axis=1)[np.arange(len(pitch)),pitch] / total
        center = active @ np.arange(128) / total
        cols.extend([total, rank, center, pitch-center, active[np.arange(len(pitch)),pitch]])
    return np.column_stack(cols).astype(np.float32)


def timbre(notes, maps, x):
    """Harmonic envelope, phase transient and neural sustain cues per entry."""
    pitch = np.array([n["pitch"] - 24 for n in notes], int)
    sec = np.array([n["start"] for n in notes])
    end = np.array([n["end"] for n in notes])
    t = np.array([n["frame"] for n in notes], int)
    slots = maps[t, pitch].astype(np.float32)
    length = np.clip(end-sec,.06,.45)
    positions = sec[:,None] + length[:,None]*np.array([.03,.23,.45,.65,.9])
    indices = np.rint(positions/STEP).astype(int).clip(0,len(x)-1)
    body = x[indices,pitch[:,None]].astype(np.float32)
    partials = np.expm1(body[:,:,4:9])
    share = partials/(partials.sum(2,keepdims=True)+.01)
    # Stable sinusoids have a different attack-to-sustain trajectory than
    # broad-band transients. Include register-independent partial ratios.
    cue = np.column_stack((
        slots, body[:,:,:14].mean(1), body[:,:,:14].std(1),
        body[:,0,14:], body[:,:,14:].mean(1), share.mean(1), share.std(1),
        body[:,-1,3:14]-body[:,0,3:14],
    ))
    return cue.astype(np.float32)


def neural(x,params):
    """Dense instrument network, evaluated without loading a training framework."""
    a=((x-params["mean"])/params["std"]).clip(-6,6)
    for j in range(3):
        a=a@params[f"w{j}"]+params[f"b{j}"]
        if j!=2:
            a=a*expit(a)
    return expit(a)


def probabilities(x, models, n_features, *, notes=None):
    """Independent likelihoods allow simultaneous players at one pitch."""
    scores = []
    for name in NAMES:
        if name+"_trees" not in models:
            scores.append(np.zeros(len(x)))
            continue
        params = {"trees": models[name+"_trees"],"intercept": models[name+"_intercept"]}
        scores.append(tree_scores(x[:, :n_features], params))
    result = np.column_stack(scores)
    if "w0" in models or "g_w0" in models:
        mix = float(models.get("neural_weight", .5))
        if not 0 <= mix <= 1:
            raise ValueError("Instrument network weight must be between 0 and 1")
        if "g_w0" in models:
            from . import score_context

            if notes is None or len(notes) != len(x):
                raise ValueError("Instrument context needs one event per feature row")
            timing = np.array([[n[k] for k in ("start", "end", "pitch", "odds")]
                               for n in notes]).reshape(-1, 4)
            graph = score_context.relations(timing)
            estimate = score_context.predict(x, models, graph)
        else:
            estimate = neural(x, models)
        result = (1 - mix) * result + mix * estimate
    return result


def constrain(pitch, likelihood, allowed=None):
    """Use soft out-of-register penalties so extreme notes are still retained."""
    outside = np.maximum.reduce((LOW[None,:] - pitch[:,None], pitch[:,None] - HIGH[None,:],
                                 np.zeros_like(likelihood)))
    prob = (likelihood + .0001) * np.exp(-1.1*outside)
    if allowed is not None:
        keep = np.array([n in allowed for n in NAMES])
        if not keep.any():
            raise ValueError("No supported orchestral instrument was requested")
        prob[:, ~keep] = 0.
    return prob


def successors(seconds, ends, pitch, prob=None):
    """A global path cover. Each attack can have one predecessor and successor.

    Each row may instead terminate its phrase at a dedicated dummy column.
    A later, better continuation can displace an earlier local choice.
    """
    n = len(seconds)
    if not n:
        return np.array([],int)
    order = np.argsort(seconds, kind="stable")
    t = seconds[order]
    finish = ends[order]
    p = pitch[order]
    first = np.searchsorted(t,t+.05)
    last = np.searchsorted(t,np.maximum(t+.65,finish+.75),side="right")
    count = np.minimum(last-first, 48)
    i = np.repeat(np.arange(n),count)
    j = np.repeat(first-np.cumsum(count)+count,count) + np.arange(len(i))
    gap = t[j] - finish[i]
    leap = np.abs(p[i]-p[j])
    overlap = np.maximum(0,-gap-.04)/np.maximum(.12,finish[i]-t[i])
    costs = .10 * leap + .48*np.maximum(gap,0) + 1.65*overlap + .06*(t[j]-t[i])
    if prob is not None:
        unit = prob[order] / np.linalg.norm(prob[order],axis=1,keepdims=True).clip(.001)
        costs += .72*(1-(unit[i]*unit[j]).sum(1))
    values = np.r_[costs+.001, np.full(n,1.62)]
    mat = csr_matrix((values,(np.r_[i,np.arange(n)],np.r_[j,np.arange(n)+n])), shape=(n,n*2))
    a,b = min_weight_full_bipartite_matching(mat)
    out = np.full(n,-1,int)
    use = b < n
    out[order[a[use]]] = order[b[use]]
    return out


def smooth(notes, evidence, strength=1.):
    """Forward/backward messages on globally matched phrase fragments."""
    at = np.array([n["start"] for n in notes])
    end = np.array([n["end"] for n in notes])
    pitch = np.array([n["pitch"] for n in notes])
    nxt = successors(at, end, pitch, evidence)
    order = np.argsort(at)
    emission = np.log(evidence.clip(1e-12))
    left = np.zeros_like(emission)
    right = np.zeros_like(emission)
    def message(i,j,previous):
        # Reset after silence or large changes of register.
        distance = abs(pitch[i]-pitch[j])
        gap = max(0,at[j]-end[i])
        stay = .92*np.exp(-.09*distance - 2*gap)
        belief = softmax(previous)
        return np.log1p(stay/(1-stay)*len(NAMES)*belief)
    for i in order:
        j = nxt[i]
        if j >= 0:
            left[j] = message(i,j,emission[i]+left[i])
    for i in order[::-1]:
        j = nxt[i]
        if j >= 0:
            right[i] = message(i,j,emission[j]+right[j])
    logits = emission + strength*(left + right)
    return softmax(logits, axis=1)
