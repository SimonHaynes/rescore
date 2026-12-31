"""Fit a common musical clock to all players, separately from performance rubato."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded

DIV = 48
SCALES = np.array([.25, 1/3, .5, .75, 1., 1.5, 2., 3., 4.])


def interpolate(values, knots, positions):
    """Linear interpolation and extrapolation for pickups and final releases."""
    values = np.asarray(values)
    knots = np.asarray(knots)
    positions = np.asarray(positions)
    i = np.clip(np.searchsorted(knots, values) - 1, 0, len(knots) - 2)
    a = (values - knots[i]) / (knots[i + 1] - knots[i])
    return positions[i] * (1-a) + positions[i+1] * a


def beat_position(seconds, beats):
    return interpolate(seconds, beats, np.arange(len(beats)))


def beat_seconds(place, beats):
    return interpolate(place, np.arange(len(beats)), beats)


def clusters(notes, width=.055):
    """Group nearby entries without allowing a chain of delays to span a beat."""
    times = np.array([n["start"] for n in notes])
    weight = np.array([n["odds"] for n in notes]).clip(.05, 1)
    order = np.argsort(times, kind="stable")
    group = np.empty(len(times), int)
    left, k = -np.inf, -1
    for i in order:
        if times[i] - left > width:
            k += 1
            left = times[i]
        group[i] = k
    mass = np.bincount(group, weight)
    onset = np.bincount(group, weight * times) / mass
    return group, onset, mass


def periodicity(place, mass, rates=(.5, 1, 1.5, 2, 3, 4, 6, 8)):
    """Fourier concentration of ensemble entries at potential subdivisions."""
    return np.abs(np.exp(2j * np.pi * np.outer(rates, place)) @ mass) / max(.01, mass.sum())


def subdivision(place, mass):
    levels = np.array([1, 2, 3, 4, 6, 8])
    power = periodicity(place, mass, levels)
    return int(levels[np.argmax(power - .055 * np.log2(levels))]), power


def pulse_scale(notes, beats, meter, *, adaptive=False):
    """Choose the number of written quarters represented by a tracked pulse.

    Prefer a rhythm with ordinary eighths and sixteenths. Penalize a clock
    that writes mostly long values in slow music or extremely fine divisions
    in quick music. Triple metre can be heard in whole bars or pairs of beats.
    """
    _, times, mass = clusters(notes)
    place = beat_position(times, beats)
    k, power = subdivision(place, mass)
    period = float(np.median(np.diff(beats)))
    gaps = np.diff(times)
    gaps = gaps[gaps >= .08]
    if not len(gaps):
        return 1.
    length = np.median([n["end"] - n["start"] for n in notes])
    density = period / np.median(gaps)
    if adaptive:
        # Rapid tracked pulses are frequently the written eighths. In a
        # legato texture an even faster ornamental layer can dominate.
        if period < .275:
            return .25 if length >= .19 and power[0] > .65 else .5
        if k == 1 and period <= .32 and length >= .22 and power[0] > .65:
            return .25
        if k == 1 and period > .47 and length > .30 and density < 2:
            return .5
        # A slower underlying clock explains ornamental sixteenths below
        # a sustained line, particularly when every other pulse is weak.
        if (period > .5 and length >= .26 and power[1] > .58
                and power[3] >= .52 and power[0] < .60 and density > 1.55):
            return .5
        if k == 2 and meter == 3 and period < .55 and power[0] < .22 and length < .16:
            return 2.
        if density > 2.7 and period > .53 and length < .24 and k in (2,4,6,8):
            return 2.
        if k in (3,6) and power[2] > max(power[1],power[3]) + .16:
            return 1.5
        return 1.
    if k == 1 and density < 1.2 and length > .55 and period > .6:
        return .5
    if k == 2 and meter == 3 and period < .55 and power[1] >= .45 and power[0] < .32:
        return 2.
    if k in (3, 6) and power[2] > max(power[1], power[3]) + .16:
        return 1.5
    if k >= 4 and density > 2.7 and period >= .55 and length < .21:
        return 2.
    return 1.


def retime(beats, scale):
    """Quarter-note edges at one consistent metrical level."""
    pos = np.arange(int(np.ceil((len(beats) - 1) * scale)) + 1) / scale
    return beat_seconds(pos, beats)


def refine(beats, times, mass, *, loops=4):
    """Iteratively fit a smooth tempo curve through likely beat subdivisions.

    Alternating soft assignment and weighted least squares let attacks on
    either side of a beat refine its location. A prior towards the detector and
    a first-difference penalty prevent unobserved beats from drifting.
    """
    base = np.asarray(beats, dtype=float)
    clock = base.copy()
    n = len(clock)
    if n < 3 or not len(times):
        return clock
    levels = np.array([0, .25, 1/3, .5, 2/3, .75, 1])
    prior = np.array([1, .15, .075, .5, .075, .15, 1])
    weight = np.sqrt(mass.clip(.05, 5))
    for _ in range(loops):
        place = beat_position(times, clock)
        k = np.clip(np.floor(place).astype(int), 0, n-2)
        period = clock[k+1] - clock[k]
        elapsed = (times - clock[k])[:, None]
        err = elapsed - period[:, None] * levels
        sigma = np.minimum(.05, np.maximum(.02, period * .075))
        odds = np.exp(-.5 * (err / sigma[:, None]) ** 2) * prior
        odds /= odds.sum(1, keepdims=True) + .05
        w = weight[:, None] * odds
        r = w * (times[:, None] - base[k, None] * (1-levels) - base[k+1, None] * levels)
        def bin_at(a, i=k):
            return np.bincount(i, a, minlength=n)
        diag = bin_at(w @ (1-levels)**2) + bin_at(w @ levels**2, k+1)
        cross = bin_at(w @ (levels * (1-levels)))
        rhs = bin_at(r @ (1-levels)) + bin_at(r @ levels, k+1)
        diag += .6
        diag[1:] += .7
        diag[:-1] += .7
        cross[:-1] -= .7
        delta = solveh_banded(np.array([diag, cross]), rhs, lower=True)
        bound = .3 * np.minimum(np.diff(base, prepend=-np.inf), np.diff(base, append=np.inf))
        clock = base + np.clip(delta, -bound, bound)
    return clock


def divisions(place, weight, beats, *, exposure=1., complexity=1., persistence=1.,
              robust=False, prior=0.):
    """Select a shared subdivision sequence by Viterbi over the complete piece."""
    levels = np.array([1, 2, 3, 4, 6, 8, 16])
    n = len(beats) - 1
    # Favour common, slow-changing subdivisions. A short fast run can still
    # pay for a finer division through the evidence of several distinct attacks.
    binary = (levels % 3) != 0
    cost = .30 * abs(np.log2(levels[:, None] / levels))
    cost += .46 * (binary[:, None] != binary)
    cost *= persistence
    period = np.diff(beats)
    slot = np.floor(place + .04).astype(int).clip(0, n-1)
    where = place - slot
    position = np.rint(where[:, None] * levels) / levels
    sigma = np.clip(period[slot] * .055, .024, .050)*exposure
    error = (where[:, None] - position) * (period[slot] / sigma)[:, None]
    loss = 3*np.log1p(error**2/3) if robust else np.minimum(error**2, 16)
    local = loss * np.sqrt(weight[:, None].clip(.1, 4))
    if prior:
        tick = np.rint(position*DIV).astype(int)
        local += prior*((tick%24!=0)*.32+(tick%12!=0)*.45+
                        (tick%6!=0)*.66+(tick%3!=0)*.18)
    energy = np.zeros((n, len(levels)))
    np.add.at(energy, slot, local)
    energy += np.array([0., .28, 1.25, .88, 2., 2.25, 3.65])*complexity
    energy += np.maximum(0, .075 * levels / period[:, None] - 1) * 2
    prev = np.zeros(energy.shape, int)
    for i in range(1, n):
        score = energy[i-1, :, None] + cost
        prev[i] = np.argmin(score, axis=0)
        energy[i] += np.min(score, axis=0)
    choice = np.zeros(n, int)
    choice[-1] = np.argmin(energy[-1])
    for i in range(n-2, -1, -1):
        choice[i] = prev[i+1, choice[i+1]]
    step = DIV // levels[choice[slot]]
    ticks = slot * DIV + np.rint(where * DIV / step).astype(int) * step
    return ticks.clip(0, n * DIV - 3), step


def quantize(notes, beats, *, width=.055, **options):
    """Return the onset, subdivision and continuous release on a 48-tick grid."""
    indices, onset, mass = clusters(notes,width)
    ticks, step = divisions(beat_position(onset, beats), mass, beats,**options)
    ends = beat_position([n["end"] for n in notes], beats) * DIV
    return ticks[indices], step[indices], ends


def tempo_marks(bar_seconds, quarters, *, change=.14, least_bars=6):
    """Segment log tempo, ignoring isolated fermatas and short accelerations."""
    from scipy.ndimage import median_filter

    lengths = np.diff(bar_seconds)
    if not len(lengths) or np.any(lengths<=0) or quarters<=0:
        raise ValueError("Expected positive measure lengths")
    bpm = 60 * quarters / lengths
    smooth = median_filter(np.log(bpm), 5, mode="nearest")
    n = len(smooth)
    minimum = max(least_bars, int(np.ceil(15 / np.median(lengths))))
    # Dynamic program over possible section boundaries. The segment cost is
    # the least squared error relative to one constant log tempo.
    prefix = np.r_[0.,np.cumsum(smooth)]
    squares = np.r_[0.,np.cumsum(smooth**2)]
    best = np.full(n+1,np.inf)
    previous = np.zeros(n+1,int)
    best[0] = 0.
    fee = np.log1p(change)**2 * minimum
    for j in range(minimum,n+1):
        i = np.arange(j-minimum+1)
        error = squares[j]-squares[i]-(prefix[j]-prefix[i])**2/(j-i)
        choices = best[i]+fee+error
        k = np.argmin(choices)
        best[j], previous[j] = choices[k], k
    segments = []
    end = n
    while end:
        first = int(previous[end])
        segments.append([first,int(round(np.median(bpm[first:end])))])
        end = first
    marks = []
    for bar, rate in reversed(segments):
        if not marks or abs(np.log(rate/marks[-1][1])) >= np.log1p(change):
            marks.append([bar,max(1,rate)])
    return marks


def signature(grid, scale, requested=None):
    """Choose an economical time signature at the inferred pulse level."""
    if requested:
        return requested
    meter = grid["meter"]
    if scale == 1.5:
        return 6,8
    if scale == .5:
        return (3,8) if meter == 3 else (2,4)
    if scale == 3 or meter == 3:
        return 3,4
    return 4,4


def tempo_unit(numerator, denominator, bpm):
    """Choose one readable conducting unit for the whole movement."""
    if denominator == 2:
        return "half"
    if denominator == 8 and (numerator == 6 or bpm > 88):
        return "dotted-quarter"
    if denominator == 8 or bpm < 48:
        return "eighth"
    if numerator == 3 and bpm >= 210:
        return "dotted-half"
    if numerator in (2, 4) and bpm >= 200:
        return "half"
    return "quarter"


def layout(notes, grid, *, scale=None, meter=None, downbeat=None, fixed=False, tracking=None,
           adaptive=False, meter_model=None, bar_penalty=None, reconsider=False):
    """Return quarter edges, bar boundaries and sparse printed tempo indications."""
    raw = np.asarray(grid["beats"],dtype=float)
    if len(raw)<2 or not np.all(np.isfinite(raw)) or np.any(np.diff(raw)<=0):
        raise ValueError("Expected increasing finite beats")
    if not notes:
        raise ValueError("No pitched notes found")
    automatic = scale is None and meter is None and downbeat is None and not fixed
    if scale is None:
        scale = 1. if fixed else pulse_scale(notes,raw,grid["meter"],adaptive=adaptive)
    if not np.isfinite(scale) or not .2 <= scale <= 4.:
        raise ValueError("Quarter notes per tracked beat must be between 0.2 and 4")
    _, t, mass = clusters(notes)
    b = retime(raw,scale)
    if not fixed:
        if tracking is not None:
            from .score_tracking import track
            b = track(t,mass,b,periodic=tracking)
        b = refine(b,t,mass)
    phase=0.
    if meter_model and automatic and reconsider:
        from . import score_meter

        b,scale,(numerator,denominator),phase=score_meter.reconsider(
            notes,grid,b,scale,meter_model,tracking,t,mass
        )
    elif meter_model and not fixed and (meter is None or downbeat is None):
        from .score_meter import infer

        (numerator, denominator), phase = infer(notes, grid, b, scale, meter_model, meter=meter)
    else:
        numerator, denominator = signature(grid,scale,meter)
    size = numerator*4/denominator
    if downbeat is not None:
        phase = float(beat_position(downbeat,b))
    elif bar_penalty is not None and not fixed:
        from .score_bars import revise

        b,phase,_ = revise(b, grid.get("raw_downbeats", []), size, phase, penalty=bar_penalty)
    first = float(beat_position(min(n["start"] for n in notes),b))
    last_on = float(beat_position(max(n["start"] for n in notes),b))
    last_off = float(beat_position(max(n["end"] for n in notes),b))
    offset = phase + np.floor((first-phase+.12)/size)*size
    last = max(last_on+.12, last_off-.06)
    bars = max(1,int(np.ceil((last-offset)/size)))
    # The score clock counts quarters. The audition clock samples denominator
    # beats so that every bar, including 3/8, has exactly numerator entries.
    edges = beat_seconds(offset+np.arange(int(np.ceil(size*bars))+1),b)
    playback = beat_seconds(offset+np.arange(bars*numerator+1)*(4/denominator),b)
    marks = tempo_marks(playback[::numerator],size)
    return edges, {
        "bars": bars, "beats": int(numerator), "beat_type": int(denominator),
        "divisions": DIV, "bpm": marks[0][1], "tempo_marks": marks,
        "tempo_unit": tempo_unit(numerator, denominator, marks[0][1]),
        "beat_durations": np.diff(playback).round(7).tolist(), "origin":float(playback[0]),
        "quarter_notes_per_pulse": float(scale),
    }
