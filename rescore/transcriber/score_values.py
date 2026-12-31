"""Estimate written note values with competing release and continuation evidence."""

import numpy as np
from scipy.ndimage import maximum_filter1d

from . import score_clock as clock
from .evidence import tree_scores
from .score_clock import DIV

# Straight, dotted, tied and triplet values in 48ths of a quarter note.
VALUES = np.array([3, 6, 8, 9, 12, 16, 18, 24, 30, 32, 36, 42, 48, 60, 64, 72,
                   84, 96, 120, 144, 168, 192, 216, 240, 288, 336, 384])


def level(ticks):
    """Strength on the binary metric hierarchy. Tuplets have separate flags."""
    return sum((ticks % step == 0).astype(np.float32) for step in (3, 6, 12, 24, 48, 96))


def positions(notes, beats, method="joint"):
    if method == "joint":
        return clock.quantize(notes, beats)[0]
    if method in ("phrase", "simple", "conservative"):
        width = float(np.clip(.112*np.median(np.diff(beats)), .045, .09))
        ticks, _, _ = clock.quantize(
            notes, beats, width=width, robust=True, persistence=2., prior=1.,
            complexity={"phrase":1., "simple":1.45, "conservative":1.6}[method],
            exposure=1.3 if method=="conservative" else 1.,
        )
        return ticks
    if method != "individual":
        raise ValueError(f"Unknown rhythmic grid {method!r}")
    from .extract import DIV as LEGACY_DIV, snap

    items = [n.copy() for n in notes]
    snap(items, beats)
    return np.array([n["tick"] for n in items]) * (DIV // LEGACY_DIV)


def opening(notes, beats, ticks, bar_ticks):
    """Resolve a rolled or slightly spread single upbeat from the following pulse.

    The tempo before the first attack is poorly observed. Use the next few
    beats to interpret its distance to the downbeat. Keep multi-note runs
    and repeated pitches intact.
    """
    if len(notes)<5 or len(beats)<6:
        return ticks
    first_bar=bar_ticks/DIV
    at=np.array([n["start"] for n in notes])
    boundary=float(clock.beat_seconds(first_bar,beats))
    ref=np.diff(beats)[int(np.ceil(first_bar)):int(np.ceil(first_bar))+8]
    if not len(ref):
        return ticks
    period=float(np.median(ref))
    early=np.flatnonzero(at<boundary-.19*period)
    strong=np.flatnonzero(abs(at-boundary)<=.17*period)
    if not len(early) or not len(strong) or np.ptp(at[early])>min(.14,.2*period):
        return ticks
    if np.any((ticks<bar_ticks)&(np.abs(at-boundary)>.17*period)&(at>=boundary-.19*period)):
        return ticks
    if any(len({notes[i]["pitch"] for i in group})!=len(group) for group in (early,strong)):
        return ticks
    gap=(np.min(at[strong])-np.median(at[early]))/period
    if not .33<gap<1.12:
        return ticks
    following=ticks[(ticks>=bar_ticks)&(ticks<bar_ticks+2*DIV)]
    if len(following)<3:
        return ticks
    unit=24 if np.mean(following%24==0)>=.8 else 12
    pickup=round(gap*DIV/unit)*unit
    if not 0<pickup<=bar_ticks//2:
        return ticks
    corrected=ticks.copy()
    corrected[early]=bar_ticks-pickup
    corrected[strong]=bar_ticks
    return corrected


class ValueEvidence:
    """Shared context so candidate batches see the full recording in both directions."""

    def __init__(self, notes, beats, ticks):
        self.beats = np.asarray(beats)
        self.ticks = np.asarray(ticks)
        self.seconds = np.array([n["start"] for n in notes])
        self.prob = np.array([n["odds"] for n in notes])
        self.pitch = np.array([n["pitch"] - 24 for n in notes])
        self.ends = np.array([[n[k] for k in ("end", "quiet", "release", "silent")] for n in notes])
        self.at, self.group = np.unique(ticks, return_inverse=True)
        self.mass = np.bincount(self.group, self.prob)
        self.weight = np.zeros((len(self.at)+1, 76), np.float32)
        np.maximum.at(self.weight, (self.group, self.pitch), self.prob)
        self.nearby = maximum_filter1d(self.weight, 9, axis=1)
        self.level = np.r_[self.mass, 0.]
        self.gaps = []
        row = np.arange(len(self.at)+1)
        for vote in (self.weight, self.nearby):
            active = vote > .25
            # Skip notes belonging to the same vertical chord.
            ahead = np.minimum.accumulate(np.where(active, row[:, None], len(self.at))[::-1], axis=0)[::-1]
            back = np.maximum.accumulate(np.where(active, row[:, None], -1), axis=0)
            next_id = ahead[self.group + 1, self.pitch]
            prev_id = back[np.maximum(self.group - 1, 0), self.pitch]
            prev_id[self.group == 0] = -1
            self.gaps.extend((
                np.minimum(480, np.r_[self.at, self.at[-1]+480][next_id] - ticks),
                np.minimum(480, ticks - np.r_[self.at, self.at[0]-480][prev_id]),
            ))
        self.gaps.extend((
            np.diff(np.r_[self.at, self.at[-1] + 480])[self.group],
            np.diff(np.r_[self.at[0] - 480, self.at])[self.group],
        ))

    def features(self, ids, *, context=True):
        """Rows are (note, candidate duration) pairs, in that order."""
        start = self.ticks[ids, None]
        pitch = self.pitch[ids, None]
        sec = self.seconds[ids, None]
        length = VALUES[None, :]
        end = start + length
        physical = np.maximum(.02, clock.beat_seconds(end/DIV, self.beats) - sec)
        period = clock.beat_seconds((start + DIV)/DIV, self.beats) - clock.beat_seconds(start/DIV, self.beats)
        cols = [
            length, level(length), level(start), level(end), length % 3 != 0,
            end % 3 != 0, pitch, physical, period, self.mass[self.group[ids], None],
            np.abs(start/DIV - clock.beat_position(sec, self.beats)),
        ]
        for release in self.ends[ids].T:
            sounding = (release[:, None] - sec).clip(.02)
            cols.extend((sounding, physical - sounding, np.log(sounding/physical)))
        if context:
            target = np.searchsorted(self.at, end)
            exact = np.r_[self.at, -1][target] == end
            other = np.where(exact, target, len(self.at))
            cols.extend((
                self.level[other], self.weight[other, pitch], self.nearby[other, pitch],
                self.level[other] / (self.mass[self.group[ids], None] + .1),
                np.minimum(192, np.r_[self.at, self.at[-1]+960][target] - end),
                np.minimum(192, end - self.at[np.maximum(target-1, 0)]),
            ))
            for gap in self.gaps:
                step = gap[ids, None]
                cols.extend((step, length - step, length / step, length == step))
        return np.stack(np.broadcast_arrays(*cols), axis=2).astype(np.float32).reshape(
            len(ids)*len(VALUES), len(cols)
        )


def probabilities(notes, beats, ticks, params, *, context=True):
    if not notes:
        return np.empty((0, len(VALUES)))
    state = ValueEvidence(notes, beats, ticks)
    output = []
    for lo in range(0, len(notes), 512):
        ids = np.arange(lo, min(len(notes), lo+512))
        f = state.features(ids, context=context)
        output.append(tree_scores(f, params).reshape(-1, len(VALUES)))
    return np.vstack(output)


def compatible_endings(ticks, end):
    """Agree on binary or triplet divisions inside each written eighth.

    A release 1/48 of a quarter before the next onset often comes from a
    triplet estimate followed by a binary attack. Let the onset determine
    the subdivision, then use the highest-ranked compatible release.
    """
    count=int(max(ticks,default=0)//24)+1
    binary=np.zeros(count+1,bool)
    triple=np.zeros(count+1,bool)
    binary[ticks[ticks%8!=0]//24]=True
    triple[ticks[ticks%3!=0]//24]=True
    cell=(end//24).clip(0,count)
    return ((~binary[cell]) | (end%3==0)) & ((~triple[cell]) | (end%8==0))


def choose(ticks, probs, total, *, coherent=False):
    """Take the best notatable candidate, allowing mixed binary/tuplet figures."""
    end = ticks[:, None] + VALUES
    # A triplet eighth cannot start at a binary off-sixteenth and end between
    # both grids. Reject that hypothesis here, while alternatives still have
    # probabilities, instead of silently moving one tick in the exporter.
    fit = (end <= total) & ((end % 3 == 0) | ((end % 8 == 0) & (ticks[:,None] % 8 == 0)))
    if coherent:
        valid = fit & compatible_endings(ticks,end)
        fit = np.where(valid.any(axis=1)[:,None],valid,fit)
    restricted = np.where(fit, probs, -1.)
    duration = VALUES[np.argmax(restricted, axis=1)]
    return np.where(fit.any(1), duration, total - ticks)
