"""Written durations from a complete phrase and the sound around each release."""

from __future__ import annotations

import numpy as np

from . import score_clock as clock, score_parts
from .evidence import tree_scores
from .score_clock import DIV
from .score_values import VALUES, ValueEvidence

# The six Dettato heads are on a 20 ms lattice, independent of the FFT hop.
FRAME_SECONDS = .02
VALUE_COLUMNS = 53


class PhraseValues(ValueEvidence):
    """Extend the original value evidence without changing its column order.

    Match the melodic paths once for the recording. A note can then use its
    successor, common chord releases and repeated rhythmic figures even across
    an inference batch boundary. None of the links uses a reference score.
    """

    def __init__(self, notes, beats, ticks, maps):
        super().__init__(notes, beats, ticks)
        if maps is None or maps.ndim != 3 or maps.shape[1:] != (76, 6) or not len(maps):
            raise ValueError("Phrase durations need the recording's six acoustic maps")
        self.maps = maps
        self.successor = score_parts.successors(self.seconds, self.ends[:, 0], self.pitch)
        self.previous = np.full(len(notes), -1, int)
        matched = self.successor >= 0
        self.previous[self.successor[matched]] = np.flatnonzero(matched)

        observed = clock.beat_position(self.ends[:, 0], self.beats) * DIV - self.ticks
        self.observed = observed
        weighted = np.bincount(self.group, self.prob * observed)
        self.group_release = weighted / self.mass.clip(.01)
        self.density = {}
        for span in (DIV, 4 * DIV, 16 * DIV):
            left = np.searchsorted(self.at, self.at - span)
            right = np.searchsorted(self.at, self.at + span, side="right")
            self.density[span] = (right - left)[self.group]
        self.previous_gap = np.r_[480, np.diff(self.at)]
        self.following_gap = np.r_[np.diff(self.at), 480]

    def _acoustics(self, start, end, pitch):
        # Look on both sides of the candidate boundary. The maximum over
        # unison channels makes the feature independent of voice numbering.
        begin = clock.beat_seconds(start / DIV, self.beats)
        stop = clock.beat_seconds(end / DIV, self.beats)

        def sample(seconds, head):
            frame = np.rint(seconds / FRAME_SECONDS).astype(int).clip(0, len(self.maps) - 1)
            return np.maximum(
                self.maps[frame, pitch, head], self.maps[frame, pitch, head + 3]
            ).astype(np.float32)

        hold = [sample(begin + (stop - begin) * f, 1) for f in (.25, .5, .75, 1, 1.25)]
        before, after = sample(stop - .06, 1), sample(stop + .06, 1)
        return [
            *hold, before, after, before - after, sample(stop, 0), sample(stop, 2),
            sample(stop - .06, 2), sample(stop - .12, 2),
        ]

    def features(self, ids, *, context=True):
        basic = super().features(ids, context=context)
        if not context:
            return basic
        start = self.ticks[ids, None]
        length = VALUES[None, :]
        pitch = self.pitch[ids, None]
        observed = self.observed[ids, None]
        cols = [
            self.prob[ids, None], np.log2(length), length + start % DIV == DIV,
            observed, observed / length,
        ]
        for span, density in self.density.items():
            cols.extend((density[ids, None], density[ids, None] * length / span))

        for links in (self.successor, self.previous):
            linked = links[ids]
            active = linked >= 0
            # Mask the sentinel before looking up a missing neighbour.
            linked = np.where(active, linked, ids)
            offset = np.abs(self.ticks[linked] - start[:, 0])
            gap = np.where(active, offset, 480)[:, None].clip(1, 480)
            leap = np.where(active, np.abs(self.pitch[linked] - pitch[:, 0]), 36)
            cols.extend((
                gap, gap - length, gap == length, gap / length, leap[:, None],
                self.prob[linked, None] * active[:, None],
                self.observed[linked, None] * active[:, None] / length,
            ))

        prev = np.where(self.previous[ids] >= 0, self.previous[ids], ids)
        following = np.where(self.successor[ids] >= 0, self.successor[ids], ids)
        cols.append((self.ticks[following] + self.ticks[prev] == start[:, 0] * 2)[:, None])
        for step in (self.previous_gap, self.following_gap):
            gap = step[self.group[ids], None]
            cols.extend((gap == length, gap / length))
        release = self.group_release[self.group[ids], None]
        cols.extend((release, release / length, release - length))

        # Does the same unit recur nearby in the ensemble or this register?
        for factor in (-2, -1, 2, 3):
            other = start + factor * length
            loc = np.searchsorted(self.at, other)
            index = np.where(np.r_[self.at, -1][loc] == other, loc, len(self.at))
            cols.extend((self.level[index], self.nearby[index, pitch]))
        cols.extend(self._acoustics(start, start + length, pitch))
        extra = np.stack(np.broadcast_arrays(*cols), axis=2).astype(np.float32)
        return np.column_stack((basic, extra.reshape(len(basic), len(cols))))


def probabilities(notes, beats, ticks, maps, values, phrase, weight):
    """Combine independent fits before choosing metrically compatible endings."""
    if not 0 <= weight <= 1 or not phrase:
        raise ValueError("Invalid phrase duration model or blend weight")
    if not notes:
        return np.empty((0, len(VALUES)))
    state = PhraseValues(notes, beats, ticks, maps)
    output = []
    for lo in range(0, len(notes), 512):
        ids = np.arange(lo, min(len(notes), lo + 512))
        x = state.features(ids)
        first = tree_scores(x[:, :VALUE_COLUMNS], values)
        second = tree_scores(x, phrase)
        combined = (1 - weight) * first + weight * second
        output.append(combined.reshape(len(ids), len(VALUES)))
    return np.vstack(output)
