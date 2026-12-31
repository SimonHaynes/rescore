"""Separate single-player parts on the written clock, with phrase lookahead."""

from heapq import heappop, heappush
from math import exp

from .score_clock import DIV


def _width(starts, ends):
    """The peak simultaneous count is the minimum possible number of parts."""
    occupied = []
    count = 0
    for start, end in zip(starts, ends, strict=True):
        while occupied and occupied[0] <= start:
            heappop(occupied)
        heappush(occupied, end)
        count = max(len(occupied), count)
    return count


def separate(notes):
    """Keep every interval and choose player assignments over the whole phrase.

    An available desk can always take the next interval. Keep several competing
    assignments until subsequent entries resolve an ambiguous handoff, without
    allowing either performance jitter or a release tail to create a chord.
    """
    ordered = sorted(notes, key=lambda n: (n["tick"], -n["pitch"], -n["length"]))
    if not ordered:
        return []
    starts = [n["tick"] for n in ordered]
    ends = [n["tick"] + n["length"] for n in ordered]
    pitches = [n["pitch"] for n in ordered]
    count = _width(starts, ends)
    if count == 1:
        return [ordered]

    # Each state remembers the most recent event in each part. Paths leading
    # to the same state have the same future options. Retain the cheaper prefix.
    states = {(-1,) * count: (0.0, None)}
    for i, (tick, pitch) in enumerate(zip(starts, pitches, strict=True)):
        successors = {}
        for last, (prior, path) in states.items():
            for desk, j in enumerate(last):
                if j >= 0 and ends[j] > tick:
                    continue
                # Consecutive notes usually trace one line. After a rest the
                # previous pitch loses its influence. Favour the principal desk
                # for a new solo and the upper chair for the higher of a pair.
                close = 0 if j < 0 else exp(-(tick - ends[j]) / DIV)
                leap = 0 if j < 0 else abs(pitch - pitches[j])
                cost = prior + (1 - close) * (0.95 + 0.17 * desk)
                cost += close * (0.09 * leap + 0.20 * max(0, leap - 12))
                for other, k in enumerate(last):
                    if (
                        k >= 0
                        and ends[k] > tick
                        and (desk - other) * (pitch - pitches[k]) > 0
                    ):
                        cost += 0.55
                state = last[:desk] + (i,) + last[desk + 1 :]
                if state not in successors or cost < successors[state][0]:
                    successors[state] = cost, (path, desk)
        # Bound work even for implausibly dense detector output. All paths
        # have the same number of free desks at any given written onset.
        states = dict(sorted(successors.items(), key=lambda item: item[1][0])[:24])

    result = [[] for _ in range(count)]
    _, path = next(iter(states.values()))
    for note in reversed(ordered):
        path, desk = path
        result[desk].append(note)
    for part in result:
        part.reverse()
    return result
