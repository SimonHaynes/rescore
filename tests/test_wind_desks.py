from collections import Counter
from copy import deepcopy

from rescore.transcriber.desks import separate
from rescore.transcriber.written import make_parts


def note(tick, length, pitch, *, odds=0.9, tag=None):
    return {
        "tick": tick,
        "length": length,
        "pitch": pitch,
        "start": tick / 48,
        "end": (tick + length) / 48,
        "odds": odds,
        "tag": tag,
    }


def peak_concurrency(notes):
    # Written note intervals are half-open: an ending note frees its voice
    # before an attack at the same tick needs one.
    points = []
    for item in notes:
        points.append((item["tick"] + item["length"], -1))
        points.append((item["tick"], 1))
    active = peak = 0
    for _, delta in sorted(points):
        active += delta
        peak = max(peak, active)
    return peak


def assert_valid_separation(notes, voices):
    assert len(voices) == peak_concurrency(notes)
    assert Counter(id(item) for voice in voices for item in voice) == Counter(
        id(item) for item in notes
    )
    for voice in voices:
        assert voice == sorted(voice, key=lambda item: (item["tick"], item["pitch"]))
        for previous, following in zip(voice, voice[1:]):
            assert previous["tick"] + previous["length"] <= following["tick"]


def test_empty_and_single_note_cases_keep_original_events():
    assert separate([]) == []

    item = note(24, 12, 67, tag="single")
    result = separate([item])

    assert result == [[item]]
    assert result[0][0] is item
    assert_valid_separation([item], result)


def test_separation_is_deterministic_and_does_not_mutate_or_rewrite_notes():
    notes = [
        note(24, 36, 52, odds=0.4, tag="low-a"),
        note(0, 24, 48, tag="low-b"),
        note(12, 24, 72, tag="high-a"),
        note(36, 24, 74, tag="high-b"),
        note(48, 24, 50, tag="low-c"),
        note(60, 24, 76, tag="high-c"),
        note(0, 24, 48, odds=0.3, tag="duplicate"),
    ]
    before = deepcopy(notes)

    first = separate(notes)
    second = separate(notes)

    assert notes == before
    assert [[id(item) for item in voice] for voice in first] == [
        [id(item) for item in voice] for voice in second
    ]
    assert_valid_separation(notes, first)


def test_two_parallel_lines_prefer_stable_low_and_high_registers():
    low = [
        note(tick, 24, pitch, tag=f"low-{pitch}")
        for tick, pitch in zip((0, 24, 48, 72), (48, 50, 52, 53), strict=True)
    ]
    high = [
        note(tick, 24, pitch, tag=f"high-{pitch}")
        for tick, pitch in zip((12, 36, 60, 84), (72, 74, 76, 77), strict=True)
    ]
    notes = [high[2], low[1], high[0], low[3], high[3], low[0], high[1], low[2]]

    voices = separate(notes)

    assert_valid_separation(notes, voices)
    register_lines = sorted(
        [sorted(item["pitch"] for item in voice) for voice in voices],
        key=min,
    )
    assert register_lines == [[48, 50, 52, 53], [72, 74, 76, 77]]


def test_attack_at_another_notes_end_reuses_that_voice():
    notes = [note(0, 24, 48), note(0, 24, 60), note(24, 24, 50)]

    voices = separate(notes)

    assert_valid_separation(notes, voices)
    assert len(voices) == 2
    assert sorted(len(voice) for voice in voices) == [1, 2]


def test_more_than_four_simultaneous_distinct_pitches_gets_enough_voices():
    notes = [note(96, 48, pitch) for pitch in (48, 55, 60, 67, 72, 79)]

    voices = separate(notes)

    assert_valid_separation(notes, voices)
    assert len(voices) == 6
    assert sorted(voice[0]["pitch"] for voice in voices) == [48, 55, 60, 67, 72, 79]


def test_distinct_instrument_unison_survives_a_duplicate_detection():
    group = [
        dict(note(0, 24, 69, odds=0.4), instrument="flute"),
        dict(note(0, 48, 69, odds=0.8), instrument="flute"),
        dict(note(0, 24, 69, odds=0.6), instrument="oboe"),
    ]
    parts, events = make_parts(group, None, player_lines=True)
    assert len(parts) == 2
    assert [(e["instrument"], e["duration"], e["odds"]) for e in events] == [
        ("flute", 1, 0.8),
        ("oboe", 0.5, 0.6),
    ]


def test_player_lines_keep_the_written_intervals_and_respect_a_staff_limit():
    wind = [dict(note(i * 12, 48, 60 + i), instrument="horn") for i in range(3)]
    parts, events = make_parts(wind, None, player_lines=True)
    assert len(parts) == len(events) == 3
    assert all(len(p["lines"]) == 1 for p in parts)
    assert sorted((e["quarter"], e["duration"]) for e in events) == [
        (0, 1), (0.25, 1), (0.5, 1)
    ]
    assert make_parts(wind, 1, player_lines=True) == make_parts(wind, 1)
    strings = [dict(n, instrument="viola") for n in wind]
    assert make_parts(strings, None, player_lines=True) == make_parts(strings, None)
