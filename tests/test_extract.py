import numpy as np

from rescore.transcriber import extract
from rescore.score import partscore


def named(start, end, pitch, name, program, odds=0.9):
    return {
        "start": start, "end": end, "pitch": pitch, "instrument": name,
        "program": program, "p_pitch": odds, "p_time": 1.0, "p_instrument": odds,
    }  # fmt: skip


def test_fusing_pairs_each_note_once_and_keeps_the_rest():
    plain = [
        {"start": 1.0, "end": 1.4, "pitch": 60, "heard": 0.8},
        {"start": 1.1, "end": 1.5, "pitch": 60, "heard": 0.7},
        {"start": 2.0, "end": 2.4, "pitch": 64, "heard": 0.6},
    ]
    notes = extract.fuse(plain, [named(1.02, 1.5, 60, "oboe", 68)])
    assert [(n["start"], n["instrument"]) for n in notes] == [
        (1.0, "oboe"), (1.1, None), (2.0, None),
    ]  # fmt: skip
    assert notes[0]["heard"] == 0.8 and notes[0]["named"] == 0.9


def test_unlabelled_notes_join_an_instrument_that_can_play_them():
    notes = extract.fuse(
        [{"start": 1.5, "end": 1.9, "pitch": 40, "heard": 0.9}],
        [named(t, t + 0.4, 72, "violin", 40) for t in range(4)]
        + [named(t, t + 0.4, 43, "cello", 42) for t in range(4)],
    )
    extract.adopt(notes)
    assert next(n for n in notes if n["pitch"] == 40)["instrument"] == "cello"


def test_triplets_and_sixteenths_are_chosen_per_beat():
    starts = [0, 0.25, 0.5, 0.75, 1, 1 + 1 / 3, 1 + 2 / 3, 2]
    notes = [
        {"start": t + 0.01, "end": t + 0.2, "pitch": 60, "odds": 0.9} for t in starts
    ]
    extract.snap(notes, np.arange(5.0))
    assert [n["tick"] for n in notes] == [0, 3, 6, 9, 12, 16, 20, 24]


def test_two_instruments_become_two_staves(tmp_path):
    found = [named(t / 2, t / 2 + 0.45, 72 + t % 3, "violin", 40) for t in range(16)]
    found += [named(t, t + 0.95, 43 + t % 2, "cello", 42) for t in range(8)]
    notes = extract.fuse([], found)
    for n in notes:
        n["odds"] = extract.believe(n)
    beats = np.arange(0, 8.5, 0.5)
    extract.snap(notes, beats)
    sheet = {
        "bars": [{}] * 4, "meter": 4, "beats": list(beats), "title": "Duet",
        "bpm": 120, "fifths": 0, "mode": "major", "changes": [],
    }  # fmt: skip
    score = extract.assemble(sheet, extract.arrange_parts(notes))
    assert [p["name"] for p in score["parts"]] == ["Violin", "Cello"]
    assert score["parts"][0]["lines"][0][:2] == [[0, 12, 72], [12, 12, 73]]
    report = partscore.export(score, tmp_path / "duet.musicxml")
    assert (report["parts"], report["notes"], report["snapped"]) == (2, 24, 0)


def test_a_bass_guitar_is_never_split_between_players():
    ringing = [(t * 0.5, t * 0.5 + 0.9, 33 + 5 * (t % 2)) for t in range(20)]
    assert extract.players("electric_bass", ringing) == 1
    assert extract.players("violin", ringing) == 2


def test_orchestral_sections_keep_one_staff_and_flickers_are_rehomed():
    names = ["violin", "viola", "cello", "contrabass", "flutes", "oboe"]
    notes = [
        {"start": t, "end": t + 1.0, "pitch": 48 + 5 * i + 3 * v, "odds": 0.9,
         "instrument": k, "program": 40 + i}
        for t in range(12) for i, k in enumerate(names) for v in range(2)
    ]  # fmt: skip
    notes.append({**notes[0], "end": 0.1, "instrument": "tuba", "program": 58})
    extract.prune(notes)
    parts = extract.arrange_parts(notes)
    assert len(parts) == 6
    assert sum(len(line) for p in parts for line in p["lines"]) == len(notes)
