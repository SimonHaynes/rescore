from rescore.transcriber.partaudio import tracks


def test_score_notes_return_to_recording_time():
    score = {
        "origin": 0.5, "beat_durations": [0.4, 0.6], "beats": 2,
        "parts": [{"program": 40, "lines": [[[0, 12, 60], [12, 6, 62]]]}],
    }  # fmt: skip
    ((program, notes),) = tracks(score)
    assert program == 40
    assert [round(x, 3) for x in notes[0]] == [0.5, 0.9, 60]
    assert [round(x, 3) for x in notes[1]] == [0.9, 1.2, 62]
