import pytest

pytest.importorskip("mido")
from benchmarks.synth_training import allowed, make_midi, read_score


def test_filters_requested_sources_and_reads_labels():
    assert not allowed("Beethoven_symphony")
    assert not allowed("some_phenicx_work")
    assert allowed("canzona_in_f_orch")
    text = b"Start(secs) End(secs) MIDI_Pitch MIDI_Instrument(0-127)\n0 1 60 40\n"
    assert read_score(text) == [(0.0, 1.0, 60, 40)]


def test_midi_clip_contains_only_window_notes():
    midi = make_midi([(0, 2, 60, 40), (5, 6, 64, 41)], 1, 3)
    messages = list(midi.tracks[0])
    assert any(message.type == "note_on" and message.note == 60 for message in messages)
    assert not any(
        message.type == "note_on" and message.note == 64 for message in messages
    )
