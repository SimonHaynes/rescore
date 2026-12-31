"""Synthetic contract tests for written transcription evidence sidecars."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rescore.transcriber import (
    partaudio,
    recognition,
    score_parts,
    score_values,
    written,
)


def test_hear_records_weak_candidates_without_adding_them_to_score(monkeypatch) -> None:
    calls = []
    candidates = [
        {"start": 0.0, "end": 0.2, "pitch": 60, "odds": 0.2},
        {"start": 0.3, "end": 0.5, "pitch": 62, "odds": 0.8},
    ]
    monkeypatch.setattr(written.score_attacks, "posterior", lambda *args: (None, None))

    def to_notes(_neural, _first, _second, *, threshold):
        calls.append(threshold)
        return [note for note in candidates if note["odds"] >= threshold]

    monkeypatch.setattr(written.score_attacks, "to_notes", to_notes)
    evidence = {}
    models = {"config": {"view": "test", "threshold": 0.5}, "attacks": {}}

    strong = written.hear(np.zeros((1,)), np.zeros((1,)), models, evidence=evidence)

    assert calls == [written.REVIEW_THRESHOLD, 0.5]
    assert [note["pitch"] for note in strong] == [62]
    assert evidence["review_threshold"] == written.REVIEW_THRESHOLD
    assert evidence["weak"] == [{"start": 0.0, "end": 0.2, "pitch": 60, "odds": 0.2}]


def _build_with_optional_evidence(monkeypatch, evidence):
    notes = [
        {"start": 0.0, "end": 0.2, "pitch": 60, "odds": 0.9},
        {"start": 0.5, "end": 0.7, "pitch": 62, "odds": 0.8},
    ]
    clock = {
        "beats": 4,
        "beat_type": 4,
        "bars": 1,
        "bpm": 120,
        "tempo_marks": [],
        "quarter_notes_per_pulse": 1.0,
    }
    probabilities = np.zeros((2, len(score_values.VALUES)))
    probabilities[0, [3, 6, 0, 2, 4]] = [0.5, 0.2, 0.15, 0.1, 0.05]
    probabilities[1, [6, 3, 4, 2, 0]] = [0.4, 0.3, 0.15, 0.1, 0.05]
    monkeypatch.setattr(
        written.score_clock, "layout", lambda *args, **kwargs: (np.arange(9), clock)
    )
    monkeypatch.setattr(
        written.score_values, "positions", lambda *args: np.array([0, 24])
    )
    monkeypatch.setattr(
        written.score_values, "probabilities", lambda *args: probabilities
    )
    monkeypatch.setattr(
        written.score_values, "choose", lambda *args, **kwargs: np.array([24, 24])
    )
    monkeypatch.setattr(written, "attribute", lambda items, *args, **kwargs: items)
    monkeypatch.setattr(
        written,
        "make_parts",
        lambda items, wanted, **options: (
            [
                {
                    "name": "Flute",
                    "program": 73,
                    "lines": [[[0, 24, 60], [24, 24, 62]]],
                    "uncertain": [],
                    "id": "p1",
                }
            ],
            [],
        ),
    )
    likelihood = np.zeros((2, len(score_parts.NAMES)))
    likelihood[:, :5] = [[0.5, 0.2, 0.15, 0.1, 0.05], [0.1, 0.4, 0.25, 0.15, 0.1]]
    models = {
        "config": {"grid": "joint", "continuity": 0.0, "doubling": 0.0},
        "values": {},
    }
    return written.build("synthetic", notes, {}, models, likelihood, evidence=evidence)


def test_build_evidence_does_not_change_score_and_records_ranked_candidates(
    monkeypatch,
) -> None:
    plain_score, _ = _build_with_optional_evidence(monkeypatch, None)
    evidence = {}
    evidenced_score, _ = _build_with_optional_evidence(monkeypatch, evidence)

    assert evidenced_score == plain_score
    assert len(evidence["attacks"]) == 2
    assert all(len(attack["values"]) == 4 for attack in evidence["attacks"])
    assert all(len(attack["labels"]) == 4 for attack in evidence["attacks"])
    assert evidence["attacks"][0]["values"] == [
        [score_values.VALUES[3].item(), 0.5],
        [score_values.VALUES[6].item(), 0.2],
        [score_values.VALUES[0].item(), 0.15],
        [score_values.VALUES[2].item(), 0.1],
    ]


def test_audition_parts_rejects_wrong_source_before_rendering(
    monkeypatch, tmp_path: Path
) -> None:
    audio = tmp_path / "source.wav"
    monkeypatch.setattr(recognition, "audio_id", lambda _path: "actual-hash")

    def no_render(*args, **kwargs):
        raise AssertionError("rendering should not start for a mismatched source")

    monkeypatch.setattr(partaudio, "decode", no_render)
    with pytest.raises(ValueError, match="does not match"):
        partaudio.audition_parts(
            {"source_sha256": "other-hash", "parts": []}, audio, tmp_path / "out.wav"
        )


def test_transcribe_rejects_input_aliasing_evidence_destination(
    monkeypatch, tmp_path: Path
) -> None:
    source = tmp_path / "take.evidence.json"
    output = tmp_path / "take.xml"

    def no_model_load(*args, **kwargs):
        raise AssertionError("input/output path validation must precede model loading")

    monkeypatch.setattr(written, "load", no_model_load)
    with pytest.raises(ValueError, match="separate output stem"):
        written.transcribe(source, output, tracker="local")
