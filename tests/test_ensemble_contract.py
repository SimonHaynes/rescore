"""Public contract tests for the lightweight ensemble arranger interface."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rescore.arranger import ArrangementRequest, Ensemble, Player


def _ensemble() -> Ensemble:
    return Ensemble.from_dict(
        {
            "players": [
                {"instrument": "Flute", "ability": "advanced"},
                {"instrument": "Flute", "ability": "beginner"},
            ]
        }
    )


def _write_musicxml(
    path: Path,
    *,
    with_part_list: bool = True,
    with_part: bool = True,
    with_measure: bool = True,
) -> Path:
    part_list = (
        '<part-list><score-part id="P1"><part-name>Flute</part-name></score-part></part-list>'
        if with_part_list
        else ""
    )
    part = (
        '<part id="P1"><measure number="1"><attributes><divisions>1</divisions>'
        "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration>"
        "<type>whole</type></note></measure></part>"
        if with_part and with_measure
        else '<part id="P1"></part>'
        if with_part
        else ""
    )
    path.write_text(
        f'<?xml version="1.0"?><score-partwise version="4.0">{part_list}{part}</score-partwise>',
        encoding="utf-8",
    )
    return path


def test_ensemble_from_dict_allows_repeated_instruments_and_is_frozen() -> None:
    ensemble = _ensemble()

    assert ensemble.player_count == 2
    assert [player.instrument for player in ensemble.players] == ["Flute", "Flute"]
    assert [player.ability for player in ensemble.players] == ["advanced", "beginner"]
    with pytest.raises((AttributeError, TypeError)):
        ensemble.players = ()  # type: ignore[misc]


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"players": []},
        {"players": [{"instrument": "Flute", "ability": "novice"}]},
        {"players": [{"instrument": "  ", "ability": "beginner"}]},
        {"players": [{"instrument": "Flute", "ability": "  "}]},
        {"players": [{"instrument": "Flute"}]},
        {
            "players": [{"instrument": "Flute", "ability": "advanced"}],
            "player_count": 2,
        },
        {
            "players": [{"instrument": "Flute", "ability": "advanced"}],
            "player_count": 0,
        },
    ],
)
def test_ensemble_from_dict_rejects_invalid_values(value: dict) -> None:
    with pytest.raises(ValueError):
        Ensemble.from_dict(value)


@pytest.mark.parametrize("ability", ["beginner", "intermediate", "advanced"])
def test_player_accepts_supported_abilities(ability: str) -> None:
    player = Player(instrument="Clarinet", ability=ability)
    assert player.instrument == "Clarinet"
    assert player.ability == ability


@pytest.mark.parametrize("instrument,ability", [("", "beginner"), ("Flute", "expert")])
def test_player_rejects_invalid_fields(instrument: str, ability: str) -> None:
    with pytest.raises(ValueError):
        Player(instrument=instrument, ability=ability)


@pytest.mark.parametrize("suffix", [".musicxml", ".xml"])
def test_check_accepts_score_partwise_musicxml(tmp_path: Path, suffix: str) -> None:
    source = _write_musicxml(tmp_path / f"score{suffix}")
    result = ArrangementRequest(
        full_score=source, ensemble=_ensemble(), simplify=True
    ).check()

    assert result["status"] == "validated"
    assert result["source_parts"] == 1
    assert result["player_count"] == 2
    assert result["players"] == [
        {"instrument": "Flute", "ability": "advanced"},
        {"instrument": "Flute", "ability": "beginner"},
    ]
    assert result["simplify"] is True


def test_check_accepts_json_list_of_parts(tmp_path: Path) -> None:
    source = tmp_path / "score.json"
    source.write_text(
        json.dumps(
            {"parts": [{"name": "Oboe", "lines": [[[0, 48, 60], [48, 48, 62]]]}]}
        ),
        encoding="utf-8",
    )

    result = ArrangementRequest(full_score=source, ensemble=_ensemble()).check()

    assert result["status"] == "validated"
    assert result["source_parts"] == 1
    assert result["player_count"] == 2
    assert result["simplify"] is False


@pytest.mark.parametrize(
    "score_args",
    [
        {"with_part_list": False},
        {"with_part": False},
        {"with_measure": False},
    ],
)
def test_check_rejects_incomplete_musicxml(tmp_path: Path, score_args: dict) -> None:
    source = _write_musicxml(tmp_path / "incomplete.xml", **score_args)
    with pytest.raises(ValueError):
        ArrangementRequest(full_score=source, ensemble=_ensemble()).check()


@pytest.mark.parametrize(
    "part_list,parts",
    [
        (
            '<part-list><score-part id="DECLARED"><part-name>Flute</part-name></score-part></part-list>',
            '<part id="USED"><measure number="1"/></part>',
        ),
        (
            '<part-list><score-part id="P1"><part-name>Flute</part-name></score-part>'
            '<score-part id="P1"><part-name>Oboe</part-name></score-part></part-list>',
            '<part id="P1"><measure number="1"/></part>',
        ),
    ],
    ids=["declared-used-id-mismatch", "duplicate-part-id"],
)
def test_check_rejects_musicxml_part_id_errors(
    tmp_path: Path, part_list: str, parts: str
) -> None:
    source = tmp_path / "invalid-parts.xml"
    source.write_text(
        f'<?xml version="1.0"?><score-partwise>{part_list}{parts}</score-partwise>',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        ArrangementRequest(full_score=source, ensemble=_ensemble()).check()


@pytest.mark.parametrize(
    "lines",
    [
        [],  # no voices
        [{"events": [[0, 48, 60]]}],  # a voice must be a list
        [[[0, 48]]],  # event missing its pitch field
        [[[0, 0, 60]]],  # event duration must be positive
        [[[0, -1, 60]]],  # event duration cannot be negative
    ],
    ids=[
        "empty-lines",
        "non-list-voice",
        "malformed-event",
        "zero-duration",
        "negative-duration",
    ],
)
def test_check_rejects_invalid_json_lines(tmp_path: Path, lines: list) -> None:
    source = tmp_path / "invalid-lines.json"
    source.write_text(
        json.dumps({"parts": [{"name": "Oboe", "lines": lines}]}), encoding="utf-8"
    )

    with pytest.raises(ValueError):
        ArrangementRequest(full_score=source, ensemble=_ensemble()).check()


@pytest.mark.parametrize(
    "filename,contents",
    [
        ("audio.wav", b"RIFF\x00\x00\x00\x00WAVE"),
        ("lead.json", json.dumps({"name": "Tune", "lines": [[60, 1]]}).encode()),
        ("bad.json", json.dumps([{"name": "", "lines": []}]).encode()),
    ],
)
def test_check_rejects_audio_and_non_score_json(
    tmp_path: Path, filename: str, contents: bytes
) -> None:
    source = tmp_path / filename
    source.write_bytes(contents)
    with pytest.raises(ValueError):
        ArrangementRequest(full_score=source, ensemble=_ensemble()).check()


def test_importing_arranger_does_not_import_transcriber_or_audio() -> None:
    code = """
import sys
import rescore.arranger
assert 'rescore.transcriber' not in sys.modules
assert 'rescore.transcriber.audio' not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
