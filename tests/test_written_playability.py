import json

import pytest

from benchmarks.written_playability import main, measure


def test_wind_polyphony_duration_register_and_duplicate_counts():
    score = {
        "divisions": 12,
        "parts": [
            {
                "program": 73,
                "lines": [
                    [[0, 12, 70], [6, 12, 50], [6, 12, 50], [30, 12, 90]],
                ],
            }
        ],
    }
    result = measure(score)
    assert result["parts"] == 1
    assert result["notes"] == 4
    assert result["wind_parts"] == 1
    assert result["wind_polyphonic_parts"] == 1
    assert result["wind_excess_ticks"] == 6
    assert result["wind_peak"] == 2
    assert result["duplicate_events"] == 1
    assert result["wind_or_brass_outside_register"] == 2
    assert result["single_note_wind_parts"] == 0
    assert result["monophonic_wind_parts"] == 0


def test_chord_blocks_short_gap_leaps_and_family_counts_are_separate():
    score = {
        "divisions": 12,
        "parts": [
            {
                "program": 40,
                "lines": [
                    [[0, 6, 60], [6, 6, 80], [24, 6, 65], [24, 6, 69], [24, 6, 72]]
                ],
            },
            {"program": 68, "lines": [[[0, 6, 60], [17, 6, 80]]]},
        ],
    }
    result = measure(score)
    assert result["string_chords_over_two"] == 1
    assert result["short_gap_leaps"] == 2
    assert result["wind_short_gap_leaps"] == 1
    assert result["string_short_gap_leaps"] == 1
    assert result["wind_polyphonic_parts"] == 0
    assert result["single_note_wind_parts"] == 0
    assert result["monophonic_wind_parts"] == 1
    assert result["wind_peak"] == 1


def test_single_note_wind_count_and_unpitched_parts_are_ignored_melodically():
    result = measure(
        {
            "parts": [
                {"program": 73, "lines": [[[0, 12, 72]]]},
                {
                    "program": 68,
                    "name": "Unpitched Oboe",
                    "unpitched": True,
                    "lines": [[[0, 12, 72], [12, 12, 96]]],
                },
                {"program": 0, "lines": [[[0, 12, 60]]]},
            ]
        }
    )
    assert result["wind_parts"] == 2
    assert result["single_note_wind_parts"] == 1
    assert result["monophonic_wind_parts"] == 1
    assert result["wind_polyphonic_parts"] == 0
    assert result["wind_or_brass_outside_register"] == 0
    assert result["short_gap_leaps"] == 0
    assert result["wind_short_gap_leaps"] == 0


def test_cli_ignores_metrics_and_deduplicates_paths(tmp_path, capsys):
    score_dir = tmp_path / "scores"
    score_dir.mkdir()
    score_path = score_dir / "score.json"
    payload = {
        "bars": 1,
        "beats": 4,
        "divisions": 12,
        "parts": [{"program": 73, "lines": [[[0, 12, 72]]]}],
    }
    score_path.write_text(json.dumps(payload), encoding="utf-8")
    (score_dir / "score.metrics.json").write_text(json.dumps(payload), encoding="utf-8")

    assert main([str(score_path), str(score_dir), str(score_path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert len(output["files"]) == 1
    assert output["totals"]["single_note_wind_parts"] == 1


def test_cli_fails_when_no_full_scores_are_found(tmp_path):
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path)])
    assert error.value.code == 2
