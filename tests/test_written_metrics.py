import csv

from benchmarks.written_metrics import match_events, read_reference, written_metrics


def test_read_reference_bsd_fields_and_filters(tmp_path):
    path = tmp_path / "notes.csv"
    fields = ["start_quarter", "duration_quarter", "time_sig", "pitch", "part",
              "instrument", "start_sec", "end_sec", "start_meas", "end_meas"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerow(dict(start_quarter="1568", duration_quarter="0.5", time_sig="4/4",
                             pitch="60", part="Cello I", instrument="Violoncello",
                             start_sec="576.2", end_sec="576.4", start_meas="100",
                             end_meas="100.5"))
        writer.writerow(dict(start_quarter="1", duration_quarter="1", time_sig="4/4",
                             pitch="60", part="Timp", instrument="Timpani",
                             start_sec="1", end_sec="2", start_meas="1", end_meas="2"))
        writer.writerow(dict(start_quarter="1", duration_quarter="1", time_sig="4/4",
                             pitch="100", part="Picc", instrument="Flute",
                             start_sec="1", end_sec="2", start_meas="1", end_meas="2"))
    assert read_reference(path) == [{"start": 576.2, "end": 576.4, "quarter": 1568.0,
                                     "duration": 2.0, "pitch": 60, "part": "Cello I",
                                     "instrument": "Violoncello", "time_sig": "4/4"}]


def test_short_clamped_duration_recovers_from_local_measure_span(tmp_path):
    path = tmp_path / "short.csv"
    fields = ["start_quarter", "duration_quarter", "time_sig", "pitch", "part",
              "instrument", "start_sec", "end_sec", "start_meas", "end_meas"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerow(dict(start_quarter="1.5", duration_quarter="0.062",
                             time_sig="3/4", pitch="55", part="Violin 1",
                             instrument="Violin", start_sec="3.056", end_sec="3.286",
                             start_meas="98.500", end_meas="98.542"))
    assert read_reference(path)[0]["duration"] == 0.125


def test_match_is_one_to_one_and_minimizes_error_after_cardinality():
    refs = [{"start": 0.0, "pitch": 60}, {"start": 0.09, "pitch": 60}]
    estimates = [{"start": 0.08, "pitch": 60}, {"start": 0.10, "pitch": 60}]
    assert match_events(refs, estimates, 0.1) == [(0, 0), (1, 1)]
    assert match_events([{"start": 0.0, "pitch": 60}],
                        [{"start": -0.04, "pitch": 60}, {"start": 0.01, "pitch": 60}],
                        0.05) == [(0, 1)]  # lower timing error wins
    # A single prediction cannot support both simultaneous unison references.
    assert match_events([{"start": 1, "pitch": 60}, {"start": 1, "pitch": 60}],
                        [{"start": 1, "pitch": 60}]) == [(0, 0)]


def test_pitch_and_timing_gates_and_large_offsets():
    refs = [{"start": 900.0, "pitch": 60}]
    estimates = [{"start": 900.01, "pitch": 61}, {"start": 900.06, "pitch": 60}]
    assert match_events(refs, estimates) == []


def test_written_metrics_deduplicates_doublings_for_spacing():
    refs = [
        {"start": 10.0, "pitch": 60, "quarter": 100.0, "duration": 1.0},
        {"start": 10.0, "pitch": 60, "quarter": 100.0, "duration": 1.0},
        {"start": 10.5, "pitch": 64, "quarter": 102.0, "duration": 0.5},
    ]
    estimates = [
        {"start": 10.01, "pitch": 60, "quarter": 100.0, "duration": 1.0},
        {"start": 10.02, "pitch": 60, "quarter": 100.0, "duration": 1.0},
        {"start": 10.49, "pitch": 64, "quarter": 102.0, "duration": 0.5},
    ]
    result = written_metrics(refs, estimates)
    assert result["matched_count"] == 3
    assert result["duration_match_count"] == 3
    assert result["duration_accuracy"] == 100
    assert result["spacing_interval_count"] == 1
    assert result["spacing_match_count"] == 1
    assert result["joint_f1"] == 100.0


def test_duration_error_lowers_joint_score():
    refs = [{"start": 0, "pitch": 60, "quarter": 0, "duration": 1}]
    estimates = [{"start": 0, "pitch": 60, "quarter": 0, "duration": 1.1}]
    result = written_metrics(refs, estimates)
    assert result["onset_f1"] == 100
    assert result["duration_match_count"] == 0
    assert result["joint_f1"] == 0
