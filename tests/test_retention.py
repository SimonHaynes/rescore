from benchmarks.retention import measure, run


def test_retention_is_bounded():
    r = run()
    assert r["bass_attacks"] == 8 and r["inner_attacks"] == 16
    for role in ("bass", "inner"):
        assert (
            0 <= r[role + "_exact"] <= r[role + "_pitch_class"] <= r[role + "_attacks"]
        )


def test_keyboard_unison_cannot_supply_two_attacks():
    s = {"meter": 4, "bars": [{"bass": [[0, 4, 48]], "response": [[0, 4, 60]]}]}
    plan = {"sections": [{"bar": 1, "roles": {"lh": "keyboard", "rh": "lead"}}]}
    score = {"parts": {"lh": {"notes": [[0, 4, 48]]}, "rh": {"notes": [[0, 4, 60]]}}}
    r = measure(s, plan, score)
    assert r["bass_exact"] == 1 and r["inner_pitch_class"] == 0


def test_supported_countermelody_can_include_non_chord_notes():
    old = run(False)
    new = run(True)
    assert old["inner_exact"] == 4
    assert new["inner_exact"] == new["inner_attacks"] == 16
    assert new["bass_exact"] == 8
    assert not new["warnings"]
