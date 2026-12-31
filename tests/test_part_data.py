import gzip
import json
import shutil

import numpy as np
import pytest
import soundfile as sf

from benchmarks import part_data
from benchmarks.part_data import load, perform, phenicx, render, rendered_set, select

needs_synth = pytest.mark.skipif(
    not (
        shutil.which("fluidsynth")
        and shutil.which("ffmpeg")
        and part_data.SOUNDFONT.is_file()
    ),
    reason="needs fluidsynth, ffmpeg and the FluidR3 soundfont",
)


def piece(name, lines, group=None):
    return {
        "id": name,
        "group": group or name,
        "ticks": 24,
        "length": 480,
        "bars": [],
        "meters": [],
        "keys": [],
        "tempos": [[0, 120]],
        "parts": [
            {
                "name": "Piano",
                "program": 0,
                "lines": [
                    [[96 + 48 * k, 24, 60 + i] for k in range(2)] for i in range(lines)
                ],
            }
        ],
    }


def test_phenicx_keeps_one_part_per_file(tmp_path):
    audio, labels = tmp_path / "audio/mozart", tmp_path / "annotations/mozart"
    audio.mkdir(parents=True)
    labels.mkdir(parents=True)
    sf.write(audio / "horn1.wav", np.ones(22050) * 0.25, 22050)
    (labels / "horn.txt").write_text("0.1,0.3,F#3\n")
    (labels / "viola.txt").write_text("0.2,0.4,C4\n")
    (labels / "viola_o.txt").write_text("0.1,0.2,C4\n")
    mix, stereo, reference = phenicx("mozart", tmp_path)
    assert stereo is None and mix.dtype == np.float32
    assert [(p["name"], p["program"], p["family"]) for p in reference["parts"]] == [
        ("horn", 60, "brass"),
        ("viola", 41, "strings"),
    ]
    assert reference["parts"][0]["notes"] == [[0.1, 0.3, 54, 1.0]]


def test_performance_is_deterministic_and_close_to_the_score():
    a, settings = perform(piece("a", 3), 5)
    assert a == perform(piece("a", 3), 5)[0] != perform(piece("a", 3), 6)[0]
    assert len(a["parts"]) == len(settings) == 3
    for part in a["parts"]:
        # Score starts of 2 and 3 s, after the 0.25 s lead-in, with drift.
        assert np.allclose([n[0] for n in part["notes"]], [2.25, 3.25], atol=0.3)


@needs_synth
def test_render_is_aligned_after_mp3(tmp_path):
    paths = render(piece("one", 1), tmp_path, 3)
    mono, stereo, reference = load(*paths)
    assert stereo.shape == (len(mono), 2)
    start = reference["parts"][0]["notes"][0][0]
    power = np.convolve(mono**2, np.ones(110) / 110, mode="same")
    onset = np.argmax(power > 0.02 * power.max()) / 22050
    assert abs(onset - start) <= 0.025


def test_selection_is_stratified_and_one_per_group(tmp_path):
    pieces = [piece(f"p{i}", n) for i, n in enumerate([2, 3, 4, 5, 6, 7, 10, 11])]
    pieces += [piece("twin", 3, group="p1")]
    with gzip.open(tmp_path / "test-0.jsonl.gz", "wt") as stream:
        stream.writelines(json.dumps(p) + "\n" for p in pieces)
    chosen = select("test", 3, tmp_path)
    counts = [len(p["parts"][0]["lines"]) for p in chosen]
    assert counts[0] <= 4 < counts[1] <= 6 < counts[2]
    everything = select("test", 20, tmp_path)
    assert len(everything) == 6
    assert len({p["group"] for p in everything}) == 6
    assert chosen == select("test", 3, tmp_path)


@needs_synth
def test_rendered_set_caches(tmp_path):
    with gzip.open(tmp_path / "test-0.jsonl.gz", "wt") as stream:
        stream.write(json.dumps(piece("a/b", 3)) + "\n")
    first = rendered_set("test", 1, tmp_path, tmp_path / "cache")
    stamp = first[0][0].stat().st_mtime_ns
    assert rendered_set("test", 1, tmp_path, tmp_path / "cache") == first
    assert first[0][0].stat().st_mtime_ns == stamp
    assert len(load(*first[0])[2]["parts"]) == 3
