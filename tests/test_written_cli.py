import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rescore.transcriber import audio, extract, pretrained, written
from rescore import cli


def _args(tmp_path, *options):
    source = tmp_path / "input.wav"
    output = tmp_path / "output.musicxml"
    source.touch()
    return cli.parser().parse_args(
        ["extract", str(source), "-o", str(output), *map(str, options)]
    )


def test_written_signature_and_fixed_tempo_pass_through(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        written,
        "transcribe",
        lambda *args, **kwargs: calls.append((args, kwargs)) or {},
    )
    args = _args(
        tmp_path,
        "--written",
        "--signature",
        "3/8",
        "--parts",
        "5",
        "--score-weights",
        "custom.npz",
        "--instruments",
        "flute",
        "clarinet",
        "--tracker",
        "local",
        "--bpm",
        "120",
        "--downbeat",
        "2.5",
    )
    cli.execute(args)

    assert len(calls) == 1
    source, output = calls[0][0]
    kwargs = calls[0][1]
    assert source == args.input and output == args.output
    assert kwargs == {
        "weights": Path("custom.npz"),
        "wanted": 5,
        "labels": True,
        "instruments": ["flute", "clarinet"],
        "tracker": "local",
        "meter": (3, 8),
        "bpm": 120.0,
        "downbeat": 2.5,
        "scale": None,
    }


def test_written_scale_unlabelled_and_meter_pass_through(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        written, "transcribe", lambda *args, **kwargs: calls.append(kwargs) or {}
    )
    cli.execute(
        _args(
            tmp_path,
            "--written",
            "--pulse-scale",
            "0.5",
            "--meter",
            "3",
            "--unlabelled",
            "--downbeat",
            "1.25",
        )
    )
    assert calls == [
        {
            "weights": None,
            "wanted": None,
            "labels": False,
            "instruments": None,
            "tracker": "auto",
            "meter": (3, 4),
            "bpm": None,
            "downbeat": 1.25,
            "scale": 0.5,
        }
    ]


@pytest.mark.parametrize(
    "options, message",
    [
        (("--written", "--context"), "--context"),
        (("--written", "--model", "small"), "model sizes"),
        (("--written", "--signature", "3/8", "--meter", "3"), "Choose one"),
        (("--written", "--unlabelled", "--instruments", "flute"), "either"),
        (("--score-weights", "custom.npz"), "require --written"),
        (("--signature", "3/8"), "require --written"),
        (("--pulse-scale", "0.5"), "require --written"),
    ],
)
def test_invalid_written_flag_combinations_fail_before_transcribe(
    tmp_path, monkeypatch, options, message
):
    monkeypatch.setattr(
        written,
        "transcribe",
        lambda *args, **kwargs: pytest.fail("invalid arguments reached transcribe"),
    )
    with pytest.raises(ValueError, match=message):
        cli.execute(_args(tmp_path, *options))


@pytest.mark.parametrize(
    "options,message",
    [
        (("--bpm", "19"), "Tempo must be between"),
        (("--bpm", "361"), "Tempo must be between"),
        (("--pulse-scale", "0.1"), "Quarter notes per pulse"),
        (("--pulse-scale", "4.1"), "Quarter notes per pulse"),
        (("--bpm", "120", "--pulse-scale", "1"), "already specifies"),
    ],
)
def test_written_tempo_and_scale_ranges_fail_without_loading_assets(
    tmp_path, monkeypatch, options, message
):
    monkeypatch.setattr(written, "load", lambda *_: pytest.fail("loaded score model"))
    with pytest.raises(ValueError, match=message):
        cli.execute(_args(tmp_path, "--written", *options))


def test_written_downbeat_range_is_checked_without_model_or_audio_assets(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(written, "load", lambda *_: {})
    monkeypatch.setattr(pretrained, "ready", lambda: True)
    monkeypatch.setattr(
        audio, "decode", lambda *_: np.zeros(audio.RATE, dtype=np.float32)
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(get_num_threads=lambda: 1, set_num_threads=lambda _: None),
    )
    with pytest.raises(ValueError, match="Downbeat must be inside"):
        cli.execute(_args(tmp_path, "--written", "--downbeat", "1.0"))


def test_ordinary_extract_path_is_unchanged(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        extract, "extract", lambda *args, **kwargs: calls.append((args, kwargs)) or {}
    )
    args = _args(
        tmp_path,
        "--parts",
        "3",
        "--model",
        "small",
        "--unlabelled",
        "--tracker",
        "local",
        "--meter",
        "3",
        "--bpm",
        "90",
        "--downbeat",
        "0.5",
    )
    cli.execute(args)

    assert len(calls) == 1
    source, output = calls[0][0]
    assert (source, output) == (args.input, args.output)
    assert calls[0][1] == {
        "parts": 3,
        "model": "small",
        "labels": False,
        "instruments": None,
        "context": False,
        "tracker": "local",
        "meter": 3,
        "bpm": 90.0,
        "downbeat": 0.5,
    }
