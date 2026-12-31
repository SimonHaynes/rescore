import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rescore import cli


def _musicxml(path: Path, parts: int = 2) -> Path:
    declarations = "".join(
        f'<score-part id="P{i}"><part-name>Part {i}</part-name></score-part>'
        for i in range(1, parts + 1)
    )
    music = "".join(
        f'<part id="P{i}"><measure number="1"><note><rest/><duration>1</duration></note></measure></part>'
        for i in range(1, parts + 1)
    )
    path.write_text(
        f'<score-partwise version="4.0"><part-list>{declarations}</part-list>{music}</score-partwise>',
        encoding="utf-8",
    )
    return path


def test_transcribe_routes_written_defaults_without_ensemble_options(
    tmp_path, monkeypatch
):
    from rescore.transcriber import written

    calls = []
    monkeypatch.setattr(
        written, "transcribe", lambda *a, **kw: calls.append((a, kw)) or {}
    )
    source = tmp_path / "input.mp3"
    output = tmp_path / "new.musicxml"
    args = cli.parser().parse_args(["transcribe", str(source), "-o", str(output)])
    cli.execute(args)

    assert len(calls) == 1
    assert calls[0][0] == (source, output)
    assert calls[0][1] == {
        "weights": None,
        "wanted": None,
        "labels": True,
        "instruments": None,
        "tracker": "auto",
        "meter": None,
        "bpm": None,
        "downbeat": None,
        "scale": None,
    }
    assert not hasattr(args, "ensemble")
    assert not hasattr(args, "parts")
    assert not hasattr(args, "unlabelled")


def test_transcribe_accepts_signature_and_tracker(tmp_path, monkeypatch):
    from rescore.transcriber import written

    calls = []
    monkeypatch.setattr(
        written, "transcribe", lambda *a, **kw: calls.append((a, kw)) or {}
    )
    args = cli.parser().parse_args(
        [
            "transcribe",
            "input.mp3",
            "-o",
            "new.musicxml",
            "--signature",
            "6/8",
            "--tracker",
            "local",
        ]
    )
    cli.execute(args)
    assert calls[0][1]["meter"] == (6, 8)
    assert calls[0][1]["tracker"] == "local"


@pytest.mark.parametrize("flag", ["--ensemble", "--simplify"])
def test_transcribe_rejects_arrangement_flags(flag):
    with pytest.raises(SystemExit):
        cli.parser().parse_args(
            ["transcribe", "input.mp3", "-o", "new.musicxml", flag, "x"]
        )


def test_arrange_check_validates_musicxml_and_repeated_players(tmp_path):
    score = _musicxml(tmp_path / "FULL.musicxml", parts=2)
    roster = tmp_path / "roster.json"
    roster.write_text(
        json.dumps(
            {
                "players": [
                    {"instrument": "flute", "ability": "beginner"},
                    {"instrument": "flute", "ability": "advanced"},
                    {"instrument": "cello", "ability": "intermediate"},
                ]
            }
        ),
        encoding="utf-8",
    )
    args = cli.parser().parse_args(
        ["arrange", str(score), "--ensemble", str(roster), "--check"]
    )
    report = cli.execute(args)
    assert report == {
        "status": "validated",
        "input": str(score),
        "source_parts": 2,
        "player_count": 3,
        "players": [
            {"instrument": "flute", "ability": "beginner"},
            {"instrument": "flute", "ability": "advanced"},
            {"instrument": "cello", "ability": "intermediate"},
        ],
        "simplify": False,
    }

    args = cli.parser().parse_args(
        ["arrange", str(score), "--ensemble", str(roster), "--check", "--simplify"]
    )
    assert cli.execute(args)["simplify"] is True


@pytest.mark.parametrize(
    "options, message",
    [
        (
            ("--plan", "plan.json", "--simplify", "-o", "out.json"),
            "cannot use --check or --simplify",
        ),
        (("--ensemble", "roster.json", "-o", "out.musicxml"), "Use --check without -o"),
    ],
)
def test_arrange_rejects_unsupported_modes_cleanly(tmp_path, options, message):
    score = _musicxml(tmp_path / "FULL.musicxml")
    roster = tmp_path / "roster.json"
    roster.write_text(
        json.dumps({"players": [{"instrument": "flute", "ability": "advanced"}]}),
        encoding="utf-8",
    )
    options = tuple(str(roster) if item == "roster.json" else item for item in options)
    args = cli.parser().parse_args(["arrange", str(score), *options])
    with pytest.raises(ValueError, match=message):
        cli.execute(args)


def test_transcriber_import_does_not_import_arranger():
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import rescore.transcriber; print('rescore.arranger' in sys.modules)",
        ],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "False"
