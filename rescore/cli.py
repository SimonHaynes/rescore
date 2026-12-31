"""Rescore transcribes recordings to full scores and checks ensemble requests."""

import argparse
import json
import sys
from pathlib import Path

from .arranger.instruments import ENSEMBLES, LEVELS


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(sheet, output, ensemble="wind-quintet", ability="advanced", *, lead=None):
    """Plan and review, then revise only when the result improves the review."""
    from .arranger.musicxml import export
    from .arranger.review import review, revise
    from .arranger.templates import arrange, plan

    work = output.with_suffix(".work")
    save(work / "sheet.json", sheet)
    layout = plan(sheet, ensemble, ability, lead=lead)
    save(work / "plan.json", layout)
    score = arrange(sheet, layout)
    report = review(score)
    initial = report["warnings"]
    if initial or report["errors"]:
        candidate = revise(score)
        checked = review(candidate)
        if not checked["errors"] and (
            report["errors"] or len(checked["warnings"]) < len(initial)
        ):
            score, report = candidate, checked
    save(work / "score.json", score)
    save(work / "review.json", dict(report, initial_warnings=initial))
    export(score, output)
    return {
        "output": str(output),
        "work": str(work),
        "ensemble": ensemble,
        "ability": ability,
        "bars": score["bars"],
        "meter": score["meter"],
        "bpm": score["bpm"],
        "initial_warnings": len(initial),
        "warnings": report["warnings"],
    }


def parser():
    root = argparse.ArgumentParser(prog="rescore", description=__doc__)
    commands = root.add_subparsers(dest="tool", required=True)
    for name, desc in {
        "transcribe": "Recording to a full MusicXML score, editable JSON and review evidence",
        "arrange": "Check a full score and target roster, or apply a legacy lead-sheet plan",
        "extract": "Alternative detectors and the earlier score extraction interface",
        "recover": "Re-estimate bass, inner voice and accompaniment accents on an existing sheet",
        "isolate": "Extract an estimated voice from the original audio using the sheet",
        "inspect": "List lead-sheet melody, sustained notes and detection disagreements by bar",
        "audition": "Listen to a full score or lead sheet alongside the recording",
        "run": "Legacy lead-sheet arrangement with automatic review and revision",
        "recognize": "Run the optional SheetSage2 model and cache its timed hypotheses",
        "analyze": "Audio to editable lead sheet JSON",
        "plan": "Lead sheet to phrase and instrument assignments",
        "review": "Check a concert score and report statistics per player",
        "revise": "Improve octave choices in a concert score",
        "export": "Write a checked score as MusicXML",
    }.items():
        p = commands.add_parser(name, help=desc, description=desc)
        p.add_argument("input", type=Path)
        if name in ("audition", "inspect"):
            p.add_argument("--bars", nargs=2, type=int, metavar=("FIRST", "LAST"))
        if name == "inspect":
            p.add_argument(
                "--flagged", action="store_true", help="Only bars with review flags"
            )
        if name == "recognize":
            p.add_argument(
                "--full", action="store_true", help="Use the model’s full-song context"
            )
        if name in ("audition", "recover", "isolate"):
            p.add_argument("--audio", required=True, type=Path)
        if name == "recover":
            p.add_argument(
                "--score-midi",
                type=Path,
                help="Optional matching concert-pitch MIDI with the same form and cuts",
            )
            p.add_argument(
                "--voices",
                choices=["sequential", "joint", "consensus"],
                default="sequential",
                help="Trace bass and inner voices separately or jointly across phrases",
            )
            p.add_argument(
                "--residual",
                action="store_true",
                help="With --voices joint or consensus, check the recording again after reducing the melody",
            )
            p.add_argument(
                "--attacks",
                choices=[
                    "auto",
                    "specialists",
                    "precise",
                    "agreement",
                    "conductor",
                    "transfer",
                    "learned",
                    "basic",
                ],
                default="auto",
                help="Auto uses locally installed transfer weights, then rhythm specialists or earlier detectors",
            )
        if name == "isolate":
            p.add_argument(
                "--adaptive",
                action="store_true",
                help="Learn harmonic profiles from the recording and the guided notes",
            )
            p.add_argument(
                "--voice",
                choices=("melody", "bass", "response", "accompaniment"),
                default="bass",
            )
        if name == "audition":
            p.add_argument(
                "--voice",
                choices=[
                    "melody",
                    "response",
                    "bass",
                    "all",
                    "pitches",
                    "attacks",
                    "strings",
                    "woodwinds",
                    "brass",
                    "contour",
                ],
                default="melody",
            )
        if name not in ("review", "inspect"):
            p.add_argument("-o", "--output", required=name != "arrange", type=Path)
        if name in ("transcribe", "extract"):
            p.add_argument(
                "--score-weights", type=Path, help="Local written-score model"
            )
            p.add_argument(
                "--pulse-scale",
                type=float,
                help="Quarter notes per detected pulse, e.g. 0.5 or 2",
            )
            p.add_argument(
                "--signature",
                choices=["2/2", "2/4", "3/4", "4/4", "3/8", "6/8"],
                help="Time signature of the recording",
            )
        if name == "extract":
            p.add_argument(
                "--written",
                action="store_true",
                help="Infer note values and parts offline and write sparse tempi",
            )
            p.add_argument("--parts", type=int, help="Number of parts, if known")
            p.add_argument(
                "--model", choices=["small", "medium", "large"], default="medium"
            )
            p.add_argument(
                "--instruments", nargs="+", metavar="NAME",
                help="What is playing, if known, e.g. violin cello french_horn",
            )  # fmt: skip
            p.add_argument(
                "--unlabelled", action="store_true", help="Do not name instruments"
            )
            p.add_argument(
                "--context", action="store_true",
                help="Experimental: also weigh chords and expected next notes",
            )  # fmt: skip
        if name in ("run", "analyze"):
            p.add_argument(
                "--detector",
                choices=["structured", "hybrid", "basic", "orchestral"],
                default="structured",
            )
            p.add_argument(
                "--weights", type=Path, help="Local orchestral model checkpoint"
            )
            p.add_argument(
                "--events",
                type=Path,
                help="Compare against a cached recognition JSON for the same audio",
            )
        if name in ("run", "analyze", "extract", "transcribe"):
            p.add_argument(
                "--tracker", choices=["auto", "local", "model"], default="auto"
            )
            p.add_argument("--bpm", type=float, help="Use a fixed quarter-note tempo")
            p.add_argument(
                "--meter", choices=[2, 3, 4], type=int, help="Quarter notes per measure"
            )
            p.add_argument(
                "--downbeat", type=float, help="Time in seconds of a known barline"
            )
        if name in ("run", "plan"):
            p.add_argument(
                "--lead", help="Part ID to play the tune throughout, e.g. fl or cl"
            )
            p.add_argument(
                "-e", "--ensemble", choices=ENSEMBLES, default="wind-quintet"
            )
            p.add_argument("-a", "--ability", choices=LEVELS, default="advanced")
        if name == "arrange":
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument(
                "--ensemble",
                type=Path,
                help="JSON roster with an instrument and ability for each player",
            )
            group.add_argument(
                "--plan", type=Path, help="Legacy lead-sheet plan (requires -o)"
            )
            p.add_argument(
                "--check",
                action="store_true",
                help="Validate the full score and ensemble without writing music",
            )
            p.add_argument(
                "--simplify",
                action="store_true",
                help="Request per-player simplification in an ensemble arrangement",
            )
    return root


def execute(args):
    src, tool = args.input, args.tool
    if tool == "arrange":
        if args.ensemble:
            from .arranger import ArrangementRequest, Ensemble

            request = ArrangementRequest(
                src, Ensemble.from_dict(load(args.ensemble)), args.simplify
            )
            if not args.check or args.output is not None:
                raise ValueError(
                    "Full-score arrangement is at the interface stage. Use --check without -o to validate the request."
                )
            return request.check()
        if args.check or args.simplify or args.output is None:
            raise ValueError(
                "Legacy --plan requires -o and cannot use --check or --simplify"
            )
    if tool == "inspect":
        from .transcriber.audition import inspect_bars

        return {"bars": inspect_bars(load(src), args.bars, flagged=args.flagged)}
    if tool == "review":
        score = load(src)
        if isinstance(score.get("parts"), list):
            from .score import review as score_review

            return score_review.review(score)
        from .arranger.review import review

        return review(score)
    out = args.output
    paths = [src] + ([args.plan] if tool == "arrange" else [])
    if tool in ("audition", "recover", "isolate"):
        paths.append(args.audio)
    if getattr(args, "score_midi", None):
        paths.append(args.score_midi)
    if getattr(args, "weights", None):
        paths.append(args.weights)
    if getattr(args, "score_weights", None):
        paths.append(args.score_weights)
    if getattr(args, "events", None):
        paths.append(args.events)
        if src.suffix.lower() == ".json":
            raise ValueError("--events needs the source recording")
    if any(out.resolve() == p.resolve() for p in paths):
        raise ValueError("Choose a separate output file")
    if tool in (
        "export",
        "run",
        "extract",
        "transcribe",
    ) and out.suffix.lower() not in (".musicxml", ".xml"):
        raise ValueError("Choose a .musicxml or .xml output")
    out.parent.mkdir(exist_ok=True, parents=True)
    if tool == "audition":
        sheet = load(src)
        if isinstance(sheet.get("parts"), list):
            from .transcriber.partaudio import audition_parts

            return audition_parts(sheet, args.audio, out, args.bars)
        from .transcriber.audition import audition

        return audition(sheet, args.audio, out, args.bars, args.voice)
    if tool in ("isolate", "recover"):
        from .transcriber.recognition import audio_id

        sheet = load(src)
        if sheet.get("audio_sha256") and sheet["audio_sha256"] != audio_id(args.audio):
            raise ValueError("Recording does not match this sheet")
        if tool == "recover":
            from .transcriber.recover import recover

            data = recover(
                sheet,
                args.audio,
                attacks=args.attacks,
                voices_mode=args.voices,
                residual=args.residual,
                score_midi=args.score_midi,
            )
            save(out, data)
            return {
                "output": str(out),
                "accompaniment": data["accompaniment"],
                **{k: data[k] for k in ("phrase_tracking", "score_guide") if k in data},
                **{
                    k: sum(len(b[k]) for b in data["bars"])
                    for k in ("bass", "response")
                },
            }
        import soundfile as sf

        from .transcriber.audio import RATE, decode

        if args.adaptive:
            from .transcriber.adaptive import isolate
        else:
            from .transcriber.harmonics import isolate

        if out.suffix.lower() not in (".mp3", ".wav"):
            raise ValueError("Use .wav or .mp3 for isolation")
        stem = isolate(decode(args.audio), sheet, args.voice)
        sf.write(
            out, stem, RATE, subtype="FLOAT" if out.suffix.lower() == ".wav" else None
        )
        return {
            "output": str(out),
            "voice": args.voice,
            "seconds": round(len(stem) / RATE, 2),
        }
    if tool == "recognize":
        from .transcriber.recognition import recognize

        data = recognize(src, full=args.full)
        save(out, data)
        return {
            "output": str(out),
            "model": data["model"],
            "events": len(data["events"]),
        }
    if tool in ("transcribe", "extract"):
        if tool == "transcribe" or args.written:
            from .transcriber import written

            if tool == "extract" and (args.context or args.model != "medium"):
                raise ValueError(
                    "--context and MuScriptor model sizes are separate from --written"
                )
            if args.signature and args.meter:
                raise ValueError("Choose one of --signature and --meter")
            if tool == "extract" and args.unlabelled and args.instruments:
                raise ValueError("Use either --unlabelled or --instruments")
            meter = (
                tuple(map(int, args.signature.split("/"))) if args.signature else None
            )
            return written.transcribe(
                src,
                out,
                weights=args.score_weights,
                wanted=getattr(args, "parts", None),
                labels=not getattr(args, "unlabelled", False),
                instruments=getattr(args, "instruments", None),
                tracker=args.tracker,
                meter=meter or ((args.meter, 4) if args.meter else None),
                bpm=args.bpm,
                downbeat=args.downbeat,
                scale=args.pulse_scale,
            )
        if args.score_weights or args.signature or args.pulse_scale is not None:
            raise ValueError(
                "--score-weights, --signature and --pulse-scale require --written"
            )
        from .transcriber.extract import extract

        return extract(
            src,
            out,
            parts=args.parts,
            model=args.model,
            labels=not args.unlabelled,
            instruments=args.instruments,
            context=args.context,
            tracker=args.tracker,
            meter=args.meter,
            bpm=args.bpm,
            downbeat=args.downbeat,
        )
    if tool == "analyze" or (tool == "run" and src.suffix.lower() != ".json"):
        from .transcriber.lead_sheet import analyze

        if args.bpm is not None and not 20 <= args.bpm <= 300:
            raise ValueError("Tempo must be between 20 and 300 BPM")
        if args.downbeat is not None and not 0 <= args.downbeat < 86400:
            raise ValueError(
                "Expected a nonnegative downbeat time in seconds under 24 hours"
            )
        data = analyze(
            src,
            tracker=args.tracker,
            detector=args.detector,
            weights=args.weights,
            recognition=load(args.events) if args.events else None,
            meter=args.meter,
            bpm=args.bpm,
            downbeat=args.downbeat,
        )
    else:
        data = load(src)
    if tool == "run":
        return run(data, out, args.ensemble, args.ability, lead=args.lead)
    if tool == "analyze":
        save(out, data)
        return dict(
            output=str(out),
            **{
                k: v
                for k, v in data.items()
                if k not in ("bars", "beats", "detection", "detected_parts")
            },
            bars=len(data["bars"]),
        )
    if tool == "plan":
        from .arranger.templates import plan

        data = plan(data, args.ensemble, args.ability, lead=args.lead)
    elif tool == "arrange":
        from .arranger.templates import arrange

        data = arrange(data, load(args.plan))
    elif tool == "revise":
        from .arranger.review import revise

        data = revise(data)
    elif tool == "export":
        parts = data.get("parts")
        if (
            isinstance(parts, list)
            and parts
            and isinstance(parts[0], dict)
            and "lines" in parts[0]
        ):
            from .score import partscore

            report = partscore.export(data, out)
            return {"output": str(out), **report}
        from .arranger.musicxml import export

        export(data, out)
        return {"output": str(out)}
    save(out, data)
    return {"output": str(out)}


def main():
    args = parser().parse_args()
    try:
        report = execute(args)
        print(json.dumps(report, ensure_ascii=False))
        return int(bool(report.get("errors")))
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
