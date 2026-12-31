"""Run MuScriptor in its own environment and keep the probability of each note.

This file imports nothing from Rescore, because its interpreter has a
different set of packages. See labelled.py for the caller.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def record_probabilities(lm, top=6):
    """Log the chosen token's probability and its rivals at every free step."""
    import torch

    log = []
    compute = lm._compute_logits
    sample = lm._sample_next_token
    latest = {}

    def logits(*args, **kwargs):
        latest["logits"] = out = compute(*args, **kwargs)
        return out

    def choose(*args, **kwargs):
        token = sample(*args, **kwargs)
        probs = torch.softmax(latest["logits"][0], dim=-1)
        values, ids = probs.topk(min(top, len(probs)))
        log.append(
            (
                float(probs[token[0]]),
                [[int(i), float(v)] for i, v in zip(ids, values, strict=True)],
            )
        )
        return token

    lm._compute_logits = logits
    lm._sample_next_token = choose
    return log


def collect(stream, log, vocab, name, rate=100, progress=None):
    """Follow the token stream, attaching time, instrument and pitch odds to notes."""
    from muscriptor.events import (
        ChunkBoundary,
        OpenNoteTracker,
        ProgressEvent,
        _EndNote,
        _StartNote,
    )

    tracker = OpenNoteTracker(vocab, rate)
    opened, notes = {}, []
    odds = {"shift": 1.0, "program": 1.0}
    rivals = {}

    def apply(actions, pitch_odds=1.0, others=()):
        for action in actions:
            if isinstance(action, _EndNote):
                note = opened.pop((action.program, action.pitch), None)
                if note is not None:
                    note["end"] = action.time
            elif isinstance(action, _StartNote):
                note = {
                    "start": action.time,
                    "end": action.time + 0.01,
                    "pitch": action.pitch,
                    "program": action.program,
                    "instrument": name(action.program),
                    "p_pitch": pitch_odds,
                    "p_time": odds["shift"],
                    "p_instrument": odds["program"],
                    "instruments": rivals.get("program", []),
                    "pitches": list(others),
                }
                opened[action.program, action.pitch] = note
                notes.append(note)

    for item in stream:
        if isinstance(item, ProgressEvent):
            if progress:
                progress(item)
            continue
        if isinstance(item, ChunkBoundary):
            log.clear()
            apply(tracker.feed(item))
            odds.update(shift=1.0, program=1.0)
            rivals.clear()
            continue
        # Forced prologue tokens never pass through the sampler, so the log is empty.
        p, options = log.pop() if log else (1.0, [])
        log.clear()
        event = vocab[item]
        others = [
            [vocab[i].value, round(v, 4)]
            for i, v in options
            if i < len(vocab) and vocab[i].type == event.type
        ]
        if event.type in odds:
            odds[event.type] = p
            rivals[event.type] = others
        apply(tracker.feed(item), p, others)
    apply(tracker.finish())
    return notes


def sane(odds, least=0.35):
    """A derailed window writes long runs of notes that it hardly believes."""
    return not odds or sum(odds) / len(odds) >= least


def windows(lm, tokenizer, conditions, seeks, log, forbidden=None, longest=1500):
    """Decode window by window, restarting any window that goes off the rails.

    Held notes are normally handed to the next window. If that hand-over leads the
    model astray, the window is decoded again without it.
    """
    import torch
    from muscriptor.events import ChunkBoundary, OpenNoteTracker, ProgressEvent

    vocab, eos = tokenizer._vocab, tokenizer.eos_id
    tracker = OpenNoteTracker(vocab, tokenizer.frame_rate)
    retried = 0

    def attempt(condition, prompt):
        log.clear()
        tokens, odds = [], []
        for step in lm.generate(
            prompt=prompt, conditions=[condition], max_gen_len=longest,
            use_sampling=False, cfg_coef=1.0, early_stop_on_token=eos,
            forbidden_tokens=forbidden,
        ):  # fmt: skip
            token = int(step[0])
            entry = log.pop() if log else None
            log.clear()
            if token == eos:
                break
            tokens.append((token, entry))
            if entry and vocab[token].type == "pitch":
                odds.append(entry[0])
            if len(odds) >= 40 and not sane(odds[-40:], 0.2):
                break
        return tokens, odds

    for i, condition in enumerate(conditions):
        after = seeks[i + 1] if i + 1 < len(seeks) else None
        boundary = ChunkBoundary(seeks[i], after)
        tracker.feed(boundary)
        yield boundary
        prompt = None
        if i:
            held = tokenizer.tie_section_token_ids(tracker.open_keys())
            prompt = torch.tensor([held], dtype=torch.long)
        tokens, odds = attempt(condition, prompt)
        if not sane(odds):
            retried += 1
            fresh = torch.tensor([tokenizer.tie_section_token_ids([])])
            tries = [(tokens, odds), attempt(condition, fresh), attempt(condition, None)]
            tokens, odds = max(tries, key=lambda t: sum(t[1]) / max(1, len(t[1])))
            if not sane(odds):
                # Nothing trustworthy here: keep silence rather than noise.
                tokens = [(int(fresh[0, -1]), None)]
        for token, entry in tokens:
            tracker.feed(token)
            if entry:
                log.append(entry)
            yield token
        yield ProgressEvent(completed=i + 1, total=len(conditions))
    print(f"retried {retried} windows", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="medium")
    parser.add_argument("--instruments", nargs="*")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    import torch
    from muscriptor import TranscriptionModel
    from muscriptor.tokenizer.mt3 import instrument_group_from_names
    from muscriptor.transcription_model import _SAMPLE_RATE, _SEGMENT_DURATION

    torch.set_num_threads(args.threads)
    model = TranscriptionModel.load_model(args.model, device="cpu")
    log = record_probabilities(model._model)
    wav = model._load_wav(args.audio, None)
    size = int(_SEGMENT_DURATION * _SAMPLE_RATE)
    group = forbidden = None
    if args.instruments:
        group = instrument_group_from_names(args.instruments)
        forbidden = torch.tensor(model._tokenizer.forbidden_token_ids(args.instruments))
    conditions, seeks = [], []
    for start in range(0, wav.shape[-1], size):
        chunk = wav[:, start : start + size]
        chunk = torch.nn.functional.pad(chunk, (0, size - chunk.shape[-1]))
        conditions.append(model._build_conditions(chunk, group)[0])
        seeks.append(start / _SAMPLE_RATE)

    def progress(event):
        print(f"{event.completed}/{event.total}", file=sys.stderr, flush=True)

    tokenizer = model._tokenizer
    stream = windows(model._model, tokenizer, conditions, seeks, log, forbidden)
    notes = collect(
        stream,
        log,
        tokenizer._vocab,
        model._instrument_for_program,
        tokenizer.frame_rate,
        progress,
    )
    temporary = args.output.with_suffix(".partial")
    temporary.write_text(json.dumps({"model": args.model, "notes": notes}))
    os.replace(temporary, args.output)


if __name__ == "__main__":
    main()
