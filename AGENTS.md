# Working with Rescore

Run the local CLI from the project root. It reports JSON. Choose a fresh output stem for each draft so that previous edits and their evidence stay available.

## Full-score transcription

Read [the transcription workflow](docs/transcription-workflow.md) before using `uv run --python 3.12 --extra beats --extra pretrained rescore transcribe INPUT.mp3 -o OUTPUT.musicxml`. Confirm the source, pulse, barlines, pickup and closing bars. Compare repeated passages and earlier hypotheses against the recording before revising a copy of the full-score JSON. Use `audition`, `review` and `export`. Record the evidence behind uncertain parts and report outstanding checks. Preserve every supported instrument, doubling and rhythm. Do not change instrumentation, simplify, fill gaps with chords or force the score to follow performance jitter.

## Ensemble arrangement

`rescore arrange FULL.musicxml --ensemble examples/ensemble.json --check` validates a score and one instrument and ability per player. This is an interface only. Simplification requires an explicit request. Keep the input independent of the recording.

## Earlier lead-sheet tools

Use these only for an explicit lead-sheet task. The legacy template arrangements can add accompaniment or redistribute notes and cannot stand in for a full transcription.

1. Look in `output/<recording>/` for a reusable sheet. Prefer `recovered-v10.json` for the four examples. To update accompaniment on a reviewed sheet, use `--extra orchestral rescore recover` with matching audio and local weights, saving a new sheet. Check estimates with `isolate` and `audition --voice attacks` when the learned attack model was used. Prioritise pitch, repeated attacks and phrase rhythm over small gaps at note ends. For new audio, call `analyze` with the default structured detector. If using the optional non-commercial model, reuse matching `recognition.json` via `--events` or generate it once with `recognize` as documented in the README. Inspect the estimated metre, tempo, first few bars and cadence. Use the timing overrides if the pulse or pickup is wrong.
   - Use `inspect --flagged` and `inspect --bars FIRST LAST` to compare alternatives. Use `audition --voice all` with the source audio on disputed passages. Isolate `melody`, `response` or `bass` to check the voice leading. Follow `repeat` references to compare corresponding rhythmic figures and check bass notes against chord changes. Look for false entries, missing pickups, octave jumps, repeated motifs and sustained notes cut short. Record evidence for changes in `editorial` on a copy of the sheet. Check ties and overlaps across edited barlines.
2. Call `plan` for the requested ensemble and ability. Default to advanced. Keep the tune in one part throughout. Use the ensemble default or select a player with `--lead`. Keep supported bass and inner lines, use quieter chords for gaps, and follow the recording’s accents, density and phrasing.
3. Call `arrange --plan` and `review`. Inspect pitch variety, individual activity, leaps and wind breathing time. Use `revise` for register problems, or edit the sheet, plan or individual notes for musical changes. Review the result again.
4. Call `export` on the selected score. Return the MusicXML path and flag any unresolved warnings. For a first draft, `run` combines the stages and saves its editable files next to the score.

## Model selection

Use Astra for work requiring novel or high-level thinking, including research strategy, experimental design, architecture, musical judgment and interpreting ambiguous results.

Delegate clearly specified work to the least expensive capable model. Examples include data preparation, implementing a settled design, running benchmarks and writing tests against explicit criteria. Check available models first. If prices are unavailable, prefer Luna at low reasoning effort for routine work.

For mixed tasks, have Astra define the approach and acceptance criteria, then delegate the routine steps. Return open-ended decisions to Astra. Give each agent only the context it needs. Reuse cached experiments and run numerical comparisons locally.
