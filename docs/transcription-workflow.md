# Transcribe a recording into a full orchestral score

The deliverable is a readable conductor score with a separate part for each instrument the recording supports. Preserve the original scoring, melody handoffs, doublings, rests and difficulty. Use a stable written pulse and mark sustained changes of tempo. Keep the varying performance clock for comparison listening.

**Wilde was transcribed from the supplied MP3.** No original score or matching ground-truth transcription was available. Edition 1 combines automatic evidence with decisions made while listening, comparing passages and reading the parts. Its 12 parts are an editorial interpretation. A raw detector run cannot reproduce those decisions on its own.

For a new recording, follow sections 1–6. Section 7 gives the original Wilde commands, evidence, editorial decisions and reproducibility checks. Section 8 explains the current default. Keep every recording's work separate. The input and past editions stay unchanged.

## 1. Prepare the local environment

Use Bash from the Rescore project root. These commands assume Python 3.12 managed by `uv`. Run the setup once for this checkout. The optional audition package supports comparison listening. It also needs the `fluidsynth` executable and the FluidR3 GM soundfont at `/usr/share/sounds/sf2/FluidR3_GM.sf2`. On Debian or Ubuntu the packages are `fluidsynth` and `fluid-soundfont-gm`.

```sh
uv sync --locked --inexact --python 3.12 --extra beats --extra pretrained --extra audition
uv run --no-sync python - <<'PY'
from beat_this.inference import Audio2Beats
from huggingface_hub import hf_hub_download
from rescore.transcriber import pretrained, written

root = pretrained.local_weights()
if not pretrained.ready():
    for name in ("config.json", "model.safetensors"):
        hf_hub_download("kobimusic/dettato", name,
                        revision=pretrained.REVISION, local_dir=root)
assert pretrained.ready(), root
Audio2Beats()  # Cache the Beat This tracker on first use.
print("Dettato", root)
print("Score model", written.WEIGHTS, written.load()["config"])
PY
```

Setup may download dependencies and model weights. The recording is processed locally. For an offline machine, provide the files in advance. Dettato 2.0.1 uses revision `a0d1e354d282c4ed458b83b287065587979b053e`. The default folder is `~/.cache/rescore/v11/weights/dettato/`. If `DETTATO_WEIGHTS` is set, it names the **parent** of `dettato/`. An uncached tracker can be replaced with `--tracker local` at the cost of a different pulse estimate. The Basic Pitch ONNX and [written-score model](../rescore/transcriber/model/written-score.md) ship in the package.

## 2. Freeze the source and generate the first draft

Use a recording you have permission to process. The example below uses the actual capitalisation of the local Wilde filename. For another recording set `audio` and `work` accordingly. Choose a fresh directory. To resume an interrupted review, reuse the existing directory and skip completed steps.

```sh
audio="examples/WIlde.mp3"
work="output/WIlde/repeat-01"
mkdir -p "$(dirname "$work")"
mkdir "$work" || exit 1
sha256sum "$audio" > "$work/source.sha256"
git rev-parse HEAD > "$work/revision.txt"
uv run --no-sync rescore transcribe "$audio" --tracker model \
  -o "$work/auto.musicxml" > "$work/auto-report.json"
cat "$work/auto-report.json"
```

Check the exit status. A failure is reported on standard error. If a run stops during feature extraction, retry the same input with the same options. Acoustic caches are keyed by the recording and model inputs. Do not carry over a beat map or candidate list from a different edit of the recording.

| File | What to use it for |
| --- | --- |
| `auto.musicxml` | Read the proposed full score. Inspect every staff, especially the opening and cadence. |
| `auto.json` | Edit a copy of the concert-pitch score. It stores the parts, performance clock and sparse printed tempi. |
| `auto.evidence.json` | Consult original time in seconds, attack strengths, alternative lengths and instruments, and the final voice assignments. Keep it unchanged when editing. |
| `auto-report.json` | Record the source and model hashes, tracker, metre, tempo, counts and output paths. |

The process runs over the whole recording. [The decoder](../rescore/transcriber/written.py) combines Dettato and acoustic features, revisits bar placement using later evidence, chooses a shared subdivision and infers durations using neighbouring attacks and releases. It compares timbre, register, stereo position and phrase context in both directions. It then selects likely instruments and doublings and separates overlapping voices. The score writer converts concert pitches to written pitches only at export.

Do not run `run`, `plan`, `arrange` or `revise` on the full-score draft. Those legacy template operations can deliberately change the scoring. `inspect` and `isolate` work on a **lead sheet**. A matching lead sheet can supply another hypothesis, never a fixed target arrangement.

## 3. Settle the musical clock before repairing notes

Listen through once. Write down the opening gesture, first convincing bass change, repeated sections, strong arrivals, sustained tempo changes and final release. Compare at least the pickup and first four bars, a middle return and the last four bars with the draft. Count through held notes and silences. Check whether a detected beat is actually a half note or one of two subdivisions.

```sh
uv run --no-sync rescore review "$work/auto.json" > "$work/auto-review.json"
uv run --no-sync rescore audition "$work/auto.json" --audio "$audio" \
  --bars 1 4 -o "$work/opening.wav"
```

`review` exits with status 1 when it finds errors. Read the report. Status 2 indicates a command or input failure. `audition` plays the source on the left and the estimated parts on the right. Its bar range is inclusive and uses printed numbers. Include bar 0 for a pickup. Compare the attack pattern, instrument entries, rests and cadences. The synthesised timbres are guides.

- `origin` and `beat_durations` give the recording time of the first virtual bar and seconds per denominator beat. A negative origin before a pickup is normal. Retain this alignment for listening.
- `bpm` and `tempo_marks` define the written tempo. Each pair is a zero-based **measure index** and a quarter-note rate. `tempo_unit` controls the printed beat unit. Keep one initial marking and changes only where a different pulse persists. Use a written instruction or fermata for a local slowing or pause.
- If the metre or pulse is wrong, check multiple phrases before constraining it. Try a new stem with `--signature 4/4`, `--pulse-scale 1` or `--downbeat SECONDS` as needed. Pulse scale means quarters per detected pulse. Use 0.5 for eighth-note pulses and 2 for half-note pulses. A fixed `--bpm` excludes `--pulse-scale` and suppresses performance tracking. These overrides can bypass automatic reconsideration, so keep the original draft for comparison.
- The model uses one metre per run. When a passage genuinely changes metre, mark the boundary for separate treatment. Avoid forcing a misplaced downbeat to fit by inserting rests or printing frequent speed changes.

Choose the clock that explains repeated shapes, bass changes and cadences together. Save a note with the selected stem and the reasons. The examples below use `auto` as the selected stem.

## 4. Review pitches, durations and instruments by phrase

The following read-only example selects **printed** bars 1–4. Change the last two arguments to examine a disputed passage. Use the untouched draft to interpret the original evidence, even after changing the edited clock.

```sh
uv run --no-sync python - "$work/auto" 1 4 <<'PY'
import json
import sys
from pathlib import Path
from rescore.transcriber.partaudio import bar_interval

stem, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
score = json.loads(Path(stem + ".json").read_text())
evidence = json.loads(Path(stem + ".evidence.json").read_text())
for key in ("source_sha256", "model_sha256"):
    assert score[key] == evidence[key], key
width = score["beats"] * score["divisions"] * 4 // score["beat_type"]
base = 0 if score.get("pickup_ticks") else 1
lo, hi = bar_interval(score, (first, last))
for attack in evidence["attacks"]:
    index, offset = divmod(attack["tick"], width)
    if first <= index + base <= last:
        print(index + base, offset, round(attack["start"], 3),
              attack["pitch"], round(attack["odds"], 2),
              attack.get("labels"), attack["values"])
for n in evidence["weak"]:
    if lo <= n["start"] < hi:
        print("check by ear", round(n["start"], 3), n["pitch"], round(n["odds"], 2))
PY
```

`attacks` contains the main pass at threshold 0.28. The top four `labels` are instrument scores before line assignment. The top four `values` are duration candidates in ticks with their model scores. They are alternatives and need not sum to one. `weak` holds additional candidates from the 0.065 pass. It is deliberately excluded from automatic scoring. `assignments` maps the chosen pitch and source time to a part ID, quarter-note position, duration in quarters and possible doubling. Several assignments may share an attack.

Work through a phrase, then revisit it after hearing the next one.

1. Mark the outer voices and their rests. Check bass changes against the harmony and the location of the next strong arrival. Distinguish a fundamental from its upper partials before adding an octave.
2. Compare repeated material, including transposed returns. Use a clearer occurrence to test a submerged onset, duration or instrument change. Confirm it against the current occurrence. Preserve real differences.
3. For every uncertain entry compare the attack, continuous pitch energy, release and next note of that voice. A fresh attack can indicate a repetition even with no gap in the sound. A disappearing attack beneath a sustained chord can still support a tie. Use weak detections as listening prompts. Avoid filling every gap with a model guess.
4. Track independent motion before assigning timbres. Consider register, attacks, decay, stereo position and entries on both sides. A unison should have a second part only when the recording supports another player or section. Keep sustained inner voices independent of a moving line.
5. The automatic labels are flute, oboe, clarinet, bassoon, horn, trumpet, trombone, violin, viola, cello and double bass. Check separately for keyboard, harp, percussion and any other unsupported instrument. Enter these by ear when justified. If the mix cannot decide an assignment, record the alternative and its location.
6. Audit the phrase again in context. Ask whether a line must breathe, whether a large leap is actually a handoff, whether a ringing instrument is being confused with repeated attacks and whether a slowing figure is still written in equal values. Correct transcription errors without making an awkward passage easier to play.

## 5. Make and preserve an editorial reading

```sh
cp "$work/auto.json" "$work/reading-01.json"
```

Edit the copy with a JSON editor or a small reproducible script. For each substantial decision append an entry to `editorial` with the printed bar, part, recording time, reason and remaining doubt. Keep the script and review reports with the draft. After a pass, save a new numbered copy and a short note listing unresolved passages.

| Field | Interpretation |
| --- | --- |
| `parts` | One object per instrumental part. Give it a unique `id`, name, zero-based General MIDI `program` and a list of `lines`. Keep sections or desks separate where justified. |
| `lines` | Each voice is a time-ordered list of `[start_tick, duration_ticks, concert_MIDI_pitch]`. A positive gap writes a rest. A chord shares a start and duration. Put independent overlaps and different releases in separate voices. Preserve a continuous note across a barline as one event so the exporter can tie it. |
| `divisions` | There are 48 ticks per quarter in this workflow. An eighth is 24, a sixteenth 12 and an eighth-note triplet 16. Store integers. Let the exporter transpose horn, B-flat instruments and double bass. |
| `bars`, `pickup_ticks` | `bars` includes the virtual opening measure when there is a pickup. Its unused leading ticks contain no events. The first printable tick is `bar_width - pickup_ticks`. The first complete bar then starts at `bar_width`. Without a pickup the first complete bar starts at zero. |
| `uncertain` | Per-part pairs `[voice_index, event_index]` identify questionable entries. Remap them after inserting, deleting or sorting events. Check the associated evidence before removing a flag. |
| `engraving` | Set to `true` for editorial directions. `changes`, `rehearsals`, `instructions`, `fermatas` and part-level dynamics, slurs and hairpins refer to printed bar numbers. The pickup prints as 0. Without a pickup, printed bar 1 corresponds to tempo index 0. |
| `origin`, `beat_durations` | Keep the listening copy aligned after changing the form. There must be `bars * beats` positive durations. A print-only copy can omit both fields and keep the sparse `tempo_marks`. Audition then follows the printed clock and may drift. |

For printed measure `m`, compute `width = beats * divisions * 4 // beat_type` and `start = (m - base) * width` with `base` as in section 4. Add the local offset. For Wilde the eighth-note offset `e` in a complete bar starts at `192*m + 24*e`. Its pickup starts at tick 168, followed by bar 1 at 192. This virtual padding avoids shifting every later bar.

For harp and piano, keep treble and bass lines in the same instrumental part. Check the staff assignment in MusicXML. Give unpitched percussion its own entry and the correct one-based `unpitched` MIDI note. Consult [the score writer](../rescore/score/partscore.py) and [engraving helpers](../rescore/score/engraving.py) for accepted fields. Add phrasing and dynamics after the pitches and rhythm have settled. Avoid unsupported precision in expression marks.

## 6. Review, export and check the score and parts

```sh
uv run --no-sync rescore review "$work/reading-01.json" > "$work/reading-01-review.json"
uv run --no-sync rescore audition "$work/reading-01.json" --audio "$audio" \
  --bars 1 4 -o "$work/reading-01-opening.wav"
uv run --no-sync rescore export "$work/reading-01.json" -o "$work/reading-01.musicxml"
```

Resolve structural errors before release. Review duplicates, range, register, large connected leaps, breathing space, empty parts and the balance between sustained and moving voices. Recheck barlines on either side of each edit. Use a new stem for every revision. A successful export establishes that the score is writable. It cannot establish that the instruments were identified correctly.

To produce separate MusicXML files from the approved score, run the same writer with one part at a time. The example below also checks the score by reading its notation back independently. It uses `benchmarks` from this checkout. Replace `reading-01` with the accepted stem. Choose a new directory if the parts folder already exists.

```sh
uv run --no-sync python - "$work/reading-01.json" "$work/parts-01" <<'PY'
import json
import re
import sys
from pathlib import Path
from benchmarks.written_xml import audit
from rescore.score.partscore import export

source, folder = map(Path, sys.argv[1:])
score = json.loads(source.read_text(encoding="utf-8"))
def check(path, data):
    result = audit(path, data)
    assert not result["errors"], result["errors"]
    assert result["exact_fraction"] == 1, result["exact_retained"]
    print(path, result["attacks"], result["printed_tempo_marks"], result["warnings"])
    return result["attacks"]

expected = check(source.with_suffix(".musicxml"), score)
folder.mkdir(parents=True, exist_ok=False)
total = 0
for index, part in enumerate(score["parts"], 1):
    name = re.sub(r"[^A-Za-z0-9-]+", "-", part["name"]).strip("-")
    path = folder / f"{index:02d}-{name}.musicxml"
    data = dict(score, parts=[part], multi_rests=True,
                title=score["title"] + " · " + part["name"])
    report = export(data, path)
    assert report["snapped"] == 0, (path, report)
    total += check(path, data)
assert total == expected, (total, expected)
PY
```

If the MusicXML 4.0 schema and its `xml.xsd` and `xlink.xsd` imports are cached in `~/.cache/rescore/musicxml-4/`, also run

```sh
uv run --no-sync --with lxml python -m benchmarks.written_schema \
  "$work/reading-01.musicxml" "$work/parts-01"
```

Use `--schema PATH` for another local copy. Open the score and parts in a notation editor. Check transpositions, accidentals, beams, tuplet grouping, cross-bar ties, full-bar rests, percussion, rehearsal letters and tempo marks after extraction. Check line breaks, page turns and collisions on every page. Use an isolated profile for automated rendering. Never reset the player's application settings. Save a simple manifest of the accepted files, hashes, diagnostic results, uncertainties and input hash. Report any review warnings alongside the paths.

## 7. Reproduce Wilde

This is a worked example. The recording, weights v5, drafts and editorial scripts it names are private and are not in this repository.

### Identify the inputs

The supplied recording is `examples/WIlde.mp3`, about 4 minutes 29.91 seconds. Its SHA-256 is `d71c56ba3655d6fe18908d83347754875527bcdbbf8e23c874e8a9af8bfa31b6`. The private working files live under `output/WIlde/written/`. They are deliberately outside Git. Another checkout can use sections 1–6 with its own recording. Exact replay of the old draft needs the local v5 weights. Exact replay of the editorial decisions needs the saved reading or its scripts.

| Local artefact | Role |
| --- | --- |
| `output/WIlde/recovered-v10.json` and `recognition.json` | Earlier lead-sheet and recognition hypotheses. Compare source hashes and inspect their pulse and recurring material. |
| `drafts/direct-v5.json` and `drafts/direct-v5.musicxml` | First full-score model output before editorial changes. |
| `work/evidence.py`, `work/grid.py`, `work/clock.json` | Two timing estimates, detector candidates, instrument and duration alternatives, and the reconciled listening clock. |
| `checks/direct.txt`, `checks/sustain.txt`, `checks/labels.txt`, `work/spectrum.npz` | Candidates by bar, sustained pitch evidence, a second labelling estimate and spectral evidence including percussion. |
| `work/reading.py` and `work/edition_g.py` | The explicit musical reading and corrections that produced proof g. The scripts include recording-specific notes. Do not apply them to other works. |
| `checks/Wilde-g-aligned.json` | The edition with its performance clock restored for comparison listening. |
| `edition-1/Wilde.json` and `edition-1/Wilde.musicxml` | Reviewed source and full score. The accompanying parts and PDFs are the published first edition. |

Paths in the table after the first row are relative to `output/WIlde/written/`. Keep drafts i and j separate. Those are unfinished work described in the private working notes.

### Repeat the historical automatic pass

With `audio` and `work` from section 2, run the original settings under the renamed CLI. The v5 archive hash is `8f8c127c9c24812d311a692061ad68896a8f903e919ff98e6e4d4106e6094023`.

```sh
uv run --no-sync rescore extract "$audio" --written --tracker model \
  --signature 4/4 --pulse-scale 1 --score-weights output/written/models/dev-v5.npz \
  -o "$work/direct-v5.musicxml"
```

The historical run found 1,131 candidate attacks and produced 1,346 note events on 11 staves. It proposed 80 measures and a single tempo. Replaying it with the saved weights reproduced the original parts and clock. The current CLI adds source and model hashes and a separate evidence file.

### Reconstruct the editorial pass

1. **Collect independent evidence.** The original review compared the raw attack pass, the weaker pass, the earlier sheet's attacks, cached MuScriptor labels and sustained frame energy. The two cutoffs were 0.28 and 0.065. The cached alternative names sometimes disagreed. Use the evidence file from section 2 for new work. There is no need to install MuScriptor to run the current transcriber.
2. **Find the downbeats.** The low entry at 1.74 seconds put the opening gesture about 0.45 seconds before bar 1. That supported an eighth-note pickup. Compare the bass movement at 15.12 seconds, changes at 44.88 and 48.27 and the return at 68.28. These anchors helped correct the early beat count. The reviewed result has 78 complete 4/4 bars after the pickup.
3. **Keep the timing observations separate.** In `grid.py` the measured boundaries override the earlier sheet. Unmarked boundaries use its beat grid. Inside later bars the procedure blends in the other tracker only when the two estimates agree to within a quarter second. The slowdown was checked separately. This map locates sounds for listening and supplies no extra printed tempo marks.
4. **Write the lines.** The original `reading.py` uses bar number and eighth-note offset with 48 ticks per quarter. It writes concert pitches, gaps, simultaneous notes and sustained notes, then `edition_g.py` applies documented corrections. Review the rapid figures around 40.37–41.67 and 46.95–48.27 seconds together. Each final group of six fits a beat. Compare the divided second violins in bars 17–18, passing figures in 22 and 45, and the keyboard exchanges beginning at 29 and 37. Check the short upper entries in 53, 57, 69 and 73 against each other.
5. **Account for missing timbres.** The reviewed parts are flute, horn in F, trumpet in B-flat, timpani, cymbals, harp, piano, violin I, violin II, viola, violoncello and double bass. Harp and piano each have two staves. The plucked and struck sounds, inner doublings, percussion and expressive marks are estimates. The automatic label set cannot recover this entire roster by itself.
6. **Finish the phrase.** Print quarter-note rates 72 at the opening, 66 at bar 52 and 72 at 68. Add rehearsal letters A–H at 13, 21, 29, 37, 44, 52, 60 and 68. Around 258.27 seconds the final figure starts to stretch. Its successive attacks spread from about 0.47 to 0.80 seconds. Preserve equal written eighths, add `poco rit.` in 76, check the harp arrival at 262.86 seconds and hold the ending through the fermata in 78.

### Replay the exact saved reading without writing into the edition

The following runs the two local editorial stages in a fresh Python process. It compares their output with the archived JSON, verifies the recording, then exports to the new work directory. If the scripts are unavailable and the edition JSON exists, copy that JSON to `$work/Wilde-replay.json` and run just the export. The earlier decisions are already encoded in that file.

```sh
uv run --no-sync python - "$audio" "$work" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

audio, folder = map(Path, sys.argv[1:])
old = Path("output/WIlde/written")
sys.path.insert(0, str(old / "work"))
import edition_g

edition_g.correct()
score = json.loads(json.dumps(edition_g.score()))
assert hashlib.sha256(audio.read_bytes()).hexdigest() == score["source_sha256"]
assert score == json.loads((old / "edition-1/Wilde.json").read_text())
with (folder / "Wilde-replay.json").open("x", encoding="utf-8") as f:
    json.dump(score, f, ensure_ascii=False, indent=2)
PY
uv run --no-sync rescore export "$work/Wilde-replay.json" -o "$work/Wilde-replay.musicxml"
uv run --no-sync rescore audition output/WIlde/written/checks/Wilde-g-aligned.json \
  --audio "$audio" --bars 76 78 -o "$work/Wilde-ending.wav"
```

Run the part-export block in section 6 against `Wilde-replay.json`. The expected checks are 12 parts, 1,392 events, 57 tie starts, three metronome marks and eight rehearsal letters. The conductor score and all 12 extracted files pass the MusicXML 4.0 schema. The independent reader retains all event positions, durations and pitches. The software credit now says Rescore. The current musical review detects duplicate piano entries at bars 32 and 40 and flags leaps in piano, violin I and viola. Preserve those findings when reproducing edition 1.

The edition has 1,125 distinct pitched attacks. A one-to-one comparison at equal pitch within 180 ms paired 1,031 of the 1,131 detector candidates, including 500 of 506 strong candidates. Those figures measure agreement with evidence used during editing. They cannot establish accuracy against the unknown original score.

## 8. Understand the current default

The automatic method now uses the saved v13 predictors. On the supplied Wilde recording, unconstrained `transcribe --tracker model` estimated the eighth pickup, 78 complete bars, the closing slowdown and three tempo marks. Its slower section began at bar 50, two bars earlier than the reviewed reading. It produced 13 estimated parts and 1,308 events, including 329 flagged entries. Keep those differences visible during review.

Selection used the existing post-export comparisons. Each measure below is a mean F1 score on a 0–100 scale. Written F1 requires the same concert pitch, onset and duration after one global offset on the 48-tick grid. Labelled written F1 also requires the correct instrument. The comparison retains doublings and applies no local time warping.

| Model | 25 clips, written | 25 clips, labelled | 8 movements, written | 8 movements, labelled |
| --- | ---: | ---: | ---: | ---: |
| v10 | 56.297 | 45.576 | 40.086 | 29.955 |
| v11 | 56.966 | 46.897 | 40.334 | 30.076 |
| v12 | 56.976 | 45.898 | — | — |
| **v13** | 56.281 | **46.995** | **40.491** | **30.759** |

V13 led the labelled comparisons and the complete-movement results. V12 had slightly higher unlabelled written F1 on the clips. In the separate four-recording PHENICX instrument test, v10 scored 49.945 and v13 scored 49.126. Some full movements overlap the training excerpts. The 30 reserved regression recordings remain untouched. These are development comparisons with limited independence.

See the local `output/written/pipeline-{dev,transfer}-v*.json` and `phenicx-dev-v*.json` reports, [metric implementation](../benchmarks/written_symbolic.py) and [model provenance](../rescore/transcriber/model/written-score.md). Use `--score-weights PATH` to replay another local archive. No training, reference score or test annotations are required for transcription.
