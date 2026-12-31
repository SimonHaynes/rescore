# Rescore

Rescore works with local recordings and editable MusicXML 4.0 scores. The two components share a score format and can be used independently.

| Component | Input | Result |
| --- | --- | --- |
| [`transcriber`](rescore/transcriber/) | MP3 recording | A full-score draft with separate estimated instrumental parts, editable JSON and evidence for review |
| [`arranger`](rescore/arranger/) | Full MusicXML score or Rescore full-score JSON and a player roster | A validated request for an ensemble score. The arrangement engine is a future step. |

## Transcribe an MP3

Recordings are not included. Supply your own, and use only material you have permission to process.

Install [uv](https://docs.astral.sh/uv/) and follow the [one-time model setup](docs/transcription-workflow.md#1-prepare-the-local-environment). From the project root, run

```sh
uv run --python 3.12 --extra beats --extra pretrained rescore transcribe "recording.mp3" --tracker model -o output/draft-01.musicxml
```

Choose a fresh output stem each time. Open `draft-01.musicxml` in a notation editor, edit a copy of `draft-01.json` and consult `draft-01.evidence.json` for uncertain notes. The transcriber uses the whole performance to infer the written pulse, note values, instrument lines and a small number of printed tempo changes. It never selects a target ensemble or simplifies the music.

The default is the [v13 research checkpoint](rescore/transcriber/model/written-score.md). The automatic instrument model covers 11 orchestral instruments. Dense doublings, percussion and instruments outside that vocabulary need editorial review. [The workflow](docs/transcription-workflow.md) explains how to check them, engrave separate parts and records how one edition was reviewed.

## Check an arrangement request

List one entry per player in [the example roster](examples/ensemble.json). Each entry names an instrument and an ability of `beginner`, `intermediate` or `advanced`. Two players can play the same instrument at different levels. An explicit `player_count` must match the list. If omitted, the count comes from the list.

```sh
uv run --python 3.12 rescore arrange output/draft-01.musicxml --ensemble examples/ensemble.json --check
```

This command accepts an independently supplied partwise MusicXML file or a Rescore full-score JSON file. It needs no MP3 or acoustic model. It reports the source part count, target players and `simplify: false`. Add `--simplify` to request adaptation to each player's ability. Validation leaves the input intact and writes no score. [`ArrangementEngine`](rescore/arranger/contract.py) defines where a future implementation will write the ensemble MusicXML.

## Other commands

Run `rescore --help` (with uv, `uv run --python 3.12 rescore --help`). [AGENTS.md](AGENTS.md) describes the working rules for an agent, including the earlier lead-sheet workflow (`run`, `analyze`, `plan`, `arrange`, `review`, `export`).

```sh
uv run --python 3.12 rescore run recording.mp3 -e wind-quintet -o output/winds.musicxml
```

Some optional detectors need locally trained weights under `data/`, which are not included. Training and evaluation scripts are in `benchmarks/`. Their datasets and results are not included.

## Tests

```sh
uv run --python 3.12 --extra test pytest -q
```

## Model files and licences

`nmp.onnx` is the unmodified model from Spotify's [Basic Pitch 0.4.0](https://pypi.org/project/basic-pitch/0.4.0/). Its [Apache 2.0 licence](rescore/transcriber/model/LICENSE) and [notice](rescore/transcriber/model/NOTICE) accompany it.

`written-score.npz` is a local research model. Check the source dataset and model terms before sharing it or using it outside that context. See [its notes](rescore/transcriber/model/written-score.md).

Optional third-party models downloaded at run time have their own terms. MuScriptor and SheetSage2 weights are CC BY-NC 4.0.
