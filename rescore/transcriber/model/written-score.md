# Written-score model

`written-score.npz` is the local Rescore development checkpoint **v13**, reassembled from the same fitted components as `output/written/models/dev-v13.npz`. The original SHA-256 is `c70f5a54e60657eefda69097200ce4b6ae308e4206451e57bff6c1202c33385e`. The bundled SHA-256 is `0a865d2bc68fe6be811aa50a0646b0e1f395cfe237704606ea1f0b1645e80e65`. The archive has format version 1. It contains numerical predictors and their configuration. No audio or score is needed to load it.

The fitted components use the training portion of BSED, additional non-overlapping concert windows and a symbolic metre model. The attack threshold is 0.28. The instrument model combines a spatial classifier with a contextual network (seed 19, epoch 8, 65% neural weight). Continuity is 0.25 and the doubling threshold is 0.38. The shared subdivision grid, pickup handling, coherent endings, bar reconsideration and closing-phrase pass are enabled.

The original archive reported a neural weight of 0.50 in its descriptive JSON. Both the evaluation code and the transcriber used the actual value in `parts.neural_weight`, 0.65. The bundled metadata corrects that discrepancy. Every one of the 44 numeric arrays is byte-identical to v13.

We selected this checkpoint for instrument-labelled written notes after MusicXML export. See `docs/transcription-workflow.md` for the comparison, its limitations and the difference between automatic drafts and the reviewed Wilde score. The existing fitted components can be reassembled with `python -m benchmarks.written_package --output output/check/reassembled.npz` in the research environment. Standard transcription uses the supplied archive directly.

This is a local research model. Check source dataset and model terms before sharing or using it outside that context. The adjacent Basic Pitch LICENSE and NOTICE apply to `nmp.onnx`. Dettato and Beat This have separate weights.
