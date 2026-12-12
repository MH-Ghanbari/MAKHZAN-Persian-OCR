# v1.70 — Reproduction audit (not a promoted OCR model)

The original v1.67 private reading files were unavailable. The dev manifest and references have the pinned SHA-256 values recorded in v1.67. All 43 dev43 images were displayed to ChatGPT in ordered image packs (autocontrast, rotation for diagonal text, additional crop magnification for selected lines). One direct visual transcription was saved before opening reference text for this run. No edition retrieval, four-reader inference or consensus was performed. Scoring uses NFC, the same Arabic-to-Persian character fold and whitespace normalization, with Levenshtein character and token distances.

Fresh direct reading: 407/2258 CER (18.02%), 230/493 WER (46.65%). This is not a reproduction of the v1.67 full pipeline, nor an independent held-out test. The reported v1.67 171/2258 (7.57%) remains unverified by this audit. No model promotion. See reproduction_audit.json for hashes and group metrics. Private predictions remain outside Git.

To reproduce the original recorded result, obtain the four original private JSONL files matching v167/summary.json and run v167/replay.py with the pinned v1.17 kit. To score the fresh predictions, use v167/benchmark.py with --subset dev43 and the matching manifest and references.
