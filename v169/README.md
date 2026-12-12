# v1.69 — Risk-aware consensus (experimental)

Require agreement from the ink reading and at least one other reading, a one-to-one aligned word, an edit distance at most two base-letter clusters, and attestation in the fit-only lexicon. Require a frequency ratio of at least two for unanimity or four for two votes, with additive smoothing of 0.25. Otherwise preserve the guided reading.

## Evaluation
Three synthetic corruption scenarios, ten repeats on the same 60 inner reference lines (600 line instances per scenario). Fit, inner and dev manuscript groups are disjoint. The 3,638-word lexicon uses only fit references. Seed 169. Synthetic tests probe behavior, not image recognition accuracy. Repeated instances are not independent samples.

| Scenario | Guided errors | Atomic consensus errors | Risk guard errors |
|---|---:|---:|---:|
| Independent | 697 | 133 | 304 |
| Correlated | 409 | 922 | 239 |
| Edition noise | 1678 | 428 | 752 |

Each scenario has 35,800 reference characters. The risk guard improves robustness to the simulated correlated-error regime but loses to ordinary consensus in the other two. On old cached OCR proxies, late baseline 273 -> 278 and early baseline 303 -> 305 errors. Do not promote. Frequency can bias against rare historical spellings; word-only alignment does not repair split/join errors.

## Reproduce

    python v169/evaluate.py --root /path/to/old/workdir --out report.json
    python v169/risk_guard.py --guided hinted.jsonl --direct ink.jsonl context.jsonl historical.jsonl --fit-references /private/fit_references.jsonl --output /private/new.jsonl

The original v167 vision reading files are not available here. The reported v167 CER remains 7.57% on dev43, unverified by an independent replay. No new v167 CER, no independent test. Keep references, private readings and model artifacts outside Git.
