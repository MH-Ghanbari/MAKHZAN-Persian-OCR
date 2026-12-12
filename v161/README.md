# v1.61 — Lexical retrieval and benefit/harm ranking

CPU experiment starting from v1.59 lexical predictions. The fit-only vocabulary contains 988 recurring words from 740 reference lines. Candidate generation includes one- and two-character edits, supported splits and joins. Three cached CTC streams are rescored exactly. The second stage trains separate logistic benefit and harm classifiers, with group-weighted training and inner group cross-fitted threshold/family selection (18 families).

## Reproduce

From the experiment working directory containing the earlier archives and the v1.59 outputs:

    python v161/retrieve.py --root . --out v161
    python v161/rank.py --root . --out v161

See v159/README.md for prerequisites. Candidate and prediction files contain manuscript text and must remain local.

## Result

3,828 candidate edits: 51 helpful, 3,408 harmful, 369 neutral against the development references. Five split/join candidates. Best fixed-family and nested learned policy: 273/2258 CER (12.09%), 182/493 WER (36.92%), identical to baseline. Nested heuristic policy: 274 errors. All nested learned thresholds disabled edits. The single-edit oracle reaches 248/2258 (10.98%) with access to references; this is not a practical result or comparable to the prior pooled oracle.

Do not promote v1.61 over v1.59. The same 43 development lines and five manuscript groups were repeatedly exposed; no independent test or new image forward pass was performed.
