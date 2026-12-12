# MAKHZAN Persian OCR

Research experiments on historical Persian handwritten text recognition, with a focus on Nastaliq, character-level error correction and CPU-compatible decoding.

This repository contains research scripts, not a standalone pretrained OCR product. Manuscript images, transcriptions, third-party weights, and intermediate arrays are kept outside the public repository.

## Latest experiment v1.67

[Vision readings with edition-assisted correction](v167/README.md) reached **171/2,258 character errors (7.57% CER)** and 145/493 word errors (29.41% WER) on the reconstructed 43-line development subset. On all 60 Nastaliq lines in dev100 the new method reached 211/3,094 (6.82% CER).

This experiment uses three vision readings, a fourth reading with optional Ganjoor matches, and local character alignment. The result is exploratory. The earlier 43 line IDs could only be inferred from group counts. The older v1.59 lexical policy remains the CPU-only reference. For exact replay use the separately held reading caches.

## Earlier development results

| Version | Character errors / 2258 | CER |
|---|---:|---:|
| v1.25 | 291 | 12.89% |
| v1.43 | 289 | 12.80% |
| v1.48 | 280 | 12.40% |
| v1.49 | 279 | 12.36% |
| v1.50 | 278 | 12.31% |
| v1.59 (best exploratory policy) | 273 | 12.09% |
| v1.59 (nested family selection) | 274 | 12.13% |

All results are from the same repeatedly exposed 43-line development set (five manuscript groups), not an independent test. v1.60 through v1.66 did not improve v1.59. The best v1.59 WER is 182/493 = 36.92%.

## Previous experiment: v1.61

[Lexical retrieval and benefit/harm ranking](v161/README.md) tested 3,828 candidate edits; the nested learned policy retained the baseline (273 errors). v1.59 remains the best exploratory version.

## Previous experiment: v1.62

[Noisy-channel and contextual mark ablation](v162/README.md) tested 63 scoring families, retaining the v1.59 baseline. A paired manuscript-level audit compares native streams and reports descriptive uncertainty; no independent test has been performed.

## Previous experiment: v1.63

[Consensus, phrase retrieval and real OCR confusion channel](v163/README.md) retained the v1.59 baseline. Four ablations did not reduce development CER below 12.09%; the target under 12% requires three fewer character errors.

## Previous experiment: v1.64

[Focused deletion recovery](v164/README.md) fine-tuned a word recognizer on 5,389 crops. Inner pair-ranking accuracy improved to 62.14%, but the nested OCR result was 276 errors; v1.59 remains best.

## Previous experiment: v1.65

[Visual retrieval and approximate MBR](v165/README.md) retained the v1.59 baseline. Main recognizer weights were unavailable; no independent test.

## Previous experiment: v1.66

[Multi-scale residual temporal recognizer](v166/README.md) trained a new auxiliary visual architecture and a synthetic line curriculum. Neither improved full-system CER; retain v1.59.

## Reproduction

The v1.59–v1.66 scripts require the separately retained original experiment archives, cached CTC posteriors and word crops. Install CPU PyTorch and the dependencies in requirements.txt. See v159/README.md. Earlier experiment history is retained in the local Git bundle and is not yet imported into this remote.

## Versioning

Record each experiment in its own directory, including baseline, data split, CER/WER, and negative results. Keep the best configuration separate from the most recent experiment.
