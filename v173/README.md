# v1.73 — CPU 2D attention word recognizer and agreement

The original v1.59 full-line prediction cache remains the baseline. This experiment trains a new local word reader from actual 5,389 fit image crops, not vision agents or edition retrieval. 84,709 parameters: CNN -> 72 spatial tokens -> autoregressive attention decoder, with an independent length head. Train 10 epochs; fine-tune another 8 epochs with real OCR negatives or deletions. The initial checkpoint is chosen by inner NLL; the refined checkpoint by the documented composite inner pair/deletion/NLL score (epoch 7). The 544 inner word crops use reference-guided alignment, an optimistic limitation. Refined 85.22% pair accuracy on 2,720 synthetic corruptions, 62.20% on 783 deletion pairs; free greedy word CER remains 78.13% (1758/2250).

Fusion: 30,141 word candidates including anchors across 544 clean inner, 155 aligned actual inner greedy errors, 543 simulated deletion inner, 438 dev word cases. Fit-only lexicon and image-conditioned scores. Fixed-policy selection on inner; learned risk model cross-fitted by the four inner manuscript groups, then refit on inner, without dev labels. Fixed policies abstain on dev; learned-all 274/2258 and 179/493. The learned insertion policy gives 280/2258.

Post-hoc agreement of v172 conservative and v173 learned-all exact character edits yields 272/2258 (12.0461%) and 181/493 (36.7140%), one changed line. Nonconflicting union yields 275/2258 and 178/493. These are exploratory, repeatedly exposed dev43 results, not independent test. A three-model vote using v164 is an additional exploratory ablation (273 errors); its earlier thresholds were dev-group calibrated. No promotion until independent evaluation. Main upstream line checkpoint remains unavailable; fresh word-crop inference is NOT a fresh standalone full-line system.

## Run
From the private `ocrwork` directory, with v124, v125, v126, v127, v122, v159, v172 and MAKHZAN_v141/data:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python v173/train.py --root . --out v173 --epochs 10
python v173/refine.py --root . --out v173/refined --epochs 8
python v173/fusion.py --root . --out v173
python v173/merge.py --root . --out v173
```

Dependencies: Python, CPU torch, numpy, rapidfuzz, scikit-learn. Private weights and manuscript-derived outputs are included in the private results archive, not in public Git. The primary metric remains CER, not WER. Do not select by looking at further dev labels.
