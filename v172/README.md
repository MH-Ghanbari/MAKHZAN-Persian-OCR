# v1.72 — local visual specialists and conservative fusion

CPU-only, no vision agents or edition retrieval. The v1.59 cached system remains the CER baseline (273/2258, 182/493 WER). Original upstream recognizer weights were not present; DNS prevented downloading them. All three experiments use newly fitted local classifiers on cached aligned image crops, not fresh full-line inference.

1. `local_visual.py`: 1,494-dimensional HOG, spatial ink and small connected-component descriptors. Train ten family-specific logistic models and a mark classifier on 5,272 fit patches. Select on 1,472 inner patches, with ground-truth alignment (optimistic proxy). 224 -> 214 inner family errors; dev letter edits increase CER to 349/2258. Only 72 fit marked patches and 10 inner positives: mark policy abstains. One logistic model reached iteration limit; result is retained as executed.
2. `conservative.py`: calibrate a strict word-aware gate on 900 simulated high-quality inner anchor instances using actual local CTC confusions. Fit-only lexical counts. 73 policies, chosen on inner, not dev. Dev 273/2258 CER, 180/493 WER; eight lines changed, four improve CER, three worsen, one ties. Not a CER improvement; exploratory WER improvement.
3. `learned.py`: three-way expected gain/harm classifier on 143,660 fit-derived candidate instances (fit visual model predictions are in-sample, an optimistic limitation). Threshold selected on 900 simulated inner anchors. Dev 281/2258 CER, 188/493 WER. Do not promote.

Fit, inner and dev groups are disjoint, but the dev set has been repeatedly exposed in earlier versions. Simulated inner observations are not independent samples and not full OCR evaluation. The original v159 pipeline is cached; these tests cannot establish standalone performance or unseen-manuscript generalization.

## Run
Place this directory under `ocrwork/v172` alongside `v124`, `v122`, `v159`, and `MAKHZAN_v141/data` from the private CPU handoff.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python v172/local_visual.py --root . --out v172
python v172/conservative.py --root . --out v172
python v172/learned.py --root . --out v172
```

Requirements: Python, numpy, opencv-python-headless, scikit-learn, rapidfuzz, joblib. Do not load joblib files from untrusted sources. Keep private predictions, images and model artifacts outside public Git.
