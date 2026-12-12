# MAKHZAN Persian OCR

Historical Persian handwritten text recognition, with a focus on Nastaliq and local CPU-based error correction.

The method combines a character-level visual classifier with a small spatial-attention word recognizer. The system starts from cached line OCR predictions and accepts character edits supported by both correction streams.

## Results

The development benchmark contains 43 Nastaliq lines from five manuscript groups, with 2,258 reference characters and 493 words.

| Method | Character errors | CER | Word errors | WER |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 273 | 12.090% | 182 | 36.92% |
| Local visual correction | 273 | 12.090% | 180 | 36.51% |
| Spatial-attention correction | 274 | 12.135% | 179 | 36.31% |
| Nonconflicting union | 275 | 12.179% | 178 | 36.11% |
| **Agreement** | **272** | **12.046%** | **181** | **36.71%** |

The agreement policy is retained because character error rate is the primary metric. It changes one line relative to the baseline. Both cached replay and fresh training of the auxiliary models reproduced these counts in the documented CPU environment.

These are exploratory development results, not an independent test result. The development set has been used repeatedly, and the final agreement rule was evaluated post hoc.

## Method

1. **Character correction.** HOG descriptors, spatial ink statistics and connected components represent aligned character crops. Family-specific logistic regression models are trained on 5,272 fit patches. Local CTC probabilities and fit-set word frequencies help restrict corrections.
2. **Word recognition.** A compact convolutional encoder produces 72 spatial tokens. A Transformer decoder predicts characters; a separate head estimates word length. The model has 84,709 trainable parameters and is trained on 5,389 real word crops.
3. **Fine-tuning and scoring.** The word recognizer is fine-tuned using OCR confusions and single-character deletions. Candidate words are scored using image-conditioned probabilities, length evidence and a lexicon constructed from the fit set.
4. **Calibration.** Correction policies are selected using inner validation data. The learned word-level correction model uses manuscript-group cross-fitting on the inner split.
5. **Agreement.** Both streams propose edits to the same baseline transcription. The final result applies only identical edits proposed independently by both streams. No reference text is used to construct the agreement.

The attention model is a supplementary candidate scorer rather than a strong standalone reader. Its refined checkpoint achieves 85.22% pair-ranking accuracy on 2,720 inner comparisons; its free-running word CER is 78.13%.

## Requirements

Tested on Linux, Python 3.13.5, with PyTorch 2.10.0+cpu. A GPU is not required for the auxiliary training stages.

```bash
git clone https://github.com/MH-Ghanbari/MAKHZAN-Persian-OCR.git
cd MAKHZAN-Persian-OCR
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` and set thread environment variables using PowerShell if needed.

## Private research inputs

The repository contains one Python entry point, `mahkzan.py`. Manuscript images, transcriptions, third-party weights, cached probabilities and intermediate research artifacts are not distributed here. The original research workspace is required.

Arrange the supplied private archives so their `ocrwork` directory has the following layout:

```text
ocrwork/
  MAKHZAN_v141/data/
    fit_references.jsonl
    inner_references.jsonl
    dev100_references.jsonl
  v122/predictions.json
  v124/patches.json
  v124/patches.npz
  v125/words.json
  v125/inner_negatives.json
  v126/expanded.json
  v126/expanded.npz
  v127/features_locked.json
  v159/word_visual_predictions.json
  v172/conservative_predictions.json
  v173/predictions.json
```

The versioned directory names above refer to the private inputs, not separate source-code directories. Recover the inputs from the private CPU handoff and correction-model results archives. Only the baseline, two frozen correction streams and reference JSONL are needed for replay.

### Replay the recorded experiment

```bash
python mahkzan.py replay --root /path/to/ocrwork --out results-replay
```

Inspect `results-replay/merge_report.json` for aggregate metrics and `merge_predictions.json` for the corrected transcriptions. The agreement result should be 272/2258 character errors and 181/493 word errors.

### Retrain the correction models

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
python mahkzan.py train --root /path/to/ocrwork --out results-train
```

The command trains the local visual classifiers, trains the spatial-attention model for 10 epochs, fine-tunes it for 8 epochs, calibrates the correction streams and evaluates their agreement. It writes the model checkpoints, training histories, predictions and reports under `results-train/local/` and `results-train/attention/`. The final comparison is in `results-train/attention/merge_report.json`.

Choose a new output directory for each run. The script does not overwrite existing output directories or modify the supplied private inputs. Load only trusted research artifacts.

## Evaluation protocol

The private dataset has 740 fit lines, 60 inner validation lines and 100 development lines. The historical dev43 benchmark is the 43-line Nastaliq subset defined by the frozen baseline IDs. The fit, inner and development manuscript groups are disjoint.

CER is the total character edit distance divided by the total number of reference characters. WER uses word-token edit distance and the total reference word count. Text is normalized to Unicode NFC, Arabic yeh/kaf variants are folded and whitespace is collapsed. Diacritics and zero-width non-joiners are preserved.

## Limitations and future work

The upstream line recognizer weights were not available when the experiments were conducted. Both modes depend on existing aligned crops and cached baseline predictions. The training mode reruns the auxiliary neural and statistical models, but does not perform new end-to-end OCR of arbitrary manuscript images. Some validation crops use reference-guided alignment. The earlier baseline was developed on the same exposed development set.

The next steps are to recover or replace the upstream recognizer, evaluate on unseen manuscript groups, and investigate GPU-assisted training of a complete visual recognizer. A final held-out evaluation is needed before making generalization claims.

Earlier experiments and negative results are retained in the [archive branch](https://github.com/MH-Ghanbari/MAKHZAN-Persian-OCR/tree/archive/pre-cleanup-v173) and [spatial-attention experiment branch](https://github.com/MH-Ghanbari/MAKHZAN-Persian-OCR/tree/experiment/v173-spatial-attention).
