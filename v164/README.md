# v1.64 — focused single-character deletion recovery

CPU-only experiment starting from v1.59. Generate 1,744 single-character insertion alternatives from the fit-only lexicon (excluding combining marks), with local CTC scores available for 1,238. Eleven alternatives are individually helpful against the development references. Test 54 heuristic scoring families using cached word and whole-line posteriors.

Fine-tune a warm-start CNN-BiGRU word recognizer on 5,389 real word images, with shorter and longer negative transcriptions. There are 444 real single-deletion OCR pairs in the fit data; other negatives are generated. Select the checkpoint by accuracy on 758 pairs from 544 inner word crops. Pair accuracy: 57.92%, 62.14%, 60.95%, 59.63% (epochs 0–3); select epoch 1. This is pair-ranking accuracy, not OCR CER. Run fresh inference on the dev word crops and evaluate 54 additional scoring families.

| Experiment | Best fixed-family errors | Nested errors | Nested WER |
|---|---:|---:|---:|
| Cached insertion recovery | 273 | 273 | 36.92% |
| Fine-tuned recovery model | 273 | 276 | 37.32% |

Retain v1.59 (273/2258, 12.09% CER). The trained nested policy worsens three lines and improves none. Same repeatedly exposed 43 development lines in five groups, no independent test. No new full-line inference or training of the main pretrained recognizer.

## Run
With earlier experiment archives and v1.59 outputs in the working directory:

    python v164/recover.py --root . --out v164
    python v164/train_recovery.py --root . --out v164

Requires the v132 vocabulary, v137 word-model weights/posteriors, v158 wide model/posteriors, v124/v125/v126 crops and metadata, the earlier full-line CTC streams and MAKHZAN fit and dev data. Keep features, predictions, manuscript text, weights and images local.
