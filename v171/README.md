# MAKHZAN v1.71 independent CPU experiment

This branch trains and evaluates a local line recognizer on already segmented images. Page layout analysis is outside the experiment. Keep v1.59 as a separate cached comparator. Its historical pipeline used earlier prediction sources, including visual model candidates, and cannot be reproduced from the final strings alone. The code here takes no predictions from those versions as input to training, selection or inference.

## Data and provenance

- Private CPU handoff with 900 crops, 19 fit groups, 4 inner groups and 10 development groups. Run the supplied verifier before training. Read both archives' SHA256SUMS files separately if extracting them into the same directory.
- The [HPMD recognizer](https://github.com/saeed5959/persian_handwritten_dataset/tree/0264ebe8db3abbb622e9c0f62d9a701c7a1a0307/WS_recognition) is a local convolutional network with three bidirectional LSTMs and a CTC head. See [Firouzi Daghigh and Iranpour Mobarakeh](https://arxiv.org/abs/2609.34490). The weight URL and mandatory SHA-256 are in hpmd.py. The first 196 nonblank labels agree with the archived codec. No equivalence to the missing downstream tuned weights is assumed.
- The HPMD authors identify the dataset as CC BY-NC 4.0. Separate checkpoint redistribution terms and possible pretraining overlap remain unresolved. Use only under appropriate permissions. No private images, text, predictions, learned statistics or checkpoints are distributed on this branch.
- All evaluation sets in the handoff have been used in prior research. These are exploratory development measurements. No independent manuscript test is available.

## Reproduce

Use Python 3.12 and a CPU PyTorch build. Run from the extracted handoff root containing ocrwork/ and verify_baseline.py. Keep outputs outside the repository. Set CODE to this directory. Place the separately obtained recognition.safetensors at the handoff root or set HPMD to its path.

```bash
python -m pip install -r "$CODE/requirements.txt"
export RUN=runs
bash "$CODE/run.sh"
```

This runs integrity checks, decoder tests, feature extraction, three training jobs, selection, three prediction passes and scoring. Each run should use an empty output directory. The supplied run used two CPU threads for training. Thread scheduling and CPU libraries can affect retraining. The logged times include contention between jobs.

To read new individual **line crops** with the matching private run package, execute the next command in the extracted package root. The language model, checkpoints and frozen source must match selection.json. The original fit and development data are unnecessary for this command.

```bash
python v171/predict.py --output line-predictions.json /path/to/line.png
```

## Protocol

1. Preserve NFC, fold Arabic yeh/kaf variants and collapse whitespace. Keep marks and ZWNJ. Sum Levenshtein edits over lines and divide by the total reference length in characters or whitespace-separated words.
2. Train visual models on 240 Nastaliq fit lines only. Expand the recognizer alphabet with eight fit symbols. Encode in reversed NFD order for CTC. Use a zero-initialized residual adapter between recurrent layers two and three. Compare multi-scale frozen-CNN training, end-to-end training with image jitter and a separate single-scale run removing the known six-pixel crop border.
3. Choose checkpoints by inner greedy character error. Estimate a reverse character model of order up to six from the 740 fit lines. Compare greedy decoding, width-12 CTC prefix beam search, language model weights, length bonuses, crop variants, probability pooling and character voting across widths. Select on 60 inner lines by micro CER, then WER and stable name. Record all candidates including negative results in selection.json. Model selection on 4 groups can overfit.
4. Freeze source, model and language model hashes before predicting development data. The first pass covers dev100, including dev43. Two further passes reload the checkpoint and read dev43 images again. Repeat statistics measure deterministic inference consistency only. The scorer loads dev references and v1.59 text separately, checks all IDs, and reports aggregate and group results. Dev43 overlaps dev100.

## Measured development results

Frozen choice `pool/tightvote/lm65` pooled frame probabilities from three trained models at each width, decoded a CTC beam with a fit-only character model and voted on the three outputs. The inner search compared 108 configurations. The multi-scale, full-network and trimmed checkpoints came from epochs 7, 4 and 6 respectively.

| Input and configuration | Character edits | CER | Word edits | WER |
| --- | ---: | ---: | ---: | ---: |
| Inner 60, selected | 924/3580 | 25.8101% | 488/747 | 65.3280% |
| Dev43, v1.59 cached | 273/2258 | 12.0903% | 182/493 | 36.9168% |
| Dev43, HPMD greedy | 879/2258 | 38.9283% | 479/493 | 97.1602% |
| Dev43, HPMD greedy, trimmed | 885/2258 | 39.1940% | 453/493 | 91.8864% |
| Dev43, multi-scale greedy | 797/2258 | 35.2967% | 415/493 | 84.1785% |
| Dev43, full training greedy | 824/2258 | 36.4925% | 413/493 | 83.7728% |
| Dev43, multi-scale greedy, trimmed | 796/2258 | 35.2524% | 409/493 | 82.9615% |
| Dev43, trim-trained greedy, trimmed | 775/2258 | 34.3224% | 412/493 | 83.5700% |
| Dev43, multi-scale beam, trimmed | 673/2258 | 29.8051% | 347/493 | 70.3854% |
| Dev43, selected | 636/2258 | 28.1665% | 339/493 | 68.7627% |
| dev100, selected | 1428/5628 | 25.3731% | 785/1214 | 64.6623% |
| nastaliq, selected | 850/3094 | 27.4725% | 455/673 | 67.6077% |
| taliq, selected | 152/891 | 17.0595% | 96/183 | 52.4590% |
| naskh, selected | 426/1643 | 25.9282% | 234/358 | 65.3631% |

Three fresh dev43 passes produced identical strings across all 43 IDs. The population standard deviations of CER and WER were zero. These repetitions reuse the same trained weights and give no evidence about seed variance or generalization to new manuscripts.

The selected pipeline improves on the original local recognizer. It remains above 12% CER on dev43. Retain the v1.59 cached score for comparison. No promotion or merge.
