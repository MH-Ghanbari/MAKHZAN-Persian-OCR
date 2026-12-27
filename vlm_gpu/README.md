# GPU VLM domain adaptation — MAKHZAN

**27 December 2026.** This is a separate experiment; the original CPU pipeline on `main` is unchanged.

## Verified finding

The archived December 9 run was not CPU-only: the saved metadata and SHA-256 verified raw files from Drive identify three model runs on a Tesla T4 (100 predictions each). We independently recomputed all saved aggregate edit counts and cross-checked the 43-line CPU result. There was no new CUDA inference in the Dec 27 environment. The old metadata records BF16 on T4; this is the recorded software dtype, not evidence that native BF16 executes on that GPU. The new runner chooses FP16 unless native BF16 is supported.

| Method | Dev100 CER | Dev100 WER | Dev43 CER | Dev43 WER |
|---|---:|---:|---:|---:|
| Frozen historical HTR | 28.074% | 72.570% | — | — |
| Qwen2.5-VL-3B | 54.566% | 88.138% | 70.195% | 93.509% |
| CHURRO-3B | 160.412% | 191.598% | 175.819% | 204.260% |
| LightOnOCR-2-1B | 156.485% | 156.672% | 242.294% | 192.698% |
| Final CPU agreement | — | — | 12.046% | 36.714% |

Dev43 is a previously exposed easy-to-compare Nastaliq subset (43 lines, five manuscript groups); dev100 includes 100 exposed lines, 60 in Nastaliq. **Do not compare the 12.046% dev43 score directly with the dev100 scores.** CER/WER may exceed 100% due to insertions. The VLMs never beat final CPU agreement on any of the 43 individual lines. On dev100, Qwen improved 6, tied 3, and worsened 91 lines relative to frozen HTR. CHURRO and LightOn reached the 512-token generation cap on 9 and 7 lines respectively. Truncation does not explain all errors; domain mismatch and hallucination are plausible contributors, not established causal claims. See `archive_metrics.json` for script-wise comparisons and strict NFC scores.

## Hypothesis and experiment

Rather than treating a raw VLM as a replacement for the strong historical HTR, adapt Qwen to the target orthography and handwritings. The vision encoder continues to process the line images, but is frozen; train LoRA adapters in the language attention projections on 4-bit NF4 weights (QLoRA). The first experiment trains on 240 Nastaliq fit lines, evaluates checkpoint selection on 60 inner lines from four disjoint manuscript groups, and compares with the *same quantized unadapted model*. A second optional arm uses all 740 fit lines, with compute/reporting kept separate. The 100 dev lines should only be evaluated after model/checkpoint selection. This is still development, since it was exposed earlier; a final manuscript-disjoint held-out test and cross-dataset HPMD evaluation are future work.

- Real dataset audit: fit 740/19 groups, inner 60/4 groups, dev100 100/10 groups. Zero exact overlaps in line ID, image SHA-256, manuscript group and page across all pairwise splits. Does not rule out near-duplicates or model pretraining overlap.
- Normalized CER/WER match the original evaluation (NFC, Arabic kaf/yeh folding, whitespace collapse; diacritics and ZWNJ preserved).
- Inference reads only an image manifest; reference labels are read separately for scoring or the fit split for training.
- Model revision is pinned to the recorded Qwen revision. Log GPU, library versions, output hashes, timing, training loss, truncation and peak VRAM.
- The notebook uses the original private GPU kit already archived in the user's Drive. Do not publish images, labels, or predictions containing research data.

## Start in Colab

Open `Run_QLoRA_Colab.ipynb` in Google Colab, choose a **free GPU** runtime (T4 if available), then run in order. The data cell either mounts the user's existing private Drive and reconstructs the original archive or accepts a local copy of the specific GPU kit ZIP. No paid inference API. GPU allocation is not guaranteed. The original source permissions must permit cloud compute.

The steps: 8-line training smoke test, full inner zero-shot run, 240-line QLoRA training (2 epochs), both inner checkpoints evaluated, checkpoint chosen by minimum inner CER (ties use earlier epoch), and optional dev100 evaluation after selection. Long-run progress/checkpoints are saved to a new private Drive folder if Drive is mounted; otherwise local Colab files may disappear when the session ends.

## CLI (CUDA environment)

From this directory, install requirements (PyTorch CUDA separately if needed).

```bash
python -m pip install -r requirements.txt
python evaluate.py audit /private/kit/data --out audit.json
python run_vlm.py train --manifest /private/kit/data/fit/manifest.jsonl --references /private/kit/data/fit_references.jsonl --limit-fit 8 --epochs 1 --out smoke
python run_vlm.py infer --manifest /private/kit/data/inner/manifest.jsonl --out raw_inner.jsonl
python run_vlm.py train --manifest /private/kit/data/fit/manifest.jsonl --references /private/kit/data/fit_references.jsonl --script nastaliq --epochs 2 --out adapters_nastaliq
python run_vlm.py infer --manifest /private/kit/data/inner/manifest.jsonl --adapter adapters_nastaliq/epoch_1 --out adapted1_inner.jsonl
python run_vlm.py infer --manifest /private/kit/data/inner/manifest.jsonl --adapter adapters_nastaliq/epoch_2 --out adapted2_inner.jsonl
python evaluate.py score --manifest /private/kit/data/inner/manifest.jsonl --references /private/kit/data/inner_references.jsonl --prediction raw=raw_inner.jsonl adapted1=adapted1_inner.jsonl adapted2=adapted2_inner.jsonl --base raw --out inner_comparison.json
```

If an adapted model does not improve the inner CER, report that negative result and do not claim GPU gains. The GPU runner was syntax-tested but has **not** been executed in this session; the first smoke test must pass before training. Unit tests cover metric normalization, ID coverage, reference leakage, duplicates and image hashes. Only the archived predictions and dataset audit were executed locally.
