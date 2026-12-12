# v1.63 — consensus, phrase retrieval and real OCR confusion channel

CPU experiments starting from v1.59. Seven related source families (23 policies) generate 86 distinct line-local edit alternatives; they are not independent models. Fit-only retrieval indexes 19,153 phrases of length 2–4 words and generates 1,411 alternatives, 65 individually beneficial against development references. The mark-only ablation uses the same candidates. A fit-only confusion channel learns from 2,790 real aligned OCR word-error pairs, 858 Nastaliq, and rescores the v1.61 candidates.

| Experiment | Best fixed-family errors | Nested errors | Nested WER |
|---|---:|---:|---:|
| Consensus | 273 | 273 | 36.92% |
| Phrase retrieval | 273 | 273 | 36.92% |
| Phrase mark-only | 273 | 274 | 36.92% |
| Fit-only confusion channel | 273 | 274 | 37.12% |

Retain v1.59. Under 12% requires at most 270 errors on these 2,258 reference characters. The same 43 development lines across five groups were repeatedly exposed, and the upstream baseline is already selected on this set. No independent test or fresh full-line image inference.

## Run
With the earlier experiment archives and v1.61 candidate outputs in the working directory:

    python v163/consensus.py --root . --out v163
    python v163/phrases.py --root . --out v163
    python v163/phrases.py --root . --out v163 --marks
    python v163/fit_channel.py --root . --out v163

Keep manuscript text, references, predictions, images and weights local.
