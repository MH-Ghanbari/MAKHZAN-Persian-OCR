# v1.62 — noisy-channel and contextual mark ablation

Two CPU experiments: 36 scoring families over 3,828 cached v1.61 candidates, using confusion counts cross-fitted by manuscript group; and 27 contextual lexical mark families over 84 attested mark variants. Both nested policies abstained on all five groups; neither improves v1.59.

Run with the prior experiment archives in the working directory:

    python v162/channel.py --root . --out v162
    python v162/marks_context.py --root . --out v162
    python v162/paper_audit.py --root . --out v162

The third script compares the cached native Persian and Arabic OCR streams and v1.50/v1.59 on the identical 43 Nastaliq lines. The paired group bootstrap (10,000 resamples) for v1.50 to v1.59 improvement gives a descriptive 2.5/50/97.5 percentile of 0.000/0.221/0.548 percentage points. Only five manuscript groups, repeated development and model selection on the same corpus mean this is not confirmatory inference.

For a paper, freeze the selected pipeline and normalization, verify pretrained-model provenance and disjoint manuscript splits, test on new manuscript groups, compare native OCR and strong contemporary baselines under identical conditions, and report ablations, runtime and historical-spelling preservation. Related datasets: OpenITI MAKHZAN (https://doi.org/10.5334/johd.465), HPMD (https://arxiv.org/abs/2609.34490). Related methodological work: https://arxiv.org/abs/2510.06743. No claim of novelty or SOTA is established.

No new image forward passes and no independent test. Raw references, predictions, images and weights remain outside this public repository.
