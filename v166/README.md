# v1.66 — multi-scale residual temporal recognizer

CPU experiment: extend the v158 wide CNN-BiGRU recognizer with parallel dilated temporal convolutions (dilations 1, 2, 4), layer normalization and a zero-initialized residual merge. Warm-start from v158; train all layers on 712 usable fit lines (230 Nastaliq, double loss weight), 5 epochs. Select by greedy CER on 60 disjoint inner lines. Continue for 8 epochs, adding 240 synthetic short lines per epoch from fit-only labeled Nastaliq word crops (1,920 generated instances), with synthetic loss weight 0.5. Both stages have 66,657 parameters. Inner CER: 2344/3580 -> 2204/3580 -> 2182/3580. Standalone dev CER: 1486/2258 and 1477/2258, respectively.

Fresh auxiliary line inference is used to score 22,164 cached candidates (22,024 finite) with exact CTC. Ten policy families per stage; group-held-out fitting, inner cross-fitted calibration, and baseline abstention. Best fixed families retain v159 (273 errors, 182 word errors), first nested policy has 278 errors and 187 word errors, mixed nested policy has 277 errors and 186 word errors. No promotion.

## Reproduce

From the earlier working directory with MAKHZAN_v141 data, v158/wide weights, v126 word crops, v157 candidates/features, v150 and v159 predictions:

    python v166/train_lines.py
    python v166/fuse.py
    python v166/mixed/train_lines.py
    python v166/fuse.py --mixed

The main pretrained HPMD/Kraken checkpoint is not available locally. This experiment modifies an auxiliary recognizer, not the original pretrained model. The same 43 development lines have been repeatedly exposed. No independent test. Do not publish images, references, predictions, candidate text or model weights without permissions.
