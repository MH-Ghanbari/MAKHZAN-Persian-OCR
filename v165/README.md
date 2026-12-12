# v1.65 — visual retrieval and approximate minimum Bayes risk

CPU experiments starting from v1.59. HOG and downsampled ink descriptors retrieve labeled fit word crops or pseudo-labeled words from other lines of the same manuscript. 5,389 fit crops, 544 inner crops, 421 mapped dev crops. 4,352 edit candidates, 45 individually helpful; 36 scoring families. Unconstrained inner word retrieval exact accuracy is 2.76% (all) and 2.21% (Nastaliq-only). Same-manuscript retrieval is transductive, with no reference labels in retrieval.

Approximate MBR evaluates 18 policies on the existing 52,328-candidate lattice. Softmax weights on discriminative scores are not calibrated posterior probabilities. Both nested experiments retain 273/2258 CER (12.09%) and 182/493 WER (36.92%); no promotion. The main pretrained recognizer's weights were not present in the working files. The 43 dev lines have been repeatedly exposed; no independent test or new full-line inference.

## Run
From the earlier experiment working directory, with v124/v125/v126 crops, v157 lattice and v159 predictions:

    python v165/retrieve_images.py --root . --out v165
    python v165/mbr.py --root . --out v165

Requires opencv-python-headless in addition to prior dependencies. Keep manuscript images, predictions, references and weights outside the public repository.
