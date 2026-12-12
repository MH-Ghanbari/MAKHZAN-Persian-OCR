# v1.59 — targeted diacritic restoration (CPU)
Baseline: v1.50, 278/2258 character errors and 184/493 word errors on 43 repeatedly exposed Nastaliq development lines (five manuscript groups). Two experiments: (1) 17,113 mark-only alternative line strings rescored with three cached CTC streams and fit-only lexical/context priors; (2) 5,389 real word crops, 141 marked, used to train a logistic image classifier (544 inner crops, 18 marked, AP 0.0373 vs prevalence 0.0331; AUC 0.5434). The crop-aligned lexical variant generator yielded 75 proposals. Its lexical-only policy, threshold selected on the other groups, reached 273/2258 CER (12.0903%) and 182/493 WER (36.9168%); 2 lines improved, 41 tied, none worse versus the v150 baseline. Nested family selection reached 274/2258 CER and 183/493 WER. The image classifier did not drive the best result. No independent test; the baseline, candidate alignment and evaluation set were repeatedly exposed, so the apparent improvement is exploratory. The single-edit oracle from the first experiment (261 errors) is specific to those mark candidates, not comparable to the prior pooled oracle.

## Run
Extract MAKHZAN_Paper_Pilot_v128.zip, MAKHZAN_v141_Ketaba_Curriculum_Kit.zip, and MAKHZAN_v150_Joint_Edit_Results.zip into a common working directory. Copy this version's scripts into v159/ there. Run from that directory:

    python v159/marks.py --root . --out v159
    python v159/word_visual.py --root . --out v159

Requires Python, torch (CPU), numpy, rapidfuzz, scikit-learn. The scripts use existing CTC posterior tensors and real cached image crops. Raw corpus, checkpoints from older versions and intermediate arrays are supplied separately by those archives, not by the code repository.
