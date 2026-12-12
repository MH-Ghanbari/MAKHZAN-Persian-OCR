# v1.68 — Guarded consensus and baseline verification

Experimental branch from v1.67. The private four vision reading files were unavailable, so no v1.67 replay or new CER is claimed. Do not promote this branch.

- Atomic alignment keeps combining marks with their base character.
- Word guard requires full-word agreement and one-to-one token alignment; optional fallback rejects a divergent guided string only if the three direct readings are close.
- Ten local unit tests passed, including 7,225 alignment roundtrips.
- Independently verified the v1.17 manifest/reference hashes recorded by v1.67. All 43 v1.59 prediction IDs match dev43 exactly; rescored baseline 273/2258, 182/493.
- Proxy experiments on related older OCR streams did not improve the guided baseline: late 273 -> 278 errors; early RAG 303 -> 318 (codepoint/atomic) or 331 (word guard/fallback). This does not evaluate vision readings. Related readers can reinforce shared errors.

## Run

    python -m unittest discover -s v168 -v
    python v168/audit.py --root /path/to/old/workdir --kit /path/to/MAKHZAN_v117_GPU_Training_Kit.zip --out audit.json

When the original private readings become available, first verify them using v167/replay.py. Then run:

    python v168/guarded.py --guided /path/to/hinted.jsonl --direct /path/to/ink.jsonl /path/to/context.jsonl /path/to/historical.jsonl --mode atomic --output /private/new.jsonl

Compare all policies with the frozen v167 baseline under the same benchmark. The current 7.57% dev43 and 6.82% dev60 values are the reported v1.67 results, not independently reproduced here. Freeze the selected architecture and evaluate on unseen manuscript groups, including text absent from the edition database, before claiming generalization. Keep all private data outside Git.
