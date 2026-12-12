# v1.60 — similar-letter lexical ablation (CPU)
Tested 165 proposals from fit-only word frequencies, neighboring-word counts and manuscript support, optionally rescored with exact cached CTC. Starts from v150 and independently compares v159. The new mark-only variant had 278 errors; letter-only variants had 280 or more; nested family selection had 284. Retain v159 (273 errors) rather than promoting v160. This is a negative development result, not an independent test.

Run python v160/lexical.py --root . --out v160 after the v159 experiment and its prerequisites. No fresh full-line image inference.
