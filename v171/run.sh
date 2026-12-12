#!/usr/bin/env bash
# Run from the extracted private handoff root with the pinned checkpoint available.
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
export RUN="${RUN:-runs}"
export OCR_ROOT="${OCR_ROOT:-ocrwork}"
export HPMD="${HPMD:-recognition.safetensors}"
mkdir -p "$RUN"
if [ -e "$RUN/selection.json" ]; then
    echo "Choose a fresh RUN directory to preserve the frozen experiment" >&2
    exit 1
fi
stage() {
    local log="$1"
    shift
    python -u "$@" 2>&1 | tee "$RUN/$log.log"
}
stage baseline verify_baseline.py --root "$OCR_ROOT"
stage tests "$code/test_v171.py"
stage features "$code/data171.py" 1.35 1.0 1.7
stage multi "$code/train.py" multi --multi
stage full "$code/finetune.py"
stage trim "$code/train.py" trim --trim --epochs 6 --seed 173
stage search-multi "$code/search.py" multi
stage search-full "$code/search.py" full
stage views "$code/views.py"
stage freeze "$code/freeze.py"
stage predict "$code/predict.py"
stage score "$code/score.py"
