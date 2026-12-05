#!/bin/bash
# MemInStream, full pipeline (paper Table 1). Needs: the vLLM server (serve_vlm.sh),
# the videos under data/MemInStream, the annotations, and a clone of the official
# repo in ext/MemInStream (github.com/HKUST-LongGroup/MemInStream).
set -euo pipefail
cd "$(dirname "$0")/.."
ANN=data/MemInStream/annotations.json
mkdir -p runs results

# 1. questions (all 3,799, multi-answer included) and SigLIP 2 embeddings, 1 per second
python scripts/prepare_data.py meminstream --multi --ann $ANN --root data/MemInStream --out data/meminstream_all.jsonl
for i in 0 1 2 3; do python scripts/embed_frames.py --items data/meminstream_all.jsonl --out emb/mis --shard $i/4 & done; wait
python scripts/embed_frames.py --items data/meminstream_all.jsonl --out emb/mis --questions

R="python scripts/vlm_eval.py --items data/meminstream_all.jsonl --dataset mis --emb emb/mis"
# 2. Glance + Point
$R --ask locate --strategy coarse:64 --out runs/mis_locate64.jsonl
# 3. Inspect (official "select all correct options" prompt)
$R --loc runs/mis_locate64.jsonl --strategy recent:4+loc:24+win:16+uniform:8 --out runs/mis_gpi.jsonl
# 4. baselines on the same frozen model
$R --strategy recent:30 --out runs/mis_recent_30.jsonl
$R --strategy recent:4  --out runs/mis_recent_4.jsonl

# 5. official format and official scorer (free text and answer commitment)
for run in gpi recent_30 recent_4; do
  for mode in commit freetext; do
    out=results/mis_${run}_${mode}
    python scripts/official.py mis --ann $ANN --pred runs/mis_$run.jsonl --mode $mode --out $out.jsonl
    (cd ext/MemInStream/qwen-eval && python score_predictions.py --input ../../../$out.jsonl \
        --report ../../../${out}_report.json --details ../../../${out}_details.jsonl | tail -2)
    python scripts/official.py mis-categories --ann $ANN --details ${out}_details.jsonl
  done
done

# 6. evidence localisation on the development split (paper Table "Localisation")
python - <<'PY'
import json
ids = set(open("splits/mis_dev_ids.txt").read().split())
with open("data/mis_dev.jsonl", "w") as f:
    for l in open("data/meminstream_all.jsonl"):
        if json.loads(l)["id"] in ids:
            f.write(l)
PY
python scripts/vlm_eval.py --items data/mis_dev.jsonl --dataset mis --emb emb/mis --ask locate \
    --strategy coarse:64 --out runs/mis_dev_locate64.jsonl
python scripts/localisation.py --items data/mis_dev.jsonl --emb emb/mis --loc runs/mis_dev_locate64.jsonl
