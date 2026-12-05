#!/bin/bash
# OVO-Bench, all 12 tasks with the official prompts and scorer (paper OVO-Bench tables).
# Needs the vLLM server, the videos under data/OVO-Bench/src_videos, the annotations,
# and a clone of github.com/JoeLeelyf/OVO-Bench in ext/OVO-Bench.
set -euo pipefail
cd "$(dirname "$0")/.."
ANN=data/OVO-Bench/ovo_bench_new.json
mkdir -p runs results

# real-time + backward (multiple choice): present view and history view
python scripts/prepare_data.py ovo --ann $ANN --root data/OVO-Bench/src_videos --out data/ovo.jsonl
R="python scripts/vlm_eval.py --items data/ovo.jsonl --dataset ovo"
$R --strategy recent:4 --out runs/ovo_recent_4.jsonl
$R --strategy recent:4+uniform:32 --out runs/ovo_recent_4_uniform_32.jsonl
# present-history fusion (average of the two runs' option probabilities)
python scripts/official.py ovo-fuse --ann $ANN --a runs/ovo_recent_4.jsonl \
    --b runs/ovo_recent_4_uniform_32.jsonl --out results/ovo_br_fusion.json

# forward active responding (REC, SSR, CRR): one probe per test point
python scripts/ovo_forward.py --ovo-repo ext/OVO-Bench --ann $ANN \
    --videos data/OVO-Bench/src_videos --out results/ovo_forward.json

# official scorer
python scripts/official.py ovo-score --ovo-repo ext/OVO-Bench --br results/ovo_br_fusion.json \
    --fw results/ovo_forward.json --out results/ovo_all_official.json
