"""Convert public benchmark annotations into one simple JSONL format.

Each output line is one question:

    id        unique string
    video     absolute path to the video file
    question  text
    options   list of answer options (plain text, no letter prefixes needed)
    answer    index of the correct option
    ask_time  second at which the question is asked
    evidence  list of [start, end] seconds where the answer is shown ([] if unknown)
    never     true if the correct answer is "this cannot be answered from the video"
    group     coarse topic
    task, source

Usage
-----
  python scripts/prepare_data.py meminstream --multi --ann data/MemInStream/annotations.json \
      --root data/MemInStream --out data/meminstream_all.jsonl
  python scripts/prepare_data.py ovo --ann data/OVO-Bench/ovo_bench_new.json \
      --root data/OVO-Bench/src_videos --out data/ovo.jsonl
"""
from __future__ import annotations

import argparse
import json
import os


def meminstream(ann, root, multi=False):
    """Every question has a query time and evidence intervals. Without
    --multi the 37 multi-answer questions are left out."""
    for i, x in enumerate(ann):
        if not multi and not isinstance(x.get("correct_index"), int):
            continue                                   # a few multi-answer items
        yield dict(
            id=f"mis-{i}", video=os.path.abspath(os.path.join(root, x["video_path"])),
            question=x["question"], options=x["options"], answer=x["correct_index"],
            ask_time=float(x["query_time"]),
            evidence=[[float(a), float(b)] for a, b in x.get("evidence", [])],
            never=False, group=x.get("Area") or x.get("source_dataset", ""),
            task=x.get("level2", ""), source="MemInStream")


OVO_MCQ = {"EPM", "ASI", "HLD", "STU", "OJR", "ATR", "ACR", "OCR", "FPD"}


def ovo(ann, root):
    """Multiple-choice tasks (real-time and backward). HLD questions are
    unrelated to the video and the correct option is 'Unable to answer', so
    they are marked never. OVO-Bench gives no evidence times. The forward
    tasks (REC, SSR, CRR) are run by ovo_forward.py."""
    for x in ann:
        if x["task"] not in OVO_MCQ or "options" not in x:
            continue
        yield dict(
            id=f"ovo-{x['id']}", video=os.path.abspath(os.path.join(root, x["video"])),
            question=x["question"], options=x["options"], answer=int(x["gt"]),
            ask_time=float(x["realtime"]), evidence=[], never=x["task"] == "HLD",
            group=x["video"].split("/")[0], task=x["task"], source="OVO-Bench")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["meminstream", "ovo"])
    ap.add_argument("--ann", required=True)
    ap.add_argument("--root", required=True, help="folder the video paths are relative to")
    ap.add_argument("--out", required=True)
    ap.add_argument("--multi", action="store_true", help="keep MemInStream multi-answer items")
    args = ap.parse_args()
    ann = json.load(open(args.ann))
    items = list(meminstream(ann, args.root, args.multi) if args.dataset == "meminstream" else ovo(ann, args.root))
    missing = sum(not os.path.exists(it["video"]) for it in items)
    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} questions over {len({it['video'] for it in items})} videos to {args.out}")
    if missing:
        print(f"WARNING: {missing} questions point to a video file that does not exist under --root")


if __name__ == "__main__":
    main()
