"""Turn vlm_eval.py outputs into the benchmarks' official result formats.

MemInStream (scored by qwen-eval/score_predictions.py from the official repo):

  python scripts/official.py mis --ann data/MemInStream/annotations.json \
      --pred runs/mis_gpi.jsonl --mode commit --out results/mis_commit.jsonl

  --mode freetext  the model's generated letters, as written
  --mode commit    answer commitment: the single option with the highest
                   first-token probability (the same rule is applied to every
                   baseline reported in the paper)

MemInStream leaderboard categories, from the official scorer's --details file
(category score = mean over its tasks, as on the leaderboard):

  python scripts/official.py mis-categories --ann data/MemInStream/annotations.json \
      --details results/mis_commit_details.jsonl

OVO-Bench real-time + backward: present-history fusion, the option
probabilities of two runs averaged (recent:4 and recent:4+uniform:32):

  python scripts/official.py ovo-fuse --ann data/OVO-Bench/ovo_bench_new.json \
      --a runs/ovo_recent_4.jsonl --b runs/ovo_recent_4_uniform_32.jsonl \
      --out results/ovo_br_fusion.json

OVO-Bench, all three groups, scored with OVOBenchOfflineScore from the
official repo:

  python scripts/official.py ovo-score --ovo-repo ext/OVO-Bench \
      --br results/ovo_br_fusion.json --fw results/ovo_forward.json \
      --out results/ovo_all_official.json
"""
from __future__ import annotations

import argparse
import json
import sys
import types


def load(path):
    return {x["id"]: x for x in map(json.loads, open(path))}


def argmax(p):
    return max(range(len(p)), key=lambda k: p[k])


def mis(args):
    ann = json.load(open(args.ann))
    pred = load(args.pred)
    with open(args.out, "w") as f:
        for i, a in enumerate(ann):
            x = pred[f"mis-{i}"]
            if args.mode == "freetext" or not x.get("probs"):
                ans = x["text"].strip()
            else:
                ans = chr(65 + argmax(x["probs"]))
            f.write(json.dumps({**a, "prediction": {"status": "completed", "answer": ans}},
                               ensure_ascii=False) + "\n")
    print("wrote", len(ann), "predictions to", args.out)


CATEGORIES = ["Episodic Retrieval", "State Tracking & Updating", "Multi-Evidence Integration", "Contextual Memory"]


def mis_categories(args):
    ann = json.load(open(args.ann))
    by_task = {}
    for d in map(json.loads, open(args.details)):
        a = ann[d["input_index"]]
        by_task.setdefault((a["level1"], a["level2"]), []).append(d["result"] == "correct")
    cats = {}
    for (c, _t), v in by_task.items():
        cats.setdefault(c, []).append(100 * sum(v) / len(v))
    scores = [sum(cats[c]) / len(cats[c]) for c in CATEGORIES]
    for c, x in zip(CATEGORIES, scores):
        print(f"{c:30s}{x:6.1f}   ({len(cats[c])} tasks)")
    print(f"{'Mean of the 4 categories':30s}{sum(scores) / 4:6.1f}")
    n = sum(len(v) for v in by_task.values())
    print(f"{'Per question':30s}{100 * sum(sum(v) for v in by_task.values()) / n:6.1f}   ({n} questions)")


def ovo_fuse(args):
    ann = {x["id"]: x for x in json.load(open(args.ann))}
    a, b = load(args.a), load(args.b)
    out = {"backward": [], "realtime": []}
    for k in a:
        x = ann[int(k.split("-")[1])]
        p = [(u + v) / 2 for u, v in zip(a[k]["probs"], b[k]["probs"])]
        r = dict(x)
        r["response"] = chr(65 + argmax(p))
        r["ground_truth"] = chr(65 + int(x["gt"]))
        out["backward" if x["task"] in ("EPM", "ASI", "HLD") else "realtime"].append(r)
    json.dump(out, open(args.out, "w"))
    print(len(out["backward"]), "backward,", len(out["realtime"]), "real-time")


def ovo_score(args):
    sys.path.insert(0, args.ovo_repo)
    from utils.OVOBenchScore import OVOBenchOfflineScore
    br, fw = json.load(open(args.br)), json.load(open(args.fw))
    res = {"backward": br["backward"], "realtime": br["realtime"], "forward": fw["forward"]}
    OVOBenchOfflineScore(types.SimpleNamespace(model=args.name), res).score()
    json.dump(res, open(args.out, "w"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("mis")
    p.add_argument("--ann", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--mode", choices=["commit", "freetext"], default="commit")
    p.add_argument("--out", required=True)
    p = sub.add_parser("mis-categories")
    p.add_argument("--ann", required=True)
    p.add_argument("--details", required=True, help="--details output of score_predictions.py")
    p = sub.add_parser("ovo-fuse")
    p.add_argument("--ann", required=True)
    p.add_argument("--a", required=True, help="present view: recent:4")
    p.add_argument("--b", required=True, help="history view: recent:4+uniform:32")
    p.add_argument("--out", required=True)
    p = sub.add_parser("ovo-score")
    p.add_argument("--ovo-repo", required=True, help="clone of github.com/JoeLeelyf/OVO-Bench")
    p.add_argument("--br", required=True)
    p.add_argument("--fw", required=True)
    p.add_argument("--name", default="Qwen3-VL-8B + SeekBack fusion")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"mis": mis, "mis-categories": mis_categories, "ovo-fuse": ovo_fuse, "ovo-score": ovo_score}[args.cmd](args)


if __name__ == "__main__":
    main()
