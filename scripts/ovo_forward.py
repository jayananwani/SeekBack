"""OVO-Bench forward active-responding tasks (REC, SSR, CRR) with the official prompts.

Every test point of every question is one probe: frames up to `realtime`
(the 4 most recent at 768 px + 32 uniform over the history at 448 px, each with
its timestamp), then the official prompt. Writes the official result structure
({"forward": [...]} with test_info[i]["response"]).

  python scripts/ovo_forward.py --ovo-repo ext/OVO-Bench --ann data/OVO-Bench/ovo_bench_new.json \
      --videos data/OVO-Bench/src_videos --out results/ovo_forward.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlm_eval import grab, stamp  # noqa: E402


def load_prompts(repo):
    """The official REC/SSR/CRR prompt templates (constant.py of the OVO-Bench repo)."""
    global CRR_PROMPT_TEMPLATE, REC_PROMPT_TEMPLATE, SSR_PROMPT_TEMPLATE
    sys.path.insert(0, repo)
    from constant import CRR_PROMPT_TEMPLATE, REC_PROMPT_TEMPLATE, SSR_PROMPT_TEMPLATE  # noqa: F401


def prompt(a, i):
    if a["task"] == "REC":
        return REC_PROMPT_TEMPLATE.format("How many times did they " + a["activity"] + "?")
    if a["task"] == "SSR":
        return SSR_PROMPT_TEMPLATE.format(a["test_info"][i]["step"])
    return CRR_PROMPT_TEMPLATE.format(a["question"])


def probe(args, a, i):
    now = float(a["test_info"][i]["realtime"])
    path = os.path.join(args.videos, a["video"])
    rec = [now - k for k in range(4) if now - k >= 0]
    uni = [now * (k + 0.5) / 32 for k in range(32)]
    uni = [t for t in uni if all(abs(t - r) >= 1 for r in rec)]
    frames = sorted(grab(path, rec, 768) + grab(path, uni, 448))
    content = [{"type": "text", "text": "These are frames from a video stream you have been watching, "
                f"each labelled with its time. The current time is {stamp(now)}.\n"}]
    for t, b64 in frames:
        content.append({"type": "text", "text": f"[{stamp(t)}]"})
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
    content.append({"type": "text", "text": prompt(a, i)})
    body = dict(model="vlm", messages=[{"role": "user", "content": content}], max_tokens=8, temperature=0)
    for attempt in range(3):
        try:
            r = requests.post(f"http://127.0.0.1:{args.port}/v1/chat/completions", json=body, timeout=600)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception:  # noqa: BLE001
            if attempt == 2:
                return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ovo-repo", required=True, help="clone of github.com/JoeLeelyf/OVO-Bench")
    ap.add_argument("--ann", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8101)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    load_prompts(args.ovo_repo)
    ann = [a for a in json.load(open(args.ann)) if a["task"] in ("REC", "SSR", "CRR")]
    jobs = [(a, i) for a in ann for i in range(len(a["test_info"]))]
    print(len(ann), "questions,", len(jobs), "probes", flush=True)
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(probe, args, a, i): (a, i) for a, i in jobs}
        for n, f in enumerate(cf.as_completed(futs), 1):
            a, i = futs[f]
            a["test_info"][i]["response"] = f.result()
            if n % 200 == 0:
                print(f"{n}/{len(jobs)}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"forward": ann}, open(args.out, "w"), indent=1)
    print("failed", sum(t.get("response") is None for a in ann for t in a["test_info"]))


if __name__ == "__main__":
    main()
