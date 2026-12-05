"""Evidence localisation on MemInStream (paper, Table "Localisation").

For each question with annotated evidence, compares the seconds chosen by each
selection rule with the evidence seconds before the question time:

  precision  share of selected seconds that fall inside an evidence interval
  coverage   share of evidence seconds that were selected

Rules: uniform (32), SigLIP top-k with non-maximum suppression (32),
similarity windows (4 x 8 seconds), and model pointing (the spans written by
`vlm_eval.py --ask locate`).

  python scripts/localisation.py --items data/mis_dev.jsonl --emb emb/mis \
      --loc runs/mis_dev_locate64.jsonl
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def evidence(it, T):
    s = set()
    for a, b in it["evidence"]:
        s |= set(range(int(a), min(int(b), T - 1) + 1))
    return s


def top_nms(sim, n, gap=2):
    picked = []
    for i in np.argsort(-sim):
        if all(abs(int(i) - j) >= gap for j in picked):
            picked.append(int(i))
        if len(picked) == n:
            break
    return picked


def windows(sim, n=32, w=5, k=4):
    L = n // k
    sm = np.convolve(sim, np.ones(w) / w, mode="same") if len(sim) >= w else sim
    used, out = np.zeros(len(sim), bool), []
    for _ in range(k):
        c = int(np.argmax(np.where(used, -9.0, sm)))
        a = max(0, min(c - L // 2, len(sim) - L))
        out += list(range(a, min(a + L, len(sim))))
        used[max(0, a - L // 2):a + L + L // 2] = True
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--emb", required=True, help="folder from embed_frames.py (frames + questions.npz)")
    ap.add_argument("--loc", required=True, help="output of vlm_eval.py --ask locate")
    args = ap.parse_args()
    items = [json.loads(l) for l in open(args.items)]
    Q = np.load(os.path.join(args.emb, "questions.npz"))
    loc = {x["id"]: x.get("spans", []) for x in map(json.loads, open(args.loc))}
    res, size = {}, {}

    def add(name, picked, ev):
        p = set(picked)
        res.setdefault(name, []).append((len(p & ev) / max(len(p), 1), len(p & ev) / len(ev)))
        size.setdefault(name, []).append(len(p))

    for it in items:
        E = np.load(os.path.join(args.emb, os.path.basename(it["video"]) + ".npy")).astype(np.float32)
        T = min(int(it["ask_time"]) + 1, len(E))
        if T < 8:
            continue
        ev = evidence(it, T)
        if not ev:
            continue
        sim = E[:T] @ Q[it["id"]].astype(np.float32)
        add("Uniform", [int(T * (j + .5) / 32) for j in range(32)], ev)
        add("SigLIP top-k (NMS)", top_nms(sim, 32), ev)
        add("Similarity windows", windows(sim), ev)
        add("Model pointing", {s for a, b in loc.get(it["id"], []) for s in range(int(a), min(int(b), T - 1) + 1)}, ev)

    print(f"{'selection':22s}{'seconds':>9s}{'precision':>11s}{'coverage':>10s}   (n={len(res['Uniform'])})")
    for k, v in res.items():
        v = np.array(v)
        print(f"{k:22s}{np.mean(size[k]):9.1f}{100 * v[:, 0].mean():11.1f}{100 * v[:, 1].mean():10.1f}")


if __name__ == "__main__":
    main()
