"""SeekBack / GPI (Glance, Point, Inspect) with a frozen VLM behind an
OpenAI-style endpoint (vLLM). Only frames at or before the question time are used.

A strategy says which frames the model gets. Parts are joined with "+":

  recent:N        the last N seconds before the question, one frame each (768 px)
  uniform:N       N frames spread evenly over everything seen so far (448 px)
  coarse:N        N thumbnails over the whole history (252 px): the Glance view
  loc:N           up to N seconds from the ranges the model pointed at (needs --loc)
  win:N           runs of seconds around peaks of the smoothed question-frame
                  similarity, 4 windows (needs --emb, see embed_frames.py)
  retr:N          the N frames most similar to the question (needs --emb)
  oracle:N        up to N frames from the annotated evidence (upper bound only)

GPI is two calls:

  # Glance + Point: the model sees 64 thumbnails and names up to 3 time ranges
  python scripts/vlm_eval.py --items data/meminstream_all.jsonl --dataset mis --emb emb/mis \
      --ask locate --strategy coarse:64 --out runs/mis_locate64.jsonl
  # Inspect: pointed + similarity windows + uniform + recent frames, then answer
  python scripts/vlm_eval.py --items data/meminstream_all.jsonl --dataset mis --emb emb/mis \
      --loc runs/mis_locate64.jsonl --strategy recent:4+loc:24+win:16+uniform:8 \
      --out runs/mis_gpi.jsonl

Each output line stores the generated text, the option probabilities read from
the first answer token (used by answer commitment, see official.py) and the
frame times shown.
"""
from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures as cf
import json
import math
import os
import random
import re
import threading

import cv2
import numpy as np
import requests

cv2.setNumThreads(1)

OVO_PROMPT = ("\nQuestion: {}\nOptions:\n{}\n\n"
              "Respond only with the letter corresponding to your chosen option (e.g., A, B, C). \n"
              "Do not include any additional text or explanation in your response.\n")
MIS_INSTR = ("Select all correct options. Select multiple options only when each is independently "
             "supported by the video and any provided dialogue history. "
             "Do not select additional options merely because you are uncertain. "
             "Your answer is correct only if the selected options exactly match all correct options; "
             "selecting any incorrect option or missing any correct option makes the answer incorrect. "
             "Return only the selected option letter(s), separated by commas, without explanation.")


def strip_letter(o):
    return re.sub(r"^[A-Z][.)]\s*", "", str(o)).strip()


VERIFY = ("Question: {}\n\nDo not answer the question. Decide only whether the frames above actually show "
          "the specific object, person or event the question asks about. "
          "Answer Yes if it is visible in at least one frame, or No if it does not appear in any frame. "
          "Answer with one word.")


LOCATE = ("Question: {}\n\nDo not answer the question. Point to the moments of the video that must be "
          "looked at closely to answer it. Reply only with up to three time ranges, most useful first, "
          "in the form m:ss-m:ss, separated by commas.")


def parse_spans(text, now):
    out = []
    for a, b, c, d in re.findall(r"(\d+):(\d\d)\s*[-–to]+\s*(\d+):(\d\d)", text):
        t0, t1 = int(a) * 60 + int(b), int(c) * 60 + int(d)
        if t1 < t0:
            t0, t1 = t1, t0
        out.append([max(t0 - 2, 0), min(t1 + 2, now)])
    if not out:
        for a, b in re.findall(r"(\d+):(\d\d)", text):
            t = int(a) * 60 + int(b)
            out.append([max(t - 4, 0), min(t + 4, now)])
    return out[:3]


def build_prompt(it, dataset):
    if ARGS.ask == "locate":
        return LOCATE.format(it["question"])
    if ARGS.ask == "verify":
        return VERIFY.format(it["question"])
    opts = [strip_letter(o) for o in it["options"]]
    lines = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(opts))
    if dataset == "ovo" or ARGS.single:
        return OVO_PROMPT.format(it["question"], lines)
    return (f"The question is asked at {it['ask_time']:.0f}s.\n"
            f"Question: {it['question']}\n{lines}\n{MIS_INSTR}")


def grab(path, times, side):
    """Frames at the given times (seconds), longest side resized to `side`."""
    cap = cv2.VideoCapture(path)
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0.0) * 1000.0)
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        s = side / max(h, w)
        if s < 1:
            fr = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        out.append((t, base64.b64encode(buf).decode()))
    cap.release()
    return out


class Retriever:
    """Per-video frame embeddings (one per second) and per-question text embeddings."""

    def __init__(self, folder):
        self.folder = folder
        self.q = np.load(os.path.join(folder, "questions.npz"))
        self.cache = {}
        self.lock = threading.Lock()

    def top(self, it, n, exclude_after):
        key = os.path.basename(it["video"])
        with self.lock:
            if key not in self.cache:
                if len(self.cache) > 64:
                    self.cache.clear()
                self.cache[key] = np.load(os.path.join(self.folder, key + ".npy"))
        emb = self.cache[key]                      # (T, D), frame i is at second i
        last = min(int(exclude_after), emb.shape[0] - 1)
        if last < 0:
            return []
        sim = emb[:last + 1].astype(np.float32) @ self.q[it["id"]].astype(np.float32)
        picked = []
        for i in np.argsort(-sim):
            if all(abs(int(i) - p) >= 2 for p in picked):   # skip near-duplicate neighbours
                picked.append(int(i))
            if len(picked) == n:
                break
        return [float(p) for p in picked]

    def windows(self, it, n, exclude_after, k=4, w=5):
        """k runs of consecutive seconds around the peaks of the smoothed similarity."""
        key = os.path.basename(it["video"])
        self.top(it, 1, exclude_after)             # fills the cache
        emb = self.cache.get(key)
        if emb is None:
            emb = np.load(os.path.join(self.folder, key + ".npy"))
        last = min(int(exclude_after), emb.shape[0] - 1)
        if last < 1:
            return []
        sim = emb[:last + 1].astype(np.float32) @ self.q[it["id"]].astype(np.float32)
        L = max(n // k, 1)
        sm = np.convolve(sim, np.ones(w) / w, mode="same") if len(sim) >= w else sim
        used = np.zeros(len(sim), bool)
        out = []
        for _ in range(k):
            c = int(np.argmax(np.where(used, -9.0, sm)))
            a = max(0, min(c - L // 2, len(sim) - L))
            out += list(range(a, min(a + L, len(sim))))
            used[max(0, a - L // 2):a + L + L // 2] = True
        return [float(x) for x in sorted(set(out))]


def plan(it, strategy, retr):
    """-> sorted list of (time, side)."""
    now = it["ask_time"]
    chosen = {}
    recent_n = 0
    for part in strategy.split("+"):
        name, n = part.split(":")
        n = int(n)
        if name == "recent":
            recent_n = n
            ts, side = [now - i for i in range(n) if now - i >= 0], ARGS.side_recent
        elif name == "uniform":
            ts, side = [now * (i + 0.5) / n for i in range(n)], ARGS.side_mem
        elif name == "oracle":
            secs = sorted({float(s) for a, b in it.get("evidence", [])
                           for s in range(int(a), int(min(b, now)) + 1)})
            if len(secs) > n:
                secs = [secs[int(i * len(secs) / n)] for i in range(n)]
            ts, side = secs, ARGS.side_mem
        elif name == "win":
            ts, side = retr.windows(it, n, now - recent_n), ARGS.side_mem
        elif name == "coarse":                     # thumbnails of the whole history
            ts, side = [now * (i + 0.5) / n for i in range(n)], ARGS.side_coarse
        elif name == "loc":                        # spans the model itself pointed at
            secs = sorted({float(s) for a, b in LOC.get(it["id"], [])
                           for s in range(int(a), int(min(b, now)) + 1)})
            if len(secs) > n:
                secs = [secs[int(i * len(secs) / n)] for i in range(n)]
            ts, side = secs, ARGS.side_mem
        elif name == "retr":
            ts, side = retr.top(it, n, now - recent_n), ARGS.side_mem
        else:
            raise ValueError(part)
        for t in ts:
            k = round(t)
            if k not in chosen or side > chosen[k][1]:
                chosen[k] = (t, side)
    return sorted(chosen.values())


def stamp(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def ask(it):
    frames = []
    for side in sorted({s for _, s in it["_plan"]}):
        frames += grab(it["video"], [t for t, s in it["_plan"] if s == side], side)
    frames.sort()
    content = []
    if ARGS.timestamps:
        content.append({"type": "text", "text": "These are frames from a video stream you have been "
                        "watching, each labelled with its time. The question is asked at "
                        f"{stamp(it['ask_time'])}.\n"})
    for t, b64 in frames:
        if ARGS.timestamps:
            content.append({"type": "text", "text": f"[{stamp(t)}]"})
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
    content.append({"type": "text", "text": build_prompt(it, ARGS.dataset)})
    body = dict(model=ARGS.model, messages=[{"role": "user", "content": content}],
                max_tokens=40 if ARGS.ask == "locate" else 8, temperature=0, logprobs=True, top_logprobs=20)
    for attempt in range(3):
        try:
            r = requests.post(f"http://127.0.0.1:{ARGS.port}/v1/chat/completions", json=body, timeout=600)
            r.raise_for_status()
            ch = r.json()["choices"][0]
            break
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return dict(id=it["id"], error=str(e)[:200])
    text = ch["message"]["content"].strip()
    if ARGS.ask == "locate":
        return dict(id=it["id"], task=it["task"], text=text, spans=parse_spans(text, it["ask_time"]),
                    correct=0, n_frames=len(frames), answer=it["answer"])
    if ARGS.ask == "verify":
        y = n_ = -30.0
        for cand in ch["logprobs"]["content"][0]["top_logprobs"]:
            tok = cand["token"].strip().lower()
            if tok == "yes":
                y = max(y, cand["logprob"])
            if tok == "no":
                n_ = max(n_, cand["logprob"])
        py = math.exp(y) / (math.exp(y) + math.exp(n_))
        return dict(id=it["id"], task=it["task"], text=text, p_yes=py, correct=0,
                    n_frames=len(frames), answer=it["answer"], times=[round(t) for t, _ in frames])
    n = len(it["options"])
    lp = {}
    for cand in ch["logprobs"]["content"][0]["top_logprobs"]:
        tok = cand["token"].strip()
        if len(tok) == 1 and "A" <= tok < chr(65 + n):
            lp[tok] = max(lp.get(tok, -1e9), cand["logprob"])
    probs = [math.exp(lp.get(chr(65 + i), -30.0)) for i in range(n)]
    z = sum(probs) or 1.0
    letters = set(re.findall(r"[A-Z]", re.sub(r"[^A-Z,;/ ]", "", text.upper())))
    ans = it["answer"] if isinstance(it["answer"], list) else [it["answer"]]
    gold = {chr(65 + a) for a in ans}
    return dict(id=it["id"], task=it["task"], text=text, probs=[p / z for p in probs],
                correct=int(letters == gold), n_frames=len(frames), answer=it["answer"],
                times=[round(t) for t, _ in frames])


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--dataset", required=True, choices=["ovo", "mis"])
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--emb", default=None, help="folder from embed_frames.py (for retr:N)")
    ap.add_argument("--model", default="vlm")
    ap.add_argument("--port", type=int, default=8101, help="vLLM server on 127.0.0.1")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="random subset of this many questions")
    ap.add_argument("--side-recent", type=int, default=768)
    ap.add_argument("--side-mem", type=int, default=448)
    ap.add_argument("--timestamps", type=int, default=1)
    ap.add_argument("--ask", default="answer", choices=["answer", "verify", "locate"])
    ap.add_argument("--side-coarse", type=int, default=252)
    ap.add_argument("--loc", default=None, help="output of an --ask locate run (for loc:N)")
    ap.add_argument("--single", type=int, default=0, help="ask for exactly one option letter")
    ap.add_argument("--have-emb", action="store_true", help="only questions whose video is embedded")
    ARGS = ap.parse_args()

    items = [json.loads(l) for l in open(ARGS.items)]
    if ARGS.have_emb:
        items = [it for it in items if os.path.exists(os.path.join(ARGS.emb, os.path.basename(it["video"]) + ".npy"))]
    if ARGS.limit:
        random.Random(0).shuffle(items)
        items = items[:ARGS.limit]
    retr = Retriever(ARGS.emb) if ARGS.emb else None
    global LOC
    LOC = {}
    if ARGS.loc:
        LOC = {x["id"]: x.get("spans", []) for x in map(json.loads, open(ARGS.loc))}
    for it in items:
        it["_plan"] = plan(it, ARGS.strategy, retr)
    os.makedirs(os.path.dirname(ARGS.out) or ".", exist_ok=True)
    res = []
    with cf.ThreadPoolExecutor(ARGS.workers) as ex, open(ARGS.out, "w") as f:
        for i, r in enumerate(ex.map(ask, items)):
            res.append(r)
            f.write(json.dumps(r) + "\n")
            if (i + 1) % 200 == 0:
                ok = [x for x in res if "error" not in x]
                print(f"  {i + 1}/{len(items)}  acc {100 * np.mean([x['correct'] for x in ok]):.1f}", flush=True)
    ok = [x for x in res if "error" not in x]
    by = collections.defaultdict(list)
    for x in ok:
        by[x["task"]].append(x["correct"])
    print(f"\n{ARGS.strategy}   errors {len(res) - len(ok)}   mean frames {np.mean([x['n_frames'] for x in ok]):.1f}")
    for t in sorted(by):
        print(f"  {t:36s}{len(by[t]):6d}{100 * np.mean(by[t]):8.1f}")
    print(f"  {'ALL (per question)':36s}{len(ok):6d}{100 * np.mean([x['correct'] for x in ok]):8.1f}")
    print(f"  {'ALL (mean of tasks)':36s}{'':6s}{100 * np.mean([np.mean(v) for v in by.values()]):8.1f}")
    if ARGS.dataset == "ovo":
        rt = [np.mean(by[t]) for t in ("OCR", "ACR", "ATR", "STU", "FPD", "OJR") if t in by]
        bw = [np.mean(by[t]) for t in ("EPM", "ASI", "HLD") if t in by]
        if rt and bw:
            print(f"  real-time {100 * np.mean(rt):.1f}   backward {100 * np.mean(bw):.1f}   "
                  f"mean {50 * (np.mean(rt) + np.mean(bw)):.1f}")


if __name__ == "__main__":
    main()
