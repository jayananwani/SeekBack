"""One image embedding per second of video (frame i is at second i), plus one
text embedding per question (SigLIP 2 so400m). Used by vlm_eval.py for the
similarity windows (win:N) and retrieval (retr:N), and by localisation.py.

  python scripts/embed_frames.py --items data/meminstream_all.jsonl --out emb/mis --shard 0/4
  python scripts/embed_frames.py --items data/meminstream_all.jsonl --out emb/mis --questions
"""
from __future__ import annotations

import argparse
import collections
import json
import os

import cv2
import numpy as np
import torch

MODEL = "google/siglip2-so400m-patch14-384"


def read_frames(path, fps, t_end, max_side):
    """Yield (time_seconds, RGB frame) at the requested rate up to t_end."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step, k, next_t = 1.0 / fps, 0, 0.0
    while True:
        if not cap.grab():
            break
        t = k / native
        k += 1
        if t > t_end:
            break
        if t + 1e-6 < next_t:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        next_t += step
        h, w = frame.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        yield t, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--questions", action="store_true", help="embed the question texts instead")
    ap.add_argument("--bs", type=int, default=128)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from transformers import AutoModel, AutoProcessor
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    items = [json.loads(l) for l in open(args.items)]

    if args.questions:
        out = {}
        for i in range(0, len(items), 256):
            chunk = items[i:i + 256]
            # the question alone: options would pull retrieval toward wrong answers
            tok = proc(text=[it["question"] for it in chunk], padding="max_length", max_length=64,
                       truncation=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                e = model.get_text_features(**tok)
            e = getattr(e, "pooler_output", e)
            e = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16)
            for it, v in zip(chunk, e):
                out[it["id"]] = v
        np.savez(os.path.join(args.out, "questions.npz"), **out)
        print("questions", len(out))
        return

    end = collections.defaultdict(float)
    for it in items:
        end[it["video"]] = max(end[it["video"]], it["ask_time"])
    k, n = map(int, args.shard.split("/"))
    videos = sorted(end)[k::n]
    done = 0
    for v in videos:
        dst = os.path.join(args.out, os.path.basename(v) + ".npy")
        if os.path.exists(dst):
            continue
        try:
            embs, batch = [], []

            def flush():
                px = proc(images=batch, return_tensors="pt")["pixel_values"].to("cuda", torch.bfloat16)
                with torch.no_grad():
                    e = model.get_image_features(pixel_values=px)
                e = getattr(e, "pooler_output", e)
                embs.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16))
                batch.clear()

            for _t, fr in read_frames(v, 1.0, end[v] + 1.0, 384):
                batch.append(fr)
                if len(batch) == args.bs:
                    flush()
            if batch:
                flush()
            np.save(dst + ".tmp.npy", np.concatenate(embs))
            os.replace(dst + ".tmp.npy", dst)
            done += 1
            if done % 20 == 0:
                print(f"{done}/{len(videos)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print("[skip]", v, str(e)[:200], flush=True)
    print(f"finished: {done} new", flush=True)


if __name__ == "__main__":
    main()
