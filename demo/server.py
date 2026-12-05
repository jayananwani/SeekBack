"""SeekBack live demo: Glance, Point, Inspect over a live camera or a video.

Runs next to the vLLM server (port 8101, model name "vlm"). Binds to
127.0.0.1 only; reach it through a tunnel / port forward. From the repo root:

  bash demo/run_demo.sh            # optional passcode: GPI_KEY in demo/.env

Flow per session:
  write   every second: store the frame (jpeg on disk) + its SigLIP 2 embedding
  ask     baseline  = last 4 frames only
          GPI       = glance (64 thumbnails) -> point (model names time ranges)
                      -> inspect (pointed + similarity windows + uniform + recent)
"""
from __future__ import annotations

import base64
import concurrent.futures as cf
import os
import re
import shutil
import tempfile
import threading
import time
import uuid

import cv2
import numpy as np
import requests
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "sessions")
VLLM = os.environ.get("GPI_VLLM", "http://127.0.0.1:8101/v1/chat/completions")
SIGLIP = "google/siglip2-so400m-patch14-384"
MAX_SECONDS = 3 * 3600          # per session
MAX_SESSIONS = 8                # oldest removed beyond this
os.makedirs(DATA, exist_ok=True)

LOCATE = ("Question: {}\n\nDo not answer the question. Point to the moments of the video that must be "
          "looked at closely to answer it. Reply only with up to three time ranges, most useful first, "
          "in the form m:ss-m:ss, separated by commas.")
ANSWER = ("Question: {}\n\nLook carefully at all the frames, including the earlier ones, and answer in one or "
          "two short sentences. Give your best specific answer from what the frames show, and mention the time "
          "(m:ss) where you saw it. Only if nothing related appears in any frame, say that you did not see it.")

app = FastAPI(title="SeekBack demo")
_lock = threading.Lock()
_pool = cf.ThreadPoolExecutor(8)
_speech_pool = cf.ThreadPoolExecutor(1)   # one warm thread for Whisper + Kokoro


# ---------------------------------------------------------------- embeddings
class Embedder:
    def __init__(self):
        from transformers import AutoModel, AutoProcessor
        self.model = AutoModel.from_pretrained(SIGLIP, torch_dtype=torch.bfloat16).cuda().eval()
        self.proc = AutoProcessor.from_pretrained(SIGLIP)
        self.lock = threading.Lock()

    @torch.no_grad()
    def images(self, rgb_list):
        with self.lock:
            px = self.proc(images=rgb_list, return_tensors="pt")["pixel_values"].to("cuda", torch.bfloat16)
            e = self.model.get_image_features(pixel_values=px)
            e = getattr(e, "pooler_output", e)
            return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()

    @torch.no_grad()
    def text(self, s):
        with self.lock:
            tok = self.proc(text=[s], padding="max_length", max_length=64, truncation=True,
                            return_tensors="pt").to("cuda")
            e = self.model.get_text_features(**tok)
            e = getattr(e, "pooler_output", e)
            return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()[0]


EMB: Embedder | None = None
SPEECH = None


@app.on_event("startup")
def _load():
    global EMB, SPEECH
    EMB = Embedder()
    try:
        from demo.speech import Speech
        SPEECH = _speech_pool.submit(Speech).result()   # built and warmed on its own thread
    except Exception as e:  # noqa: BLE001  (demo still works without voice)
        print("[speech disabled]", e, flush=True)


# ---------------------------------------------------------------- sessions
class Session:
    def __init__(self, sid, mode):
        self.sid, self.mode = sid, mode
        self.dir = os.path.join(DATA, sid)
        os.makedirs(self.dir, exist_ok=True)
        self.emb = {}               # second -> embedding
        self.video = None           # path of uploaded video (video mode)
        self.ready = 0.0            # seconds processed so far (video mode)
        self.duration = 0.0
        self.created = time.time()
        self.lock = threading.Lock()

    def path(self, t):
        return os.path.join(self.dir, f"{int(t):06d}.jpg")

    def add(self, t, bgr):
        t = int(t)
        if t > MAX_SECONDS:
            return
        h, w = bgr.shape[:2]
        s = 768 / max(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(self.path(t), bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        e = EMB.images([cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)])[0]
        with self.lock:
            self.emb[t] = e.astype(np.float16)

    def seconds(self, now):
        with self.lock:
            return sorted(t for t in self.emb if t <= now)


SESS: dict[str, Session] = {}


def _get(sid):
    s = SESS.get(sid)
    if s is None:
        raise HTTPException(404, "unknown session")
    return s


def _gc():
    if len(SESS) <= MAX_SESSIONS:
        return
    for sid in sorted(SESS, key=lambda k: SESS[k].created)[:len(SESS) - MAX_SESSIONS]:
        shutil.rmtree(SESS.pop(sid).dir, ignore_errors=True)


# ---------------------------------------------------------------- model calls
def stamp(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def b64(sess, t, side):
    img = cv2.imread(sess.path(t))
    if img is None:
        return None
    h, w = img.shape[:2]
    s = side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()


def call(sess, plan, now, text, max_tokens):
    """plan: list of (second, side)."""
    content = [{"type": "text", "text": "These are frames from a video stream you have been watching, each "
                f"labelled with its time. The question is asked at {stamp(now)}.\n"}]
    for t, side in sorted(plan):
        b = b64(sess, t, side)
        if b is None:
            continue
        content.append({"type": "text", "text": f"[{stamp(t)}]"})
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}})
    content.append({"type": "text", "text": text})
    body = dict(model="vlm", messages=[{"role": "user", "content": content}],
                max_tokens=max_tokens, temperature=0)
    r = requests.post(VLLM, json=body, timeout=300)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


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


def spread(secs, n):
    if len(secs) <= n:
        return list(secs)
    return [secs[int((i + 0.5) * len(secs) / n)] for i in range(n)]


def windows(sess, secs, question, n=16, k=4, w=5):
    if not secs:
        return []
    E = np.stack([sess.emb[t].astype(np.float32) for t in secs])
    sim = E @ EMB.text(question)
    sm = np.convolve(sim, np.ones(w) / w, mode="same") if len(sim) >= w else sim
    L, used, out = max(n // k, 1), np.zeros(len(sim), bool), []
    for _ in range(k):
        if used.all():
            break
        c = int(np.argmax(np.where(used, -9.0, sm)))
        a = max(0, min(c - L // 2, len(sim) - L))
        out += [secs[i] for i in range(a, min(a + L, len(sim)))]
        used[max(0, a - L // 2):a + L + L // 2] = True
    return sorted(set(out))


def gpi(sess, question, now):
    secs = sess.seconds(now)
    if not secs:
        raise HTTPException(400, "no frames yet")
    now = secs[-1]
    recent = secs[-4:]
    timing, info = {}, {"now": now, "n_seconds": len(secs)}

    def baseline():
        t0 = time.time()
        a = call(sess, [(t, 768) for t in recent], now, ANSWER.format(question), 120)
        timing["baseline"] = round(time.time() - t0, 2)
        return a

    def ours():
        history = [t for t in secs if t < recent[0]]
        if len(history) <= 40:                       # short stream: look at everything
            spans, glance, pointed, win, uni, raw = [], [], [], [], spread(history, 40), ""
        else:
            t0 = time.time()
            glance = spread(history, 64)
            raw = call(sess, [(t, 252) for t in glance], now, LOCATE.format(question), 40)
            spans = parse_spans(raw, recent[0] - 1)
            timing["point"] = round(time.time() - t0, 2)
            inside = [t for t in history if any(a <= t <= b for a, b in spans)]
            pointed = spread(inside, 24)
            win = [t for t in windows(sess, history, question) if t not in pointed]
            uni = [t for t in spread(history, 8) if t not in pointed and t not in win]
        plan = {t: 448 for t in pointed + win + uni}
        plan.update({t: 768 for t in recent})
        t0 = time.time()
        a = call(sess, list(plan.items()), now, ANSWER.format(question), 120)
        timing["inspect"] = round(time.time() - t0, 2)
        info.update(spans=spans, point_raw=raw, glance=glance, pointed=pointed, windows=win,
                    uniform=uni, recent=recent)
        return a

    t_all = time.time()
    fb, fo = _pool.submit(baseline), _pool.submit(ours)
    out = dict(answer=fo.result(), baseline=fb.result(), **info)
    timing["total"] = round(time.time() - t_all, 2)
    out["timing"] = timing
    return out


# ---------------------------------------------------------------- routes
@app.get("/", response_class=HTMLResponse)
def index():
    return open(os.path.join(ROOT, "static", "index.html"), encoding="utf-8").read()


@app.post("/session")
def new_session(mode: str = Form("live")):
    sid = uuid.uuid4().hex[:12]
    with _lock:
        SESS[sid] = Session(sid, mode)
        _gc()
    return {"sid": sid}


@app.post("/frame/{sid}")
async def frame(sid: str, t: float = Form(...), image: UploadFile = File(...)):
    sess = _get(sid)
    buf = np.frombuffer(await image.read(), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "bad image")
    await _run(sess.add, t, bgr)
    return {"ok": True, "n": len(sess.emb)}


async def _speech(fn, *a):
    import asyncio
    return await asyncio.get_running_loop().run_in_executor(_speech_pool, fn, *a)


async def _run(fn, *a):
    import asyncio
    return await asyncio.get_running_loop().run_in_executor(_pool, fn, *a)


def _ingest(sess):
    cap = cv2.VideoCapture(sess.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    sess.duration = n / fps if n else 0.0
    t = 0
    while t <= MAX_SECONDS:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap.read()
        if not ok:
            break
        sess.add(t, fr)
        sess.ready = t
        t += 1
    cap.release()
    sess.ready = float("inf")


@app.post("/upload/{sid}")
async def upload(sid: str, video: UploadFile = File(...)):
    sess = _get(sid)
    fd, path = tempfile.mkstemp(suffix=os.path.splitext(video.filename or "v.mp4")[1], dir=sess.dir)
    with os.fdopen(fd, "wb") as f:
        while chunk := await video.read(1 << 20):
            f.write(chunk)
    sess.video = path
    threading.Thread(target=_ingest, args=(sess,), daemon=True).start()
    return {"ok": True}


@app.get("/status/{sid}")
def status(sid: str):
    s = _get(sid)
    return {"n": len(s.emb), "ready": None if s.ready == float("inf") else s.ready,
            "done": s.ready == float("inf"), "duration": s.duration}


@app.post("/ask/{sid}")
async def ask(sid: str, question: str = Form(...), now: float = Form(1e9)):
    sess = _get(sid)
    try:
        return JSONResponse(await _run(gpi, sess, question.strip(), now))
    except requests.RequestException as e:
        raise HTTPException(502, f"model server error: {e}") from e


@app.get("/img/{sid}/{t}")
def img(sid: str, t: int):
    p = _get(sid).path(t)
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


@app.post("/stt")
async def stt(audio: UploadFile = File(...)):
    if SPEECH is None:
        raise HTTPException(503, "speech not available")
    data = await audio.read()
    if len(data) > 20 << 20:
        raise HTTPException(413, "recording too long")
    t0 = time.time()
    try:
        text = await _speech(SPEECH.transcribe, data)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"could not read audio: {e}") from e
    return {"text": text, "seconds": round(time.time() - t0, 2)}


@app.post("/tts")
async def tts(text: str = Form(...)):
    if SPEECH is None:
        raise HTTPException(503, "speech not available")
    wav = await _speech(SPEECH.speak, text[:600])
    from fastapi.responses import Response
    return Response(wav, media_type="audio/wav")


@app.get("/health")
def health():
    try:
        ok = requests.get(VLLM.replace("/chat/completions", "/models"), timeout=5).ok
    except requests.RequestException:
        ok = False
    return {"embedder": EMB is not None, "speech": SPEECH is not None, "model_server": ok, "sessions": len(SESS)}


# ---------------------------------------------------------------- public wrapper
# Served at /video/ (Cloudflare path route) and at / (local use). If GPI_KEY is set,
# every request needs the passcode (cookie "gpi_key", set once from a small form).
from fastapi import Request  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402

KEY = os.environ.get("GPI_KEY", "")
GATE = """<!DOCTYPE html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SeekBack demo</title><style>body{margin:0;background:#0f1115;color:#e7e9ee;font:16px system-ui;display:grid;
place-items:center;height:100vh}form{display:flex;flex-direction:column;gap:12px;width:min(320px,86vw)}
input,button{font:inherit;padding:13px;border-radius:10px;border:1px solid #262b36;background:#171a21;color:#e7e9ee}
button{background:#6ea8fe;color:#0b1020;font-weight:600;border:0}</style></head><body>
<form onsubmit="document.cookie='gpi_key='+encodeURIComponent(k.value)+';path=/;max-age=2592000;SameSite=Lax;Secure';location.reload();return false">
<b>SeekBack demo</b><input id="k" type="password" placeholder="Passcode" autofocus><button>Enter</button></form></body></html>"""

public = FastAPI(title="SeekBack demo (public)")


@public.middleware("http")
async def gate(request: Request, call_next):
    if KEY and not request.url.path.endswith("/health"):
        from urllib.parse import unquote
        if unquote(request.cookies.get("gpi_key", "")) != KEY:
            if request.method == "GET" and request.url.path in ("/", "/video", "/video/"):
                return HTMLResponse(GATE)
            return JSONResponse({"detail": "passcode required"}, status_code=401)
    return await call_next(request)


@public.get("/video")
def _slash():
    return RedirectResponse("/video/")


public.mount("/video", app)
public.mount("/", app)
public.add_event_handler("startup", _load)   # mounted apps do not run their own startup hooks
