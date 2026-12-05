# SeekBack

**Glance, Point, Inspect: training-free, model-directed memory access for streaming video question answering.**

A streaming video assistant has to answer questions about things it saw minutes ago, from a stream it cannot keep in full. Most memory methods decide what to keep before the question is known, or retrieve past frames by embedding similarity. SeekBack lets the frozen video-language model decide where to look:

1. **Store.** While the stream plays, keep one frame per second and its SigLIP 2 image embedding.
2. **Glance.** When a question arrives, show the model 64 low-resolution thumbnails covering the whole history.
3. **Point.** In one generation step, the model names up to three time ranges (`m:ss-m:ss`) it needs to see.
4. **Inspect.** Answer from the pointed ranges at full resolution (24 frames), plus similarity windows (16), uniform frames (8) and the 4 most recent frames.
5. **Commit.** For multiple-choice benchmarks, read the option probabilities from the first answer token and pick the most likely option.

Nothing is trained. The backbone is a frozen [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) served by vLLM, and the retriever is a frozen [SigLIP 2 so400m](https://huggingface.co/google/siglip2-so400m-patch14-384).

## Results

### MemInStream (official prompt and scorer, all 3,799 questions)

| Method (frozen Qwen3-VL-8B) | Episodic | State | Multi-evidence | Context | **Mean** | Per question |
|---|---|---|---|---|---|---|
| **SeekBack + answer commitment** | 46.2 | 51.9 | 40.9 | 26.8 | **41.5** | 45.0 |
| SeekBack, free-text answer | 32.6 | 34.4 | 19.6 | 12.2 | 24.7 | 26.6 |
| Last 30 s, answer commitment | | | | | 23.4 | 26.0 |
| Last 4 s, answer commitment | | | | | 17.8 | 15.7 |

- **Mean** is the leaderboard metric: the average of the four category scores, each a mean over its tasks.
- The best published configuration reports a mean of 38.0 (StreamForest, trained).
- Answer commitment is applied identically to every row. Under it, SeekBack adds 18.1 points over the same frozen model with the last 30 seconds.

### Evidence localisation (MemInStream development split, 719 questions)

| Selection | Seconds | Precision | Coverage |
|---|---|---|---|
| Uniform | 32 | 12.1 | 22.0 |
| SigLIP top-k (NMS) | 32 | 18.2 | 30.2 |
| Similarity windows | 32 | 24.0 | 48.8 |
| **Model pointing (SeekBack)** | 25.3 | **39.0** | **52.2** |

- **Precision:** the share of selected seconds that fall inside an annotated evidence interval.
- **Coverage:** the share of evidence seconds that were selected.

### OVO-Bench (official prompts and scorer, all 12 tasks)

| Real-time | OCR | ACR | ATR | STU | FPD | OJR | **Avg** |
|---|---|---|---|---|---|---|---|
| | 96.6 | 84.4 | 84.5 | 74.2 | 73.3 | 82.1 | **82.5** |

| Backward | EPM | ASI | HLD | **Avg** | Forward | REC | SSR | CRR | **Avg** |
|---|---|---|---|---|---|---|---|---|---|
| | 62.3 | 70.3 | 35.0 | **55.8** | | 40.1 | 71.9 | 57.5 | **56.5** |

**Overall: 64.9.**

- On OVO-Bench, real-time and backward use present–history fusion: the option probabilities of a recent-frames view and a recent + 32 uniform-frames view, averaged.
- Most OVO-Bench questions concern the present, so pointing alone does not help there.
- Deviation from the official prompt: options are listed one per line.

## Repository

```
scripts/
  serve_vlm.sh          vLLM server for the frozen backbone (port 8101, model name "vlm")
  prepare_data.py       benchmark annotations -> one JSONL format
  embed_frames.py       SigLIP 2 embedding per second of video, and per question
  vlm_eval.py           SeekBack / GPI: glance + point (--ask locate), then inspect and answer
  ovo_forward.py        OVO-Bench forward tasks (REC, SSR, CRR) with the official prompts
  official.py           official result formats, answer commitment, MemInStream categories,
                        OVO-Bench fusion and scoring
  localisation.py       evidence precision / coverage of each frame-selection rule
  run_meminstream.sh    full MemInStream pipeline
  run_ovobench.sh       full OVO-Bench pipeline
splits/mis_dev_ids.txt  MemInStream development split used for all design choices
results/                official scorer reports of the submitted MemInStream predictions
demo/                   live demo: phone camera or uploaded video, voice in and out
```

## Setup

```bash
git clone https://github.com/jayananwani/SeekBack.git && cd SeekBack
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# model server, in its own environment
python -m venv .venv-vllm && .venv-vllm/bin/pip install vllm
PATH=.venv-vllm/bin:$PATH bash scripts/serve_vlm.sh

# official benchmark code (prompts and scorers)
git clone https://github.com/HKUST-LongGroup/MemInStream ext/MemInStream
git clone https://github.com/JoeLeelyf/OVO-Bench ext/OVO-Bench
```

Data:

| Benchmark | Videos | Annotations |
|---|---|---|
| MemInStream | [zizi32/MemInStream](https://huggingface.co/datasets/zizi32/MemInStream) (~310 GB) into `data/MemInStream/` | `MemInStream/annotations.json` from the official repo, into `data/MemInStream/` |
| OVO-Bench | [JoeLeelyf/OVO-Bench](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench) `src_videos` (~44 GB) into `data/OVO-Bench/src_videos/` | `data/ovo_bench_new.json` from the official repo, into `data/OVO-Bench/` |

## Precomputed embeddings and predictions

[huggingface.co/datasets/jayananwani/SeekBack](https://huggingface.co/datasets/jayananwani/SeekBack) holds:
- the SigLIP 2 frame and question embeddings for both benchmarks (2.5 GB);
- every prediction file behind the tables above, including the MemInStream submission and the official OVO-Bench result files.

```bash
hf download jayananwani/SeekBack --repo-type dataset --local-dir artifacts
mv artifacts/embeddings emb      # skip the embedding step of the run scripts
```

## Reproduce

```bash
bash scripts/run_meminstream.sh   # Glance/Point, Inspect, baselines, official scorer, categories, localisation
bash scripts/run_ovobench.sh      # real-time + backward fusion, forward tasks, official scorer
```

The scripts list each step and can be run one line at a time. Decoding is greedy (temperature 0), so reruns on the same software versions should match the reported numbers.

## Live demo

The demo runs SeekBack on a phone's back camera or an uploaded video. For each question it shows the answer from the last 4 frames next to the answer with memory, and the frames the model pointed to. Speech input uses Whisper large-v3-turbo and speech output uses Kokoro-82M.

```bash
pip install -r demo/requirements.txt
bash scripts/serve_vlm.sh &       # model server
bash demo/run_demo.sh             # http://127.0.0.1:8200  (optional passcode: GPI_KEY in demo/.env)
bash demo/run_tunnel.sh           # temporary public HTTPS URL, needed for the phone camera
```

On one B200 GPU a question takes about 1.1–1.4 s, and an 8-minute video is indexed in about 36 s.

## Citation

```bibtex
@misc{nanwani2026seekback,
  title  = {Glance, Point, Inspect: Training-Free Model-Directed Memory Access for Streaming Video Question Answering},
  author = {Nanwani, Jaya G},
  year   = {2026},
  note   = {Code: https://github.com/jayananwani/SeekBack}
}
```

## Acknowledgements

This work uses [MemInStream](https://github.com/HKUST-LongGroup/MemInStream) and [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench) (benchmarks, prompts and scorers), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch14-384), [vLLM](https://github.com/vllm-project/vllm), [Whisper](https://huggingface.co/openai/whisper-large-v3-turbo) and [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M). Each keeps its own license.

## License

MIT (code in this repository).
