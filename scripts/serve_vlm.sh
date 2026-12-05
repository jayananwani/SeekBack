#!/bin/bash
# Frozen Qwen3-VL-8B-Instruct behind an OpenAI-style endpoint on 127.0.0.1:8101
# (served model name "vlm"). Used with vLLM 0.25.1; needs about 55 GB of GPU memory
# at --gpu-memory-utilization 0.30 on a 180 GB GPU. Adjust for your card.
export VLLM_USE_FLASHINFER_SAMPLER=0
exec vllm serve Qwen/Qwen3-VL-8B-Instruct --served-model-name vlm \
  --port 8101 --max-model-len 32768 --gpu-memory-utilization ${GPU_UTIL:-0.30} \
  --limit-mm-per-prompt '{"image":64}' --dtype bfloat16 --attention-backend FLASH_ATTN
