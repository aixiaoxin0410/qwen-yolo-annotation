#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export PATH="$PWD/../.venv/bin:$PATH" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HOME="$PWD/../cache/huggingface" HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 
export XDG_CACHE_HOME="$PWD/../cache" VLLM_CACHE_ROOT="$PWD/../cache/vllm"
export TRITON_CACHE_DIR="$PWD/../cache/triton" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export NO_PROXY=127.0.0.1,localhost
echo $$ > logs/server.pid
exec ../.venv/bin/vllm serve "$(realpath ../models/Qwen2.5-VL-3B-Instruct)" \
 --served-model-name Qwen/Qwen2.5-VL-3B-Instruct \
 --host 127.0.0.1 --port 18041 --dtype bfloat16 --gpu-memory-utilization 0.62 \
 --max-model-len 4096 --max-num-seqs 24 --max-num-batched-tokens 4096 \
 --enforce-eager --limit-mm-per-prompt '{"image":1,"video":0}' \
 --mm-processor-kwargs '{"max_pixels":1003520}'
