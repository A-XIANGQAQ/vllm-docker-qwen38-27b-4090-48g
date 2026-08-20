#!/bin/bash

SPEC_MTP='{"method": "mtp", "num_speculative_tokens": 3}' 
SPEC_CONFIG=(-sc "$SPEC_MTP") 
ASYNC_SCHED=(--async-scheduling --enable-prefix-caching --mamba-cache-mode align)

QUANT="fp8"
QUANT_CONFIG=(--kv-cache-dtype "$QUANT" --kv-cache-dtype-skip-layers sliding_window)

PERF_MODE="interactivity"
BATCH_SIZE=8192
CTX_SIZE=262144
MEM=0.90
NUM_SEQS=2

docker run -itd --name vllm --restart=always --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v ~/.cache/vllm:/root/.cache/vllm \
  -v /root/.triton:/root/.triton \
  --ipc=host \
  -p 8001:8000  \
  -e OMP_NUM_THREADS=1 \
  -e VLLM_USE_FASTOKENS=1 \
  -e SAFETENSORS_FAST_GPU=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e TRANSFORMERS_OFFLINE=1 \
  vllm/vllm-openai-tuned:latest \
  --model unsloth/Qwen3.8-27B-FP8 \
  --served-model-name qwen \
  --api-key "HERO-123" \
  --gpu-memory-utilization $MEM \
  --max_num_seqs $NUM_SEQS \
  --api-server-count 1 \
  "${QUANT_CONFIG[@]}" \
  --reasoning-parser qwen3 --enable-auto-tool-choice  --enable-chunked-prefill --enable-prompt-tokens-details \
  --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0}' \
  --default-chat-template-kwargs '{"preserve_thinking": true,"reasoning_effort": "xhigh"}' \
  --trust-remote-code \
  --tool-call-parser qwen3_coder \
  --attention-backend flashinfer \
  --performance-mode $PERF_MODE \
  --max-num-batched-tokens $BATCH_SIZE \
  --max-model-len $CTX_SIZE \
  "${ASYNC_SCHED[@]}" \
  "${SPEC_CONFIG[@]}"
