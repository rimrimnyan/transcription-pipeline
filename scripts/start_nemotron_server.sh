#!/usr/bin/env bash
# Serve the Nemotron transcription model with the NeMo CTC timestamp middleware.
set -euo pipefail
cd "$(dirname "$0")/.."

PATH=/usr/local/cuda-13/bin:$PATH \
LD_LIBRARY_PATH=/usr/local/cuda-13/lib64:$LD_LIBRARY_PATH \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
VLLM_PLUGINS=nemo_speechlm \
VLLM_MAX_AUDIO_DECODE_DURATION_S=3600 \
VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=180 \
VLLM_USE_V2_MODEL_RUNNER=0 \
vllm serve ./models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --served-model-name nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --trust-remote-code --dtype bfloat16 \
  --max-model-len 65536 --max-num-batched-tokens 4096 --max-num-seqs 192 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --use-replayssm --mamba-backend flashinfer --mamba-cache-mode none \
  --mm-processor-cache-gb 0 --no-async-scheduling \
  --limit-mm-per-prompt '{"audio":{"count":6,"length":120000000}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":8}' \
  --reasoning-parser nemotron_v3 \
  --trust-request-mm-kwargs \
  --middleware nemo.collections.speechlm2.vllm.salm.ctc_serving.ctc_timestamp_middleware \
  --gpu-memory-utilization 0.85 \
  --port 16767
