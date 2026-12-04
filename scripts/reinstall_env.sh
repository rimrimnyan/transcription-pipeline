#!/usr/bin/env bash
# Reinstall the environment from the local checkouts pinned as submodules.
set -euo pipefail
cd "$(dirname "$0")/.."

uv pip install "./Speech[core,asr,cu13]"
uv pip install "vllm==0.32.0" --torch-backend=cu130
vllm download-kernels
uv pip install "./transformers[torch]"
