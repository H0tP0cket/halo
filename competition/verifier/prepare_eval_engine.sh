#!/usr/bin/env bash
# Optional image preparation for the verifier. Never run inside the scorer.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
target=${1:?Pass a fresh absolute directory outside the checkout}
if [[ $target != /* || -e $target || -L $target || $(realpath -m "$target")/ == "$root/"* ]]; then
    echo "Expected a new absolute path outside the checkout" >&2
    exit 2
fi
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
uv venv --python 3.12 "$target"
py="$target/bin/python"
# Separate torch ABI from the training interpreter. Mirror Dockerfile.vllm's
# NCCL override and patch only private copies, never files in uv's cache.
uv pip install --python "$py" --only-binary :all: --link-mode copy \
    'vllm==0.32.0' 'transformers==5.19.0' 'torch==2.13.0'
pin=$("$py" "$root/docker/nccl_pin.py" "$root/uv.lock")
uv pip install --python "$py" --no-deps --only-binary :all: --link-mode copy "nvidia-nccl-cu13==$pin"
lib="$target/lib/python3.12/site-packages/nvidia/nccl/lib"
test -f "$lib/libnccl.so.2"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$py" "$root/docker/nccl_pin.py" "$root/uv.lock" --verify
export PYTHONPATH="$root/docker"
patch="$root/docker/vllm/patches/patch_vllm_source.py"
"$py" "$patch"
"$py" "$patch" --verify
