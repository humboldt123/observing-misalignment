#!/usr/bin/env bash
# GPU pod setup for the verl GRPO runs (record of what the Stage C pod needed, 2026-12-06).
#
# Target: RunPod Secure H200 (sm_90), image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404,
# repo rsynced to /workspace/pilot, everything else under /workspace so it survives a pod stop.
#
# Resulting versions on that pod: verl 0.10.0, vllm 0.34.0, torch 2.14.0+cu130,
# transformers 5.18.0, ray 2.61.0, transferqueue 0.1.12, fla-core 0.5.2, triton 3.8.0,
# flash-attn 2.8.3.post2 (built here).
#
# Why each non-obvious piece is needed (each one was a hard failure without it):
#   * verl[verl-core]  -> `transfer_queue` (verl.trainer.main_ppo imports it; --validate-verl
#                         does not catch its absence).
#   * verl[fsdp]       -> flash-linear-attention / liger-kernel / trl for the Qwen3.5 patch.
#   * flash-attn       -> verl's FSDP actor loads the model with attn_implementation
#                         "flash_attention_2" and trains on packed (padding-removed) batches
#                         padded to a static length. PyTorch SDPA only works with
#                         use_remove_padding=False, where every micro-batch has a new sequence
#                         length and fla's Triton GatedDeltaNet kernels recompile each time
#                         (measured: 395 s for one 256-rollout step).
#     There is no flash-attn wheel for torch 2.14, so it is built from the sdist with:
#       - C++20 (torch 2.14 headers refuse C++17),
#       - the CUDA 13 toolchain that ships inside the venv (system CUDA is 12.8),
#       - -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK (nvcc 13.5 vs runtime headers 13.0),
#       - FLASH_ATTN_CUDA_ARCHS=90 and NVCC_THREADS=1. The default (4 archs x 4 threads per
#         file) needs ~16 GB per job and thrashed the pod's 175 GB memory cgroup.
set -euo pipefail

WS=${WS:-/workspace}
REPO=${REPO:-$WS/pilot}

cat > "$WS/env.sh" <<EOF
export HF_HOME=$WS/hf
export UV_CACHE_DIR=$WS/.uv-cache
export UV_LINK_MODE=copy
export TMPDIR=$WS/tmp
export HF_HUB_ENABLE_HF_TRANSFER=0
source $WS/venv/bin/activate
cd $REPO
EOF
mkdir -p "$WS/tmp" "$WS/hf"

command -v uv >/dev/null || pip install uv
[ -d "$WS/venv" ] || uv venv "$WS/venv" --python 3.12
# shellcheck disable=SC1091
source "$WS/env.sh"

# Not verl[vllm]: that extra pins deep-ep==1.2.1 (not on PyPI), apex, and transformer-engine,
# so it cannot resolve. vLLM and transformers are pinned here to what the first pod resolved to.
uv pip install -e "$REPO[gpu]" "verl[verl-core,fsdp]==0.10.0" "vllm==0.34.0" "transformers==5.18.0"
uvx --from huggingface_hub hf download Qwen/Qwen3.5-4B

if ! python -c "import flash_attn" 2>/dev/null; then
    uv pip install setuptools wheel packaging psutil ninja
    C=$WS/venv/lib/python3.12/site-packages/nvidia/cu13
    [ -e "$C/lib64" ] || ln -s lib "$C/lib64"
    [ -e "$C/lib/libcudart.so" ] || ln -s libcudart.so.13 "$C/lib/libcudart.so"
    rm -rf "$WS/tmp/fa" && mkdir -p "$WS/tmp/fa"
    # Fetch the sdist by URL: `pip download` runs setup.py for metadata, which imports torch.
    python - "$WS/tmp/fa/flash_attn-2.8.3.post2.tar.gz" <<'PY'
import json, sys, urllib.request
meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/flash-attn/2.8.3.post2/json"))
url = next(f["url"] for f in meta["urls"] if f["packagetype"] == "sdist")
urllib.request.urlretrieve(url, sys.argv[1])
PY
    tar --no-same-owner -xzf "$WS"/tmp/fa/flash_attn-2.8.3.post2.tar.gz -C "$WS/tmp/fa"  # network volumes refuse chown
    mv "$WS"/tmp/fa/flash_attn-2.8.3.post2 "$WS/tmp/fa/src"
    sed -i "s/-std=c++17/-std=c++20/g" "$WS/tmp/fa/src/setup.py"
    (
        export CUDA_HOME=$C CUDA_PATH=$C PATH=$C/bin:$PATH LD_LIBRARY_PATH=$C/lib:${LD_LIBRARY_PATH:-}
        export MAX_JOBS=18 NVCC_THREADS=1 FLASH_ATTN_CUDA_ARCHS=90 FLASH_ATTENTION_FORCE_BUILD=TRUE
        export NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK
        cd "$WS/tmp/fa" && uv pip install --no-build-isolation ./src
    )
fi

python - <<'EOF'
import flash_attn, torch, transformers, verl, vllm, transfer_queue  # noqa: F401
print("flash_attn", flash_attn.__version__, "| torch", torch.__version__,
      "| transformers", transformers.__version__, "| vllm", vllm.__version__)
EOF
