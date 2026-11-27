#!/usr/bin/env bash
# One GPU, official rand_obj closed loop, one fresh results directory per run.
set -eo pipefail
task=${1:?usage: run_episode.sh TASK NEW_OUTPUT_DIRECTORY}
out=${2:?a new output directory is required}
case "$out" in /*) ;; *) out="$PWD/$out";; esac
e=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$e/../.." && pwd)
mkdir "$out"
if [[ -n ${D0_ACTIVATE:-} ]]; then source "$D0_ACTIVATE"; fi
set -u
spy=${D0_POLICY_PYTHON:-/path/to/private-resource}
cpy=${D0_SIM_PYTHON:-/path/to/private-resource}
dex=${DEXJOCO_ROOT:-/path/to/private-resource}
deps=${D0_WS_DEPS:-/path/to/private-resource}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export INTERNVLA_FAST_TOKENIZER_PATH=${INTERNVLA_FAST_TOKENIZER_PATH:-/path/to/private-resource}
export PYTHONPATH="$e/policy:$repo/src:$repo/d0_runtime:$deps"
export TMPDIR=$(mktemp -d "${D0_TMP_ROOT:-/tmp}/d0-dexjoco.XXXXXXXX")
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" CUDA_CACHE_PATH="$TMPDIR/cuda"
ckpt=$("$spy" -B -c 'from release_paths import dexjoco_checkpoint; print(dexjoco_checkpoint(200000))')
qwen=$("$spy" -B -c 'from release_paths import QWEN; print(QWEN)')
wan=$("$spy" -B -c 'from release_paths import WAN; print(WAN)')
prompt=$("$cpy" -B -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["prompt"])' "$e/client/configs/rand_obj/$task.yaml")
port=${D0_PORT:-$("$cpy" -B -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')}
cd "$dex"
"$spy" -B -u -m ego98_joint_cont.serve --seed 0 --posttrain-step 200000 --variant action --checkpoint "$ckpt" --qwen-path "$qwen" --wan-path "$wan" --task "$task" --prompt "$prompt" --port "$port" --ready "$out/READY.json" > "$out/policy.log" 2>&1 &
pid=$!
cleanup() { kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
trap cleanup EXIT
for ((i=0;i<900;i++)); do
    [[ -s "$out/READY.json" ]] && break
    if ! kill -0 "$pid" 2>/dev/null; then cat "$out/policy.log" >&2; exit 1; fi
    sleep 1
done
[[ -s "$out/READY.json" ]]
export PYTHONPATH="$e/client/dexjoco:$repo/d0_runtime:$dex/dexjoco:$dex/openpi/packages/openpi-client/src"
if [[ -n ${D0_EGL_ROOT:-} ]]; then
    export LD_LIBRARY_PATH="$D0_EGL_ROOT/ubuntu/usr/lib/x86_64-linux-gnu:$D0_EGL_ROOT/nvidia/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$D0_EGL_ROOT/10_nvidia.json"
fi
timeout 1800 "$cpy" -B -u "$e/client/scripts/ego98/evaluate.py" --task "$task" --randomization rand_obj --seed 0 --variant action --posttrain-step 200000 --port "$port" --episodes 1 --output "$out/episode" --joint-reference > "$out/sim.log" 2>&1
cat "$out/episode/EVALUATION_CONTRACT.json"
