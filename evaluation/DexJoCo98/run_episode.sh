#!/usr/bin/env bash
# One GPU, official rand_obj closed loop, one fresh results directory per run.
set -eo pipefail
usage() { echo "Usage: run_episode.sh TASK NEW_OUTPUT_DIRECTORY [--checkpoint PATH] [--episodes N]"; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# < 2 )); then usage >&2; exit 2; fi
task=$1
out=$2
shift 2
# Older launch scripts may still pass their checkpoint in the environment.
checkpoint=${D0_DEXJOCO_CHECKPOINT:-}
episodes=1
while (( $# )); do
    if [[ $# -lt 2 || -z $2 ]]; then usage >&2; exit 2; fi
    case "$1" in
        --checkpoint) checkpoint=$2 ;;
        --episodes) episodes=$2 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift 2
done
if [[ ! $episodes =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
case "$out" in /*) ;; *) out="$PWD/$out";; esac
e=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$e/../.." && pwd)
if [[ -n ${D0_ACTIVATE:-} ]]; then source "$D0_ACTIVATE"; fi
set -u
spy=$(command -v "${D0_POLICY_PYTHON:-python}")
cpy=$(command -v "${D0_SIM_PYTHON:-python}")
dex=$(cd "${DEXJOCO_ROOT:?Set DEXJOCO_ROOT to the official simulation checkout}" && pwd)
mkdir "$out"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
previous_path=${PYTHONPATH:-}
export PYTHONPATH="$e/policy:$repo/src:$repo/d0_runtime${D0_WS_DEPS:+:$D0_WS_DEPS}${previous_path:+:$previous_path}"
scratch=$(mktemp -d "${D0_TMP_ROOT:-${TMPDIR:-/tmp}}/d0-dexjoco.XXXXXXXX")
export TMPDIR="$scratch"
pid=
cleanup() {
    if [[ -n $pid ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
    rm -rf -- "$scratch"
}
trap cleanup EXIT
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" CUDA_CACHE_PATH="$TMPDIR/cuda"
ckpt=$checkpoint
if [[ -z $ckpt ]]; then
    ckpt=$("$spy" -B -c 'from release_paths import dexjoco_checkpoint; print(dexjoco_checkpoint())')
fi
qwen=$("$spy" -B -c 'from release_paths import QWEN; print(QWEN)')
wan=$("$spy" -B -c 'from release_paths import WAN; print(WAN)')
prompt=$("$cpy" -B -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["prompt"])' "$e/client/configs/rand_obj/$task.yaml")
port=${D0_PORT:-$("$cpy" -B -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')}
ckpt=$(realpath "$ckpt")
export INTERNVLA_QWEN_PATH="$qwen" D0_WAN_PATH="$wan"
cd "$dex"
"$spy" -B -u -m ego98_joint_cont.serve --checkpoint "$ckpt" --qwen-path "$qwen" --wan-path "$wan" --task "$task" --prompt "$prompt" --port "$port" --ready "$out/READY.json" > "$out/policy.log" 2>&1 &
pid=$!
for ((i=0;i<900;i++)); do
    [[ -s "$out/READY.json" ]] && break
    if ! kill -0 "$pid" 2>/dev/null; then cat "$out/policy.log" >&2; exit 1; fi
    sleep 1
done
[[ -s "$out/READY.json" ]]
export PYTHONPATH="$e/client/dexjoco:$repo/d0_runtime:$dex/dexjoco:$dex/openpi/packages/openpi-client/src${previous_path:+:$previous_path}"
if [[ -n ${D0_EGL_ROOT:-} ]]; then
    export LD_LIBRARY_PATH="$D0_EGL_ROOT/ubuntu/usr/lib/x86_64-linux-gnu:$D0_EGL_ROOT/nvidia/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$D0_EGL_ROOT/10_nvidia.json"
fi
timeout "$((1800 * episodes))" "$cpy" -B -u "$e/client/scripts/ego98/evaluate.py" --task "$task" --port "$port" --episodes "$episodes" --output "$out/episode" > "$out/sim.log" 2>&1
cat "$out/episode/EVALUATION_CONTRACT.json"
