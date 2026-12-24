#!/usr/bin/env bash
# Build the local Cheddar HIP module and run the trained CIFAR-10 example.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cheddar="${CHEDDAR_SOURCE_DIR:-$(cd "$root/../cheddar-k100" && pwd)}"
build="${K100_BUILD:-$cheddar/build/orion-hip}"
python="${K100_PYTHON:-$build/.venv/bin/python}"
mkdir -p "$build"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-1}"
export ORION_CHEDDAR_WORD32=1 ORION_CHEDDAR_SHARED_BS=64
export K100_FAST_BOOT="${K100_FAST_BOOT:-0}"
extra_args=()
if [[ "${1:-run}" == run-27 ]]; then
  export K100_FAST_BOOT=1
  K100_BOOTSTRAP_DIVISOR=8
  extra_args+=(--experimental-27)
fi
case "$K100_FAST_BOOT" in
  0) export ORION_CHEDDAR_BOOT_MIN_KS=1 ;;
  1) export ORION_CHEDDAR_BOOT_MIN_KS=0 ;;
  *) echo "K100_FAST_BOOT must be 0 or 1" >&2; exit 2 ;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
unset ORION_CHEDDAR_PARAMS_JSON ORION_CHEDDAR_BOOT_EVICT ORION_CHEDDAR_DOUBLE_HOIST
checkpoint="${K100_CHECKPOINT:-$cheddar/myresearch/build/resnet-prep/cheddar-ae/resnet20_fused/ckpt.pth}"
batch="${K100_BATCH:-$cheddar/build/resnet-plain-reference/data/cifar-10-batches-bin/test_batch.bin}"
inputs=(--checkpoint "$checkpoint" --batch "$batch" --index "${K100_INDEX:-30}")
case "${1:-run}" in
  build)
    : "${ROCM_PATH:?Load DTK before building}"
    cd "$cheddar"
    cmake --preset k100-release -B "$build/cheddar" -DBUILD_UNITTEST=OFF
    cmake --build "$build/cheddar" --target cheddar -j 12
    cmake -S "$root/orion/backend/cheddar/ext" -B "$build/ext" \
      -DORION_CHEDDAR_HIP=ON -DCMAKE_BUILD_TYPE=Release \
      -DCHEDDAR_SOURCE_DIR="$cheddar" -DCHEDDAR_BUILD_DIR="$build/cheddar" \
      -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_ARCHITECTURES=gfx928 \
      -DCMAKE_PREFIX_PATH="$ROCM_PATH;$HOME/.local/opt/gmp-6.3.0;$("$python" -m pybind11 --cmakedir)" \
      -DPython_EXECUTABLE="$python"
    cmake --build "$build/ext" -j 4
    ;;
  run|run-27)
    log="$build/resnet-$(date +%Y%m%d-%H%M%S)-$$.log"
    echo "Saving $log"
    "$python" -u "$root/examples/run_resnet_k100.py" "${inputs[@]}" "${extra_args[@]}" \
      --repeat "${K100_REPEAT:-2}" --bootstrap-divisor "${K100_BOOTSTRAP_DIVISOR:-1}" |& tee "$log"
    "$python" "$root/examples/check_resnet_k100.py" "${inputs[@]}" --log "$log" | tee -a "$log"
    ;;
  check)
    "$python" "$root/examples/check_resnet_k100.py" "${inputs[@]}" --log "${2:?Specify the run log}"
    ;;
  *) echo "Usage: $0 [build|run|run-27|check LOG]" >&2; exit 2 ;;
esac
