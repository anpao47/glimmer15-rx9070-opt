#!/usr/bin/env bash
set -euo pipefail

# Exp 0C (DFlash-2 sweep, longctx + 56K 3-depth needle, dual_16k + ITL freeze)
# and Exp 0D (rocprofv3 HIP trace & GGML_VK_PERF_LOGGER=1 Vulkan trace)
# Usage: run_phase0_cd.sh <primary_backend: hip|vk>

PRIMARY="${1:-hip}"
ROOT="/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt"
ROCM_PATH="/home/<user>/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126"
MODEL="$ROOT/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
DRAFT="$ROOT/models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
OUT="$ROOT/runs/phase0"
SCRIPTS="$ROOT/scripts"

HIP_BIN="$ROOT/build-hip/bin"
HIP_LD="$HIP_BIN:$ROCM_PATH/lib"
VK_BIN="$ROOT/build-vk/bin"
VK_LD="$VK_BIN"

mkdir -p "$OUT"
python3 "$SCRIPTS/baki_guard.py" preflight

run_srv() {
  local backend="$1"; shift
  local mode="$1"; shift
  local nmax="$1"; shift
  local out="$1"; shift
  if [ "$backend" = "hip" ]; then
    python3 "$SCRIPTS/phase0_bench.py" --mode "$mode" --backend hip \
      --binary "$HIP_BIN/llama-server" --ld-library-path "$HIP_LD" --device ROCm0 \
      --model "$MODEL" --draft "$DRAFT" --n-max "$nmax" \
      --ctx 131072 --parallel 2 --ctk q8_0 --ctv q8_0 --ub 512 \
      --out "$out" "$@"
  else
    python3 "$SCRIPTS/phase0_bench.py" --mode "$mode" --backend vk \
      --binary "$VK_BIN/llama-server" --ld-library-path "$VK_LD" --device Vulkan1 \
      --model "$MODEL" --draft "$DRAFT" --n-max "$nmax" \
      --ctx 131072 --parallel 2 --ctk q8_0 --ctv q8_0 --ub 512 \
      --out "$out" "$@"
  fi
}

echo "=========================================="
echo "EXP 0C: DFlash-2 sweep (primary=$PRIMARY)"
echo "=========================================="
for nmax in 0 7 11 15; do
  echo "--- $PRIMARY dflash_sweep n_max=$nmax ---"
  run_srv "$PRIMARY" dflash_sweep "$nmax" "$OUT/exp0c_${PRIMARY}_sweep_n${nmax}.json"
done

# Cross-backend comparison point at n_max=15
OTHER="vk"
[ "$PRIMARY" = "vk" ] && OTHER="hip"
echo "--- $OTHER dflash_sweep n_max=15 (comparison) ---"
run_srv "$OTHER" dflash_sweep 15 "$OUT/exp0c_${OTHER}_sweep_n15.json"

echo "--- $PRIMARY longctx + 56K 3-depth needle (n_max=15) ---"
run_srv "$PRIMARY" longctx 15 "$OUT/exp0c_${PRIMARY}_longctx_n15.json"

echo "--- $PRIMARY dual_16k & ITL freeze (n_max=15, 7, 0) ---"
for nmax in 15 7 0; do
  run_srv "$PRIMARY" dual "$nmax" "$OUT/exp0c_${PRIMARY}_dual_n${nmax}.json"
done
echo "--- $OTHER dual_16k (n_max=15 comparison) ---"
run_srv "$OTHER" dual 15 "$OUT/exp0c_${OTHER}_dual_n15.json"

echo "=========================================="
echo "EXP 0D: Kernel Hotspot Profiling"
echo "=========================================="
mkdir -p "$OUT/prof_hip_tg" "$OUT/prof_hip_pp"
python3 "$SCRIPTS/baki_guard.py" preflight
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$HIP_LD" \
  "$ROCM_PATH/bin/rocprofv3" --kernel-trace --stats -f csv \
  -d "$OUT/prof_hip_tg" -o hip_tg32 \
  -- "$HIP_BIN/llama-bench" -m "$MODEL" -dev ROCm0 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 32 -r 1 \
  > "$OUT/exp0d_hip_tg32.out" 2>&1 || true

python3 "$SCRIPTS/baki_guard.py" preflight
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$HIP_LD" \
  "$ROCM_PATH/bin/rocprofv3" --kernel-trace --stats -f csv \
  -d "$OUT/prof_hip_pp" -o hip_pp512 \
  -- "$HIP_BIN/llama-bench" -m "$MODEL" -dev ROCm0 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 0 -r 1 \
  > "$OUT/exp0d_hip_pp512.out" 2>&1 || true

# Vulkan shader timing log
python3 "$SCRIPTS/baki_guard.py" preflight
GGML_VK_PERF_LOGGER=1 LD_LIBRARY_PATH="$VK_LD" \
  "$VK_BIN/llama-bench" -m "$MODEL" -dev Vulkan1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 32 -r 1 \
  > "$OUT/exp0d_vk_tg32.out" 2>&1 || true

python3 "$SCRIPTS/baki_guard.py" preflight
GGML_VK_PERF_LOGGER=1 LD_LIBRARY_PATH="$VK_LD" \
  "$VK_BIN/llama-bench" -m "$MODEL" -dev Vulkan1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 0 -r 1 \
  > "$OUT/exp0d_vk_pp512.out" 2>&1 || true

echo "PHASE0_CD_DONE"
