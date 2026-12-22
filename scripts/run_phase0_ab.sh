#!/usr/bin/env bash
set -euo pipefail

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
test -f "$MODEL"
test -f "$DRAFT"

python3 "$SCRIPTS/baki_guard.py" preflight

echo "=========================================="
echo "EXP 0A (cont.): HIP ub/fa + Vulkan1 bench"
echo "=========================================="
# HIP fa=0,1 check requires f16/f16 KV
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$HIP_LD" \
  "$HIP_BIN/llama-bench" -m "$MODEL" -dev ROCm0 -ngl 99 -fa 0,1 -ub 64,512,1024 -ctk f16 -ctv f16 \
  -p 512 -n 64 -d 0,8192 -r 1 -o json \
  > "$OUT/exp0a_hip_ub_fa_check.json" 2> "$OUT/exp0a_hip_ub_fa_check.err"
echo "Done exp0a_hip_ub_fa_check"

# Vulkan1 q8_0/q8_0 across depths 0, 8192, 32768, 49152
LD_LIBRARY_PATH="$VK_LD" \
  "$VK_BIN/llama-bench" -m "$MODEL" -dev Vulkan1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 \
  -p 512,2048 -n 128 -d 0,8192,32768,49152 -r 2 -o json \
  > "$OUT/exp0a_vk_q8_bench.json" 2> "$OUT/exp0a_vk_q8_bench.err"
echo "Done exp0a_vk_q8_bench"

# Vulkan1 f16/f16 spot-check at d=0,8192
LD_LIBRARY_PATH="$VK_LD" \
  "$VK_BIN/llama-bench" -m "$MODEL" -dev Vulkan1 -ngl 99 -fa 1 -ctk f16 -ctv f16 \
  -p 512,2048 -n 128 -d 0,8192 -r 2 -o json \
  > "$OUT/exp0a_vk_f16_bench.json" 2> "$OUT/exp0a_vk_f16_bench.err"
echo "Done exp0a_vk_f16_bench"

echo "=========================================="
echo "EXP 0B: 2x64K Footprint, D3cold & Parity"
echo "=========================================="
python3 "$SCRIPTS/phase0_bench.py" --mode footprint --backend hip \
  --binary "$HIP_BIN/llama-server" --ld-library-path "$HIP_LD" --device ROCm0 \
  --model "$MODEL" --draft "$DRAFT" --n-max 15 --ctx 131072 --parallel 2 \
  --ctk q8_0 --ctv q8_0 --ub 512 --d3cold-wait 25 \
  --out "$OUT/exp0b_hip_q8_footprint.json"

python3 "$SCRIPTS/phase0_bench.py" --mode footprint --backend hip \
  --binary "$HIP_BIN/llama-server" --ld-library-path "$HIP_LD" --device ROCm0 \
  --model "$MODEL" --draft "$DRAFT" --n-max 15 --ctx 131072 --parallel 2 \
  --ctk f16 --ctv f16 --ub 512 --d3cold-wait 5 \
  --out "$OUT/exp0b_hip_f16_footprint.json"

python3 "$SCRIPTS/phase0_bench.py" --mode footprint --backend vk \
  --binary "$VK_BIN/llama-server" --ld-library-path "$VK_LD" --device Vulkan1 \
  --model "$MODEL" --draft "$DRAFT" --n-max 15 --ctx 131072 --parallel 2 \
  --ctk q8_0 --ctv q8_0 --ub 512 --d3cold-wait 25 \
  --out "$OUT/exp0b_vk_q8_footprint.json"

python3 "$SCRIPTS/phase0_bench.py" --mode parity --backend hip \
  --binary "$HIP_BIN/llama-server" --ld-library-path "$HIP_LD" --device ROCm0 \
  --model "$MODEL" --draft "$DRAFT" --n-max 15 --ctx 131072 --parallel 2 \
  --ctk q8_0 --ctv q8_0 --ub 512 \
  --out "$OUT/exp0b_hip_q8_parity.json"

python3 "$SCRIPTS/phase0_bench.py" --mode parity --backend hip \
  --binary "$HIP_BIN/llama-server" --ld-library-path "$HIP_LD" --device ROCm0 \
  --model "$MODEL" --draft "$DRAFT" --n-max 15 --ctx 131072 --parallel 2 \
  --ctk f16 --ctv f16 --ub 512 \
  --out "$OUT/exp0b_hip_f16_parity.json"

python3 "$SCRIPTS/phase0_bench.py" --mode parity --backend vk \
  --binary "$VK_BIN/llama-server" --ld-library-path "$VK_LD" --device Vulkan1 \
  --model "$MODEL" --draft "$DRAFT" --n-max 15 --ctx 131072 --parallel 2 \
  --ctk q8_0 --ctv q8_0 --ub 512 \
  --out "$OUT/exp0b_vk_q8_parity.json"

echo "PHASE0_AB_DONE"
