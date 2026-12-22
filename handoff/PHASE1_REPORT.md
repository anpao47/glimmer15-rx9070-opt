# Phase 1 Report — `glimmer15-opt1-rc1` (`Muse-Glimmer-1.5-30B-GSQ-RCO` on BAKI RX 9070)

- **Release Candidate:** `glimmer15-opt1-rc1` (upstream `llama.cpp` `471dec17aa` + 13 clean patches `0001..0013`, HEAD `f7e8563`)
- **Target Host:** `BAKI` (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB`, Ryzen 7 7800X3D, `30 GiB` DDR5)
- **Backbone:** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`744d7b43...`)
- **Promoted Drafter:** Unsloth INT4-QAT `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`06617fd2...`, `+5.62%` net tok/s over ISTA `Q4_K` with `5/5` bit-exact greedy parity)
- **Manifest:** [`runs/phase1/MANIFEST.json`](../runs/phase1/MANIFEST.json)
- **Live Cutover Status:** **NOT APPLIED** — all live `inkling-2-mini` assets (`config.yaml`, `run-fleet-inkling`, `inkling2-baki-starter-kit`, `~/.local/share/baki-inkling2`) and immutable `build-hip/` / `build-vk/` references remain untouched.

---

## Executive Summary (vs Phase 0 Stock HIP `build-hip/`)

| Metric | Stock Phase 0 HIP | Phase 1 `glimmer15-opt1-rc1` | Delta |
|---|---:|---:|---:|
| Raw `llama-bench` `d=0` `tg128` | `35.41 tok/s` | **`40.34 tok/s`** | **`+13.93%`** |
| Raw `llama-bench` `d=8K` `tg128` | `34.59 tok/s` | **`39.32 tok/s`** | **`+13.67%`** |
| Raw `llama-bench` `d=49K` `tg128` | `33.16 tok/s` | **`37.50 tok/s`** | **`+13.10%`** |
| Raw `llama-bench` `d=0` `p16` (DFlash verify) | `296.67 tok/s` | **`336.09 tok/s`** | **`+13.29%`** |
| Raw `llama-bench` `d=0` `p512` / `p2048` | `1,194.94` / `1,179.12` | **`1,218.03` / `1,206.39`** | **`+1.93%` / `+2.31%`** |
| `DFlash-2` 5-Workload Mean (`n_max=15`) | `92.98 tok/s` | **`111.91 tok/s`** *(1C ABBA: `112.57`)* | **`+20.36%`** |
| `DFlash-2` `rocprofv3` GPU Time (`n=96`) | `1,464.05 ms` (`50,547` calls) | **`1,051.35 ms`** (`34,440` calls) | **`-28.19%` (`-412.7 ms`)** |
| `2×64K` `q8_0/q8_0` Peak / Free VRAM | `13,762.8` / `2,541.2 MiB` | **`13,592.4` / `2,711.6 MiB`** | **`+170.4 MiB` free** |
| `16K` / `48K` / `56K 3-depth` Needle | `1,057.5/75.2` · `1,015.1/61.5` · `3/3 (103.95)` | **`1,100.0/80.9` · `1,038.4/85.2` · `3/3 (120.55)`** | **`+16..+38%` tg, `100%` hit** |
| `dual_16k` Concurrent `sum_tg` | `61.48 tok/s` | **`93.88 tok/s`** | **`+52.7%`** |
| Slot-1 ITL Freeze (16K prefill stall) | `1,919.71 ms` *(Phase 0: `1,970.9 ms`)* | **`304.37 ms` max / `151.38 ms` p95** | **`-84.1%` (`6.3×` lower)** |
| 30-min Guarded Soak (72 cycles) | — | **`0` errors, `168/168` passkeys, `-2.19 MiB` VRAM drift, `85°C` max** | **PASS** |

---

## 5-Gate Certification Matrix

| Gate | Requirement | Measured Result | Status |
|---|---|---|---|
| **Gate 1 — ELF Spill Audit** | `0 B` private / `0` VGPR/SGPR spills on new/modified `gfx1201` kernels | `164` embedded AMDGPU ELFs, `10,781` total kernels, `476` audited kernels, `max_vgpr=219`, **`real_spills=0`** ([`gate1_elf_audit.json`](../runs/phase1/cert/gate1_elf_audit.json)) | **PASS** |
| **Gate 2 — Op & Chat Parity** | `100%` `test-backend-ops -b ROCm0` + `test-chat` | `MUL_MAT 3,174/3,174`, `MUL_MAT_ID 1,761/1,761`, `TOP_K 534/534`, `SET_ROWS 212/212`, `RMS_NORM 121/121`, `test-chat PASS` ([`gate2_correctness.json`](../runs/phase1/cert/gate2_correctness.json)) | **PASS** |
| **Gate 3 — ABBA, Memory & Quality** | Beat stock `build-hip/`, `>= 2,000 MiB` free at `2×64K`, `0.0 MiB` swap delta | `llama-bench` 12/12 improved (`+13.93%` `tg128`), `DFlash-2` `+20.36%` mean, `5/5` self-parity, **`2,711.6 MiB` free**, `37.1 MiB` GTT, **`0.0 MiB` swap delta** on `footprint_opt1` & `b1/b2` | **PASS** |
| **Gate 4 — 30-min Guarded Soak** | `0` errors, flat drift, no VRAM leak, clean idle return | `1,824.2 s` (`72` cycles), `0` errors, `168/168` passkeys (`24/24` `24K` needles), `72/72` exact `json_structured`, drift `-0.51%..-0.48%` / `+0.29%` dual, VRAM `-2.19 MiB`, `85°C` max, idle `57.14 MiB / suspended` ([`gate4_soak_30m.json`](../runs/phase1/cert/gate4_soak_30m.json)) | **PASS** |
| **Gate 5 — Patch Export & Release** | Clean `git am` on `471dec17aa`, manifest, report, push & tag | `13` patches (`0001..0013`) verified **`GIT_AM_VERIFY=BYTE_IDENTICAL_PASS`**, `MANIFEST.json`, `PHASE1_REPORT.md`, `baki-glimmer-budget` (`7/7` tests PASS) | **PASS** |

---

## Detailed Benchmark Results

### 1. Final `llama-bench` Raw ABBA (`q8_0/q8_0`, `-fa 1`, `r=3`)

| Test | Stock `build-hip/` | `build-hip-opt1/` | Delta |
|---|---:|---:|---:|
| `d0 tg128` | `35.41` | **`40.34`** | **`+13.93%`** |
| `d0 p16` | `296.67` | **`336.09`** | **`+13.29%`** |
| `d0 p512` | `1,194.94` | **`1,218.03`** | **`+1.93%`** |
| `d0 p2048` | `1,179.12` | **`1,206.39`** | **`+2.31%`** |
| `d8192 tg128` | `34.59` | **`39.32`** | **`+13.67%`** |
| `d8192 p16` | `284.69` | **`319.72`** | **`+12.30%`** |
| `d8192 p512` | `1,104.22` | **`1,128.30`** | **`+2.18%`** |
| `d8192 p2048` | `1,104.63` | **`1,128.77`** | **`+2.19%`** |
| `d49152 tg128` | `33.16` | **`37.50`** | **`+13.10%`** |
| `d49152 p16` | `267.63` | **`299.67`** | **`+11.97%`** |
| `d49152 p512` | `905.60` | **`922.15`** | **`+1.83%`** |
| `d49152 p2048` | `905.71` | **`922.84`** | **`+1.89%`** |

### 2. Final `DFlash-2` 5-Workload ABBA (`2×64K`, `q8_0/q8_0`, `n_max=15`)

| Workload | Stock (`build-hip/` + ISTA `Q4_K`) | Promoted (`build-hip-opt1/` + Unsloth `Q4_K_M`) | Delta |
|---|---:|---:|---:|
| `code_gen` | `48.33` | **`64.47`** | **`+33.40%`** |
| `code_edit` | `98.72` | `95.34` | `-3.42%`* |
| `reason_low` | `73.73` | **`105.73`** | **`+43.40%`** |
| `reason_med` | `70.16` | **`82.24`** | **`+17.21%`** |
| `json_structured` | `173.95` | **`211.77`** | **`+21.74%`** |
| **Mean** | **`92.98`** | **`111.91`** | **`+20.36%`** |

*\*Note on greedy trajectory parity:* Direct exact `IQ1_M` `int8` MMQ (`0002`) shifts rounding slightly vs stock FP16 dequant + hipBLAS (`Cijk`), causing greedy trajectories to diverge relative to `build-hip/` while remaining **5/5 bit-exact self-deterministic** (`b1_opt1 == b2_opt1 == Track 1C` on every workload). On identical trajectories, Track 1C `OFF → ON` measured **`+0.54%`** on `code_edit` (`95.47 → 95.99`), **`+0.60%`** overall mean (`111.90 → 112.57`).

### 3. `dual_16k` & Busy-Aware ITL Cap Pareto Curve (`batch-slots=1, batch-n=7`)

| Preset (`target_ms / min_chunk`) | `wall_s` | `sum_tg` | Passkeys (`A, B, stall`) | Slot-1 `itl_max` | Slot-1 `itl_p95` | `swap_d` |
|---|---:|---:|---|---:|---:|---:|
| OFF | `40.00 s` | `92.27` | `True, True, True` | `1,919.71 ms` | `57.73 ms` | `0.0 MiB` |
| `140 / 128` | `47.13 s` | `88.40` | `True, True, True` | `438.91 ms` | `195.14 ms` | `0.0 MiB` |
| **`110 / 64` (Certified Default)** | **`52.68 s`** | **`93.88`** | **`True, True, True`** | **`304.37 ms`** | **`151.38 ms`** | **`0.0 MiB`** |
| `65 / 64` | `52.61 s` | `93.94` | `True, True, True` | `304.62 ms` | `151.30 ms` | `0.0 MiB` |
| `80 / 32` | `59.03 s` | `93.23` | `True, True, True` | `301.34 ms` | `149.42 ms` | `+21.2 MiB` |

`110/64` is selected as the certified Pareto optimum: **`-84.1%` worst-case ITL stall** (`1,919.7 → 304.4 ms`, `p95 = 151.4 ms`), **`+52.7%` `sum_tg` vs Phase 0 stock (`61.48 → 93.88`)**, and **`<= 0.17%` idle long-context prefill overhead** (`16K: 1,101.9 → 1,100.0`, `48K: 1,039.3 → 1,038.4`, `56K 3/3 PASS: 120.55 tok/s`).

### 4. Paired 18-Item Quality Screen (`glimmer15-opt1` vs Read-Only `inkling-2-mini V21`)

| Model | Config | Coding (`6`) | Reasoning (`6`*) | Tool Call (`6`) | Total (`18`*) | Free VRAM | Swap Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`glimmer15-opt1`** | `2×64K`, `q8_0/q8_0` | `5/6` (**`143.9 tok/s`**) | `5/6` (`83.9 tok/s`) | **`6/6` (`178.5 tok/s`)** | `16/18` (`88.9%`) | **`2,702.9 MiB`** | **`+0.0 MiB`** |
| `inkling-2-mini V21` | `1×64K`, `f16/f16` | `6/6` (`141.9 tok/s`) | `6/6` (`141.1 tok/s`) | `6/6` (`165.0 tok/s`) | `18/18` (`100%`) | `1,579.5 MiB` | `+138.7 MiB` |

*\*Corrected algebra for `math_divisibility` (`n^2+12n+35 = (n+4)(n+8)+3`; for positive integers `n+4 >= 5` cannot divide `3`, so expected answer is `0`, fixed in `harness/quality_screen.py`). Both models answered `0`! Glimmer's two misses: `math_tiling_2x8` clipped at `max_tokens == budget == 2048` (zero answer reserve — prevented by [`plugins/baki-glimmer-budget/`](../plugins/baki-glimmer-budget/)) and `code_rpn_eval` (stack-pop ordering bug).*

### 5. `rocprofv3` Progression (`DFlash-2`, `n=96`)

| Stage | Total GPU Time | Total Calls | `quantize_mmq_q8_1` | `fwht_set_rows_f32` | `k_set_rows_quant` | `fwht_cuda` | `llama-cli` tg |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 0 Stock | `1,464.05 ms` | `50,547` | — | — | — | — | — |
| Track 1B (1A + Unsloth + `top_k`) | `1,120.83 ms` | `41,257` | `6,640` (`13.60 ms`) | `0` | `2,184` (`3.98 ms`) | `4,368` (`5.61 ms`) | `84.4 tok/s` |
| Track 1C.1 (`MMQ q8_1` cache) | `1,056.86 ms` | `36,600` | **`3,504` (`7.83 ms`)** | `0` | `2,080` (`3.74 ms`) | `4,160` (`5.34 ms`) | `90.4 tok/s` |
| **Track 1C.2 (`fwht_set_rows`)** | **`1,051.35 ms`** | **`34,440`** | **`3,504` (`7.81 ms`)** | **`2,080` (`3.65 ms`)** | **`0` (`0.00 ms`)** | **`2,080` (`3.15 ms`)** | **`92.9 tok/s`** |

---

## Engineering Log & Ablation Decisions (`patches/0001..0013`)

- **`0001` (`eb36fcd`)** — `ggml_hip_neg4_pos`, `ggml_hip_sign4_bit2`, and 1-op `Q3_K` perm across `IQ2/IQ3/Q3_K` `MMQ`/`MMVQ`.
- **`0002` (`2b7b125`)** — Direct exact `IQ1_M` `MMQ` kernel mapping `8*((g-1)±0.125)` onto `Q3_K` 16-elem SRAM layout; eliminated `dequantize_block_iq1_m` (`33.67 → 0.00 ms`), cut `hipBLAS Cijk` `-99.43%`, freed **`+404 MiB` VRAM**.
- **`0003` (`a9fbd9e`)** — `#pragma unroll 1` fixed `Q3_K`/`IQ1_M J=16` VGPR spills (`256/3 → 109–127/0`); tuned all 12 types' RDNA 4 `J=16` tile to `(64, 6, 32, 16)` (`p16 +7.45%`).
- **`0004` (`21048e2`)** — RDNA 4 `MMVQ` `nwarps=2/4` at `n=1`, `rpb=2` at `n=2..8` (`STRATA 0016`; `nwarps=4/8` at `n=1` rejected).
- **`0005` (`65e6791`)** — `BAKI V15` 2-stage `0`-spill block-radix `top_k` (`3.75 → 1.75 ms`, `-53.4%`, `+0.76%` across `5/5` workloads).
- **`0006` (`fc2de4c`)** — Opt-in `DFlash-2` vocab-shortlist `lm_head` (`default=0`; Glimmer's `202K` vocab is NOT frequency-ordered, so `32K/64K/98K` regressed `-4.3%..-21.6%`).
- **`0007`–`0008` (`e300998`, `9ed46ea`)** — Prompt-lookup fast path (`--spec-dflash-lookup-min 16`) + batch-aware `n_max` cap (`--spec-draft-batch-slots 1 --spec-draft-batch-n 7`, `dual_16k` `65.6 → 67.2` baseline gain).
- **`0009` (`5dfe0e9`)** — HIP-Graph-safe 4-slot `MMQ` `src1_q8_1` activation reuse cache (`quantize_mmq_q8_1` `-47.2%` calls, only `22 MiB` VRAM).
- **`0010`–`0011` (`43ce4a5`, `c15e68d`)** — `BAKI V20` standalone `FWHT(64/128) + SET_ROWS(Q4_0/Q8_0/F16)` fusion + ISWA `cpy_k`/`cpy_v` adjacency (`k_set_rows_quant` `2,184 → 0` calls!).
- **`0012`–`0013` (`e5edecc`, `f7e8563`)** — `qwen4-opt19a 0064` busy-aware dynamic prefill ITL chunk cap (`--prefill-itl-target-ms`, `--prefill-itl-min-chunk >= 32`).

### Notes & Caveats
- **Soak `code_edit` cold vs warm KV reuse:** `c01` cold-prefilled `427` tokens and matched Gate 3 (`a284d80751e25d44`, `95.46 tok/s`); `c02..c72` reused the warm prefix (`5` prompt tokens, `92.03–93.23 tok/s`). `json_structured` was `72/72` bit-exact (`8fa3f935a42137fd`).
- **Host swap (`swappiness=60`):** During the 30-min soak, Linux migrated `81.15 MiB` of cold anonymous pages while `23.7 GiB` RAM remained free and `llama-server` RSS stayed flat at `12,640 MiB`. All Gate 3 `opt1` ABBA and `footprint_opt1` runs showed **`0.0 MiB` swap delta**.

---

## Proposed (UNAPPLIED) `llama-swap` Cutover Diff

> **Do NOT apply until operator approves.** Live `inkling-2-mini` on `:8000` remains completely untouched.

### 1. New launcher `/home/<user>/.local/bin/run-fleet-glimmer` (proposed)
```bash
#!/usr/bin/env bash
set -euo pipefail
umask 077

PORT="${PORT:?PORT must be provided by llama-swap}"
root="$HOME/.gemini/antigravity/scratch/glimmer15-baki-opt"
rocm_lib="$HOME/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/lib"
weights="$root/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
draft="$root/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
export HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$root/build-hip-opt1/bin:$rocm_lib"

exec "$root/build-hip-opt1/bin/llama-server" \
  -m "$weights" --alias "glimmer-1.5-30b" \
  --host 127.0.0.1 --port "$PORT" --no-webui \
  -np 2 -c 131072 -ngl 99 -fa on --device ROCm0 \
  -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 --jinja \
  --reasoning-format auto --reasoning-budget 3072 \
  --model-draft "$draft" -ngld 99 --spec-type draft-dflash \
  --spec-draft-device ROCm0 --spec-draft-n-max 15 \
  --spec-draft-batch-slots 1 --spec-draft-batch-n 7 \
  --prefill-itl-target-ms 110 --prefill-itl-min-chunk 64
```

### 2. Diff against `~/.config/llama-swap/config.yaml` (proposed, unapplied)
```diff
 models:
   "inkling-2-mini":
     ttl: 600
     cmd: /usr/bin/env PORT=${PORT} /home/<user>/.local/bin/run-fleet-inkling
+  "glimmer-1.5-30b":
+    ttl: 600
+    cmd: /usr/bin/env PORT=${PORT} /home/<user>/.local/bin/run-fleet-glimmer
```
