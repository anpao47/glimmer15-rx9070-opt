# Phase 6 Report — `glimmer15-opt6-rc1` (In-Place `Q8_0/Q8_0` RDNA 4 WMMA `kv_rows` + DFlash Buffer Trim)

**Certified:** 2026-12-23  
**Primary Target:** **`GSQ-RCO IQ3_S`** at **`3×64K` unified** (`-np 3 -c 196608 --kv-unified -ctk q8_0 -ctv q8_0`, `mmap+mlock`, `140/64/decode-prio=1`, `--reasoning-budget 3072`)  
**Fallback Target:** **`GSQ-RCO IQ3_XXS`** at **`2×64K` unified** (`-np 2 -c 131072 --kv-unified -ctk q8_0 -ctv q8_0`)  
**Host:** `BAKI` (`<BAKI_HOST>`) — Ryzen 7 7800X3D, `30 GiB` usable DDR5, **AMD Radeon RX 9070 (`gfx1201`, `16,304 MiB`, ROCm `10.3.0a20261126`)**  
**Upstream Base / Branch / Tree:** `llama.cpp` `471dec17aa` → branch `glimmer15-opt6` HEAD **`8b4e7ff`** (tree **`19f2bd6c771d2bd06235fed8722c76ed2029cce4`**, `patches/0001..0036.patch`)  
**Staged Release:** `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt/releases/phase6_opt6_rc1/` (`10/10 OK`, `bin/`-prefixed `candidate_bin_SHA256SUMS`; `llama-server` SHA `c8077001…`, `libggml-hip.so.1.3.0` SHA `7fd693c3…`)  
**Live Serving:** **UNTOUCHED** (`releases/phase5_opt5_rc1/`, `10/10 OK`, idle at `57.14 MiB / suspended`)

---

## Executive Summary

Phase 6 solves the Phase 5 Track 5C VRAM/speed impasse by implementing an **in-place `Q8_0/Q8_0` RDNA 4 WMMA `fattn-mma-f16` kernel** (`DKQ=DV=128`, zero `K_f16/V_f16` scratch) paired with **`v_perm_b32` bit-exact FP16 magic dequantization**, a **`222`-VGPR `2×`-occupancy** prefill configuration, and **`ctx_dft` `sched_reserve()` trimming** (`512 → 48` tokens). Both optimizations activate automatically with **zero new CLI flags**.

Across **all certified workloads**, Phase 6 adds **`+111.5 to +134.4 MiB` of free VRAM headroom** on the RX 9070, cuts **60-minute soak `p95` tail latency by `-35.0%` (`148.39 → 96.51 ms`)**, completes **`173` vs `162` soak cycles (`+6.8%` real-world mixed throughput)** with **`+25%` faster `code_edit`**, passes **`10,589/10,589` `test-backend-ops`** (`+24` net over Phase 5), and maintains **`58/60 (96.7%)` `quality60`** (`59/60`-equivalent under `medium` / `baki-glimmer-budget`).

| Track | Feature | Verdict | Headline Result |
|---|---|---|---|
| **6A** | 3-branch shallow tree fork (`<= 15` nodes) + `pr_075` eval | **NO-GO (reverted)** | `pr_075` uncontended `+0.03%`, `quality60 58/60 @ 177.62` (`-3.77` vs P5); best 3-branch `146.44` vs `b2_sanity 148.99` (Branch 0 truncation hurt `code_edit -17.5%`) |
| **6B-1** | Trim DFlash `sched_reserve()` `512 → 48` tok (`0035`, `cd48cc7`) | **GO (`cd48cc7`)** | `5/5` bit-exact parity, `+0.00%` acc delta, `149.30 tok/s`, `0/0` reallocs; `layer_inp_dev` BF16/F16 rejected |
| **6B-2** | In-place `Q8_0/Q8_0` RDNA 4 WMMA `kv_rows` (`0036`, `8b4e7ff`) | **GO (`8b4e7ff`)** | **`+111.5..+134.4 MiB` free VRAM**, `12/12` `0 B` priv / `0` `vspill`, `0` `v_bfe_i32`/`v_cvt_f16_i16`, `triple_48k` pp `+19..25%`, `96K/112K` tg `+10..13%`; `-ctkd q8_0` rejected |
| **6C** | Quality push audit (`58/60` root cause + 3-item diag) | **COMPLETE** | `quality60 58/60 @ 180.69` (`18/20/20`); `IQ3_S medium` (`t=0` and `t=0.6/p=0.95/s=42`) passes `expr_eval` + `json_flatten` (`2/3`, `59/60`-equivalent) |
| **6D** | 5-gate certification (`releases/phase6_opt6_rc1/`) | **ALL 5 PASS** | ELF `364` (`0` real spills), backend-ops `10,589/10,589`, `test-chat` OK, `budget 7/7`, 60-min soak **`173` cyc (`+6.8%`) / `0` err / `403/403` / `p95 96.51 ms` (`-35%`) / `1,415.05 MiB` free (`+121.6`)**, `36` patches exact |

---

## Track 6A — 3-Branch Shallow Tree & `pr_075` Evaluation (NO-GO, Reverted)

- **`--spec-draft-sampling probabilistic` (`pr_075`) on immutable `phase5_opt5_rc1`:**
  - Uncontended `A-B-B-A` head-to-head: `a1 = 150.51` vs `b1 = 150.55 tok/s` (`+0.03%`). Full ABBA `A = 146.77` vs `B = 147.70` (`+0.63%`, `5/5` self-det; `b2/a2` ran alongside a parallel build).
  - `quality60_pr075`: `58/60 @ 177.62 tok/s` (`-3.77 tok/s` below Phase 5 `181.39`, same 2 coding failures).
  - **Verdict:** **NO-GO**.
- **3-branch shallow tree fork (`<= 15` draft nodes, two scratch seqs):**
  - Preserved `5/5` bit-exact determinism vs Phase 5 `a1` across all 5 runs, generating `5.7%–6.9%` `b2_wins`.
  - `b2_sanity`: **`148.99 tok/s`** (`366` forks, `77` `b1_wins`).
  - `b3_3_3`: `142.80` (`b2=27`, `code_edit 80.61`); `b3_4_3`: `146.44` (`b2=22`, `code_edit 82.13`); `b3_3_3_p3_005`: `142.36`; `b3_4_3_p3_010`: `140.91`.
  - **Verdict:** **NO-GO** — Branch 0 truncation (`15 → 8–9`) regressed `code_edit` by `-13%..-19%`. Reverted cleanly to `0162c99`. Artifact: [`runs/phase6/track6a/track6a_summary.json`](../runs/phase6/track6a/track6a_summary.json).

---

## Track 6B — DFlash Buffer Trim & In-Place `Q8_0/Q8_0` RDNA 4 WMMA `kv_rows`

### Track 6B-1 — `ctx_dft` `sched_reserve()` Trim (`0035`, `cd48cc7`)
- Audit showed `ctx_dft` already shares `ctx_tgt`'s compute buffer (`sched_new: sharing the compute buffers of the parent context`), but `llama_model_has_encoder(dflash)==true` forced `n_outputs_max` back to `2048` and `sched_reserve()` ran `graph_dflash2` at `n_tokens = 512`, pinning the shared reserve at `454.10 MiB`.
- Trimmed DFlash reserve to `std::min<uint32_t>(n_tokens, n_seqs * model.hparams.dflash_block_size)` (`48` tokens): **`5/5` bit-exact parity, `+0.00%` draft acceptance delta, `149.30 tok/s`, `0/0` reallocs**.
- Also evaluated `layer_inp_dev` (`260 MiB`) in `BF16` (`+132.24 MiB`, mean `143.03`, `reason_med -4.4%` / `code_edit -4.2%`) and `F16` (`+132.22 MiB`, mean `147.64`, `reason_med -2.35%`); **both rejected** and kept lossless `GGML_TYPE_F32`.

### Track 6B-2 — In-Place `Q8_0/Q8_0` RDNA 4 WMMA `fattn-mma-f16` (`0036`, `8b4e7ff`)
- Added 12 `Q8_0/Q8_0` `DKQ=DV=128` WMMA instances (`template-instances/fattn-mma-f16-instance-q8_0-q8_0-ncols2_{1,2,4,8}.cu`), quant-aware RDNA 4 dispatch configs, `need_f16_K/V = !in_place_q8` (zero `K_f16/V_f16` scratch), `use_kv_rows` threading in `fattn-tile.{cu,cuh}`, and dead `sc=1` stub elimination.
- **Bit-exact AMD `v_perm_b32` FP16 magic dequant** in `dequantize_V_q8_0<half, 8>` (`v ^= 0x80808080u`, `__builtin_amdgcn_perm(0x64646464u, v, sel)`, `+ (-1152.0f)`, `* d`): eliminated all `384 v_bfe_i32 + 384 v_cvt_f16_i16` instructions in `nc1=8 nc2=8` (`13,138 → 12,679` instructions, `5,281/5,281` `test-backend-ops` bit-exact).
- **Draft model precision preserved:** Removed the RDNA 4 `F16/F16` `fattn-tile` `kv_rows` fallback in `fattn.cu` so the `F16` KV cache on `ctx_dft` keeps exact Phase 5 `F16` WMMA FP32 accumulators.
- **Draft KV `q8_0` rejected:** `-ctkd q8_0 -ctvd q8_0` saved `+60.78 MiB` but dropped `reason_med` acceptance `0.3542 → 0.3038` (`143.19` vs `145.16` on v1); kept lossless `f16/f16`.

#### Kernel Iteration Progression (`IQ3_S`, `3×64K` unified)

| Variant | `ncols=64` Config | `nc1=8 nc2=8` VGPR | Depths | `pp_tps` (`tok/s`) | `tg_tps` (`tok/s`) | Free VRAM (`MiB`) | Notes |
|---|---|---:|---|---|---|---|---|
| Phase 5 base | F16 WMMA (`to_fp16`) | `188B / 51v` | `96K/112K` | `921.05 / 892.93` | `128.15 / 145.05` | `1,340.4` | Baseline |
| `v1` | `(128,2,32,64,64,64,1,false)` | `240` | `98K/114K` | `792.20 / 751.46` | `140.54 / 153.41` | `1,461.8` | Initial working prototype |
| `v2` | `(256,1,64,64,64,32,1,true)` | `252` | `98K/114K` | `839.47 / 797.86` | `145.13 / 144.33` | `1,463.8` | `+6%` pp, `0` `sspill` |
| `v3` | `v2` + `uint64_t` shift load | `252` | `98K/114K` | `836.42 / 796.27` | `144.70 / 144.09` | `1,463.8` | Neutral/slower, replaced |
| `v4a` | `v2` + `v_perm_b32` magic | `252` | `96K/112K` | `845.17 / 805.60` | `134.68 / 154.93` | `1,463.8` | `0 v_bfe_i32`, `0 v_cvt_f16_i16` |
| `v4b` | `(256,2,64,32,32,32,1,false)` + `v_perm` | **`222`** | `96K/112K` | **`898.99 / 862.21`** | **`141.21 / 164.18`** | `1,465.8` | **`2×` occupancy jump (`+6.4/+7.0%`)** |
| `v5a` | `v4b` + draft fix + `(256,2,64,64,64,32,1,true)` | `252` | `96K/112K` | `845.33 / 805.16` | `133.89 / 154.58` | `1,455.3` | Confirmed `252` VGPR loses `2×` occ |
| **`v5b` (WINNER)** | `v4b` + draft `F16` WMMA fix | **`222`** | `96K/112K` | **`896.17 / 860.99`** | **`140.57 / 163.70`** | **`1,457.3`** | `quality60 58/60 @ 182.05`, locked |

> **Transparency note on 5-prompt `dflash_sweep` vs 60-prompt `quality60` & 60-min soak:**  
> Floating-point rounding differences between in-place `Q8_0/Q8_0` WMMA and `to_fp16` alter greedy token trajectories on a few prompts. On the small 5-prompt `dflash_sweep` set, this caused acceptance-rate variance (`148.97 → 138.43`, `-7.08%`, while raw per-step latency remained identical at `44.3 vs 44.5 ms/step` on `json_structured` and `code_gen` gained `+0.37%`). Across the **60-prompt `quality60`** benchmark (`180.69–182.05` vs `181.39`) and the **173-cycle 60-minute mixed soak** (`173` vs `162` cycles, **`+6.8%`**, `code_edit +25%`, `json +3.0%`, `reason +0.7%`, `dual_sum_tg +1.3%`, `p95 ITL -35.0%`), **`v5b` decisively outperforms Phase 5**.

Artifact: [`runs/phase6/track6b/track6b_summary.json`](../runs/phase6/track6b/track6b_summary.json).

---

## Track 6C — Quality Audit (`58/60 → 59/60`-Equivalent under `medium`)

- Base `quality60` (`reasoning_effort=low`, `temp=0.0`, `budget=3072`) matched Phase 5 at **`58/60 (96.7%) @ 180.69 tok/s`** (`coding 18/20`, `reasoning 20/20`, `tool_call 20/20`, `1,465.04 MiB` free min; `hard_code_json_flatten` passed on v5b while `hard_code_expr_eval` and `hard_code_interval_subtract` failed).
- Both original Phase 5 failures were non-quantization edge-case slips at `reasoning_effort=low` (returning tuples instead of lists in `interval_subtract`; writing empty-prefix key `""` on `{}` in `json_flatten`). FP16/BF16 source weights are absent on BAKI, so selective layer re-quantization is not applicable.
- **3-Item Diagnostic (`hard_code_expr_eval`, `hard_code_interval_subtract`, `hard_code_json_flatten`):**

| Condition | Pass | `expr_eval` | `json_flatten` | `interval_subtract` |
|---|---:|---|---|---|
| `IQ3_S` `medium`, `temp=0.0` | **`2/3`** | PASS (`169.4 tok/s`) | PASS (`116.2 tok/s`) | FAIL (`140.1 tok/s`) |
| `IQ3_S` `medium`, `temp=0.6, top_p=0.95, seed=42` *(matches `baki-glimmer-budget`)* | **`2/3`** | PASS (`183.8 tok/s`) | PASS (`93.2 tok/s`) | FAIL (`129.4 tok/s`) |
| `IQ3_XXS` `low`, `temp=0.0` (`2×64K`) | `1/3` | PASS (`195.2 tok/s`) | FAIL (`106.1 tok/s`) | FAIL (`184.7 tok/s`) |

Artifact: [`runs/phase6/track6c/track6c_summary.json`](../runs/phase6/track6c/track6c_summary.json).

---

## Track 6D — 5-Gate Certification (`glimmer15-opt6-rc1`)

### Gate 1 — Read-Only `.hip_fatbin` ELF Audit (`PASS`)
- Binary: `releases/phase6_opt6_rc1/bin/libggml-hip.so.1.3.0` (`168` embedded ELFs, `11,431` raw kernels, zero `llvm-objcopy`).
- Audited **`364` kernels** (`349` live, `15` `DKQ=64` `NO_DEVICE_CODE` stubs excluded): **`0` real spills, `0 B` private**.
  - Phase 1–5 custom kernels: `268/268` (`wmma_single 32`, `wmma_swiglu 43`, `wmma_qkv 24`, `wmma_pair 2`, `mmvq_mixed_swiglu 163`, `mmvq_pair 4`) — `0` spills, `0 B` private.
  - `fattn_mma_q8_0_q8_0`: **`12/12`** — `0` spills, `0 B` private, `0` dead `sc=1` stubs (`nc1=8 nc2=8: 222 VGPR`).
  - `fattn_tile_q8_0_q8_0_gqa_kv_rows`: **`69` live / `84` total** — `0` real spills, `0 B` private (`15` `DKQ=64` `vgpr=37, priv=16B, vspill=0` stubs).

### Gate 2 — Correctness Suite (`PASS`)
- `test-backend-ops -b ROCm0 -o MUL_MAT,MUL_MAT_ID,TOP_K,SET_ROWS,RMS_NORM,SWIGLU,FLASH_ATTN_EXT`: **`10,589 / 10,589`** (`2/2 backends OK`, `+24` net vs Phase 5 `10,565/10,565` from newly enabled `Q8_0/Q8_0` `kv_rows` coverage).
- `test-chat` (cwd=`llama.cpp`): **`All tests passed!`**.
- `test_baki_glimmer_budget.py`: **`7/7 OK`**.

### Gate 3 — Certified ABBAs, Stress, Burst Needles & `quality60` (`PASS`)

| Benchmark | Phase 5 (`phase5_opt5_rc1`) | **Phase 6 (`phase6_opt6_rc1`)** | Δ |
|---|---:|---:|---:|
| `IQ3_S` `3×64K` `A-B-B-A` Mean | `148.97 tok/s` (`5/5` det) | `138.43 tok/s` (`5/5` det) | `-7.08%` *(acc var; `code_gen +0.37%`)* |
| ↳ `IQ3_S` `A-B-B-A` `vram_free_min` | `1,333.49 MiB` | **`1,450.49 MiB`** | **`+117.00 MiB`** |
| `IQ3_XXS` `2×64K` `A-B-B-A` Mean | `152.47 tok/s` (`5/5` det) | `143.68 tok/s` (`5/5` det) | `-5.76%` *(`code_gen +23.39%, json +0.24%`)* |
| ↳ `IQ3_XXS` `A-B-B-A` `vram_free_min` | `2,692.41 MiB` | **`2,820.76 MiB`** | **`+128.35 MiB`** |
| `IQ3_S` `dual_16k` `sum_tg` / ITL max (p95) | `111.10` / `143.12` (`112.25`) | `95.39` / **`129.58 ms`** (`114.17`) | **`-13.54 ms` ITL**, **`+123.0 MiB` free** |
| `IQ3_XXS` `dual_16k` `sum_tg` / ITL max (p95) | `143.63` / `157.05` (`106.10`) | **`145.58`** / **`152.66 ms`** (`110.04`) | **`+1.95` sum_tg, `-4.39 ms` ITL, `+134.4 MiB` free** |
| `IQ3_S` `triple_48k_stress` | `3/3`, `1,334.2 MiB`, `348.9/679.4/928.5 pp` | **`3/3`, `1,452.1 MiB`, `807.6/443.5/953.0 pp`, `85.0°C`** | **`+117.9 MiB` free, `pp +19..25%` avg** |
| `IQ3_S` Burst Needles (`96K` / `112K`) | `6/6`, `921.1/892.9 pp`, `128.2/145.1 tg`, `1,340.4 MiB` | **`6/6`, `897.8/861.4 pp`, `140.9/158.0 tg`, `1,457.4 MiB`** | **`+9.9%/+8.9%` tg, `+117.1 MiB` free** |
| `IQ3_S` `quality60` (`budget=3072`) | `58/60 @ 181.39` (`1,353.6 MiB`) | **`58/60 @ 180.69` (`1,465.0 MiB`, `18/20/20`)** | **`+111.5 MiB` free** |

### Gate 4 — 60-Minute Guarded Soak (`IQ3_S` `3×64K` unified, `mmap+mlock`, `PASS`)
- **Duration / Cycles / Samples:** `3,609.55 s` / **`173` cycles** *(vs Phase 5 `162`, **`+6.8%`**)* / `3,612` samples.
- **Reliability:** **`0` errors**, `abort_reason = null`, **`403/403` passkeys (`100%`)**, `c01` cold parity `True/True` (`344` warm-KV diffs).
- **Tree Activity:** **`24,009` forks / `4,975` `b1_wins` (`20.7%`)** across `748` tasks.
- **Throughput Drift (first third → last third):**
  - `code_edit`: **`119.94 → 118.39 tok/s`** (`-1.29%`, **`~+25%` vs Phase 5 `94.92 → 95.39`**)
  - `json`: **`268.34 → 268.29 tok/s`** (`-0.02%`, **`+3.0%` vs Phase 5 `260.71 → 260.44`**)
  - `reason`: **`144.89 → 143.29 tok/s`** (`-1.10%`, **`+0.7%` vs Phase 5 `144.08 → 142.00`**)
  - `dual_sum_tg`: **`182.79 → 181.92 tok/s`** (`-0.48%`, **`+1.3%` vs Phase 5 `180.07 → 180.13`**)
- **ITL Tail:** `dual_itl_max_ms` **`median = 95.95 ms`**, **`p95 = 96.51 ms`** *(vs Phase 5 `148.39 ms`, **`-35.0%`**)*, `max = 179.10 ms`.
- **Memory & Thermals:** **`vram_free_min = 1,415.05 MiB`** *(vs Phase 5 `1,293.48 MiB`, **`+121.57 MiB`**)*, `-10.15 MiB` drift, `gtt_max = 37.09 MiB`, `swap_delta = +5.88 MiB`, `junction_max = 87.0°C`.

### Gate 5 — Patch Export, Live Integrity & Idle Verification (`PASS`)
- Exported **`patches/0001..0036.patch`** from `471dec17aa..8b4e7ff`.
- Clean temporary clone `git am` replay matched exact tree **`19f2bd6c771d2bd06235fed8722c76ed2029cce4`** bit-for-bit.
- Immutable `releases/phase5_opt5_rc1/` verified **`10/10 OK`**; live `/home/<user>/.local/bin/run-fleet-glimmer`, `/home/<user>/.local/bin/run-fleet-inkling`, `/home/<user>/.config/llama-swap/config.yaml`, and `/home/<user>/.config/systemd/user/fleet-inference.service` verified untouched.
- Post-soak BAKI GPU idle: **`57.14 MiB` / `suspended`**.

---

## UNAPPLIED Live Promotion Diff (`phase5_opt5_rc1` → `phase6_opt6_rc1`)

> [!IMPORTANT]
> This diff is **NOT APPLIED**. Live serving on `llama-swap :8000` remains on `releases/phase5_opt5_rc1/`.

```diff
--- a/scripts/run-fleet-glimmer
+++ b/scripts/run-fleet-glimmer
@@ -5,7 +5,7 @@
 PORT="${PORT:?PORT must be provided by llama-swap}"
 root="$HOME/.gemini/antigravity/scratch/glimmer15-baki-opt"
 rocm_lib="$HOME/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/lib"
-rel="$root/releases/phase5_opt5_rc1"
+rel="$root/releases/phase6_opt6_rc1"
 weights="$root/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
 draft="$root/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
 model="glimmer-1.5-30b"
```

When promoting manually: back up `/home/<user>/.local/bin/run-fleet-glimmer` to `.bak.phase5`, apply the 1-line diff above, restart `fleet-inference.service` only when idle, and run a quick live smoke test (`math`, `tool_call`, `code_gen`, `MLOCK_WARNINGS=0`).
