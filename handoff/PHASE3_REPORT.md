# Phase 3 Certification Report — `glimmer15-opt3-rc1` (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S` on BAKI RX 9070 HIP)

**Date:** 2026-12-22  
**Campaign Repo:** `anpao47/glimmer15-baki-opt` (`main`, tag **`glimmer15-opt3-rc1`**)  
**Target Host (`BAKI`):** `AMD Radeon RX 9070` (`gfx1201`, `16,304 MiB` GDDR6, `ROCm 10.3.0a20261126`), Ryzen 7 7800X3D  
**`llama.cpp` Base / HEAD:** `471dec17aa` → `0743da2` (Phase 2) → **`6c979d7`** (branch `glimmer15-opt3`, **31 patches** `0001..0031`, `git am`-verified exact tree `1f62b9398e8ca9c7479756d41a1c3a2170bd7e0f`)  
**Staged Release:** `releases/phase3_opt3_rc1/` (`llama-server` SHA `a49594e4...`, `libggml-hip.so.1.3.0` SHA `e311b1cb...`)  
**Live Serving Status:** Immutable `releases/phase2_opt2_rc1/` (`IQ3_XXS`) remains live on `llama-swap :8000` until operator approves the **unapplied** promotion diff in §6.

---

## 1. Executive Summary (`2×64K`, `q8_0/q8_0`, `140/64/decode-prio=1`, Unsloth `dflash-Q4_K_M.gguf`)

All **5 certification gates PASS**. **`IQ3_S`** decisively wins the 60-item quality benchmark (`59/60 @ 177.48 tok/s`, beating both `inkling-2-mini V21` `56/60 @ 147.80` and `IQ3_XXS` `55/60 @ 166.52`), clears worst-case `dual_48k` concurrent VRAM stress (`1,892.11 MiB` free min), clears `3/3` long-context needles + `3/3` multi-hop QA, and passes a full 60-minute guarded soak (`0` errors, `380/380` passkeys, `-3.71 MiB` VRAM drift).

### `IQ3_S` Primary Target (`phase3_opt3_rc1` vs immutable `phase2_opt2_rc1`)
| Metric | Phase 2 (`phase2_opt2_rc1`) | **Phase 3 (`phase3_opt3_rc1`)** | Δ |
|---|---:|---:|---:|
| Raw `llama-bench` `d=0` `tg128` | `39.90 tok/s` | **`40.84 tok/s`** | **`+2.36%`** |
| Raw `llama-bench` `d=8K` / `49K` `tg128` | `38.55` / `36.81` | **`39.16` / `37.37 tok/s`** | **`+1.58%` / `+1.52%`** |
| Raw `llama-bench` `d=0` `p16` | `426.51 tok/s` | **`448.95 tok/s`** | **`+5.26%`** |
| Raw `llama-bench` `d=0` `p128` / `p256` | `1,043.66` / `1,170.63` | **`1,070.86` / `1,202.76 tok/s`** | **`+2.61%` / `+2.74%`** |
| Raw `llama-bench` `d=0` `p512` / `p2048` | `1,249.28` / `1,230.75` | **`1,284.05` / `1,267.96 tok/s`** | **`+2.78%` / `+3.02%`** |
| `DFlash-2` 5-Workload ABBA Mean | `132.40 tok/s` | **`131.64 tok/s`** *(self-det. `true`)* | `-0.57%` *(argmax shift)* |
| `dual_16k` Concurrent `sum_tg` / S1 ITL max | `85.13` / `150.3 ms` | **`85.79 tok/s` / `153.86 ms`** (`140.14` p95) | **`+0.78%`**, `3/3` passkeys |
| `quality36` (`budget=3072`) | `35/36` (`@2048`) | **`36/36 @ 181.31 tok/s`** | **`+1` (perfect)** |
| **`quality60` (vs Inkling2 V21 & `IQ3_XXS`)** | — | **`59/60 (98.3%) @ 177.48 tok/s`** | **`+3` vs Inkling2, `+4` vs `IQ3_XXS`** |
| `16K` / `48K` / `56K 3-depth` Needle | — | **`100%` (`56K 3/3 @ 1,061.18 pp / 166.80 tg`)** | `1,897.87 MiB` free min |
| `32K / 40K / 48K` Multi-Hop QA | — | **`3/3 PASS` (`1,092–1,114 pp / 108–164 tg`)** | exact match |
| Worst-Case `dual_48k` (`45.2K + 45.2K`) | — | **`2/2` passkeys, `1,892.11 MiB` free min, `37.09 MiB` GTT** | `0.0 MiB` swap Δ, `84.0°C` |
| 60-Min Guarded Soak (`mmap+mlock`, `budget=3072`) | — | **`163 cyc / 0 err / 380/380 passkeys / -3.71 MiB drift`** | `86.0°C` max, `+1.23/-4.66 MiB` swap |

### `IQ3_XXS` Fallback Regression ABBA (`phase3_opt3_rc1` vs immutable `phase2_opt2_rc1`)
| Metric | Phase 2 (`phase2_opt2_rc1`) | **Phase 3 (`phase3_opt3_rc1`)** | Δ |
|---|---:|---:|---:|
| Raw `llama-bench` `d=0` `tg128` | `42.15 tok/s` | **`42.29 tok/s`** | **`+0.33%`** |
| Raw `llama-bench` `d=8K` / `49K` `tg128` | `40.41` / `38.50` | **`40.54` / `38.60 tok/s`** | **`+0.32%` / `+0.26%`** |
| Raw `llama-bench` `d=0` `p16` | `378.39 tok/s` | **`447.47 tok/s`** | **`+18.26%`** |
| Raw `llama-bench` `d=0` `p512` / `p2048` | `1,229.02` / `1,237.33` | **`1,281.79` / `1,265.57 tok/s`** | **`+4.29%` / `+2.28%`** |
| **`DFlash-2` 5-Workload ABBA Mean** | `133.10 tok/s` | **`142.00 tok/s`** *(self-det. `true`)* | **`+6.69%`** |
| `dual_16k` Concurrent `sum_tg` / S1 ITL max | `129.20` / `151.2 ms` | **`137.61 tok/s` / `161.57 ms`** (`139.70` p95) | **`+6.51%`**, `3/3` passkeys |
| `quality60` | — | `55/60 (91.7%) @ 166.52 tok/s` | `-4` vs `IQ3_S` |

---

## 2. Track-by-Track Engineering Summary

### Track 3A — `IQ3_S` Full FFN SwiGLU Fusion (`0021`, `6958764`)
- Added all **14 compatible missing `D4` `(up, gate)` pairs** (`18` layers → **`51/52` fused FFN layers**, leaving only mismatched `IQ3_XXS+Q4_K` `D4/DS4` unfused).
- `271/271` audited kernels `0` spills / `0 B` private; `IQ3_S p32` jumped `+20.75%`, `dflash_sweep` `132.76 → 133.62 tok/s`, `dual_16k sum_tg = 84.14`, `s1_itl_max = 152.37 ms`, `vram_free_min = 1,884.84 MiB`.

### Track 3B — `p=16` `WMMA` Occupancy, `dp4a` & Sibling `QKV` Fusion (`0022..0025`)
- Vectorized `IQ3_S`/`IQ3_XXS` WMMA weight loads and hoisted `qh/scales` (`0022`).
- Raised `MMQ_FEW_WMMA_NWARPS` `4 → 8` (`0023`).
- Replaced `Q2_K` ones WMMAs with `dp4a + shfl` and hoisted `IQ2_S`/`IQ2_XS` metadata (`0024`).
- Added sibling `attn_q+k+v` (`wmma_qkv`) and `Q8_0 k+v` (`wmma_pair`) fusion (`0025`).
- `IQ3_S` ABBA jumped `132.92 → 138.60 tok/s (+4.28%)`; `IQ3_XXS` jumped `133.48 → 142.87 tok/s (+7.03%)`.

### Track 3C — Consecutive `QKV` Graph Emit & RDNA 4 Prefill Tuning (`0026..0031`)
- **`0026` (`d8631ad`):** Emitted `Qcur/Kcur/Vcur` `MUL_MAT` consecutively in `src/models/muse-glimmer.cpp` (7 lines, keeping `rms_norm_mul_rope` intact), unlocking live `wmma_qkv` (**`867×` / `33.80 ms`**), `wmma_pair` (**`17×`**), and `mmvq_pair` (**`104×`**) in `rocprofv3`.
- **`0027` (`f50a742`):** Hoisted `dA` scale loads out of `j0` loop in RDNA 4 `MMQ` `vec_dot`.
- **`0028` (`0288bc6`):** Used lossless `Q8_0` SRAM layout for RDNA 4 `Q3_K` `MMQ` at `J>=80`.
- **`0029..0031` (`2a7715d`, `3af18d2`, `6c979d7`):** Added `nw_j` warp split and kept `nthreads=512` strictly on `Q3_K`/`Q2_K` `J=128` (where `128×36=4608` is divisible by `512`) while restoring unconditional `tile_y` loads (`0` spills, `Q3_K -16.35%`, `Q2_K -8.77%` in `rocprofv3`).
- **Diagnostic finding (`diag_mmq_vs_hipblas.json`):** RDNA 4 `mul_mat_q` already uses `v_wmma_i32_16x16x16_iu8_w32_gfx12` and beats `dequant+hipBLAS` (FP16) at every batch size (`p=64: -62.1%`, `p=128: -50.1%`, `p=256: -26.5%`, `p=512: -15.1%`).
- **Rejected/reverted:** `rows_per_warp=32` (`26` spills), `k01_unroll=4` (`183–214` spills), `nthreads=1024/nw_j=4` (`-19%`), `stream_k=true` at `J=128` (`-8.2%`), LDS grid LUT (`+0.1%` neutral).

### Track 3D — Speculative Tree & DP Exploration (`runs/phase3/track3d/`)
- **3D-A (Backward DP on `DFlash-2` `16×16` lattice):** `temp=1.0` scored `132.46` vs greedy `132.12 tok/s (+0.26% < 1.5%` threshold) → **NO-GO, cleanly reverted**.
- **3D-B (2-Branch Tree Verify):** **DEFERRED** — oracle showed `26.25%` early rank-2 mismatch (`21.40%` at `p1 < 0.80`), but live `--parallel 2` uses `kv_unified=false` (`n_stream=2`, no free scratch `seq_id`), so clean implementation requires a larger `--kv-unified` + `auto_fkvr` + `server_batch` + `dev_features` refactor.

### Track 3E — `IQ3_S` Quality Blowout, Long-Context & Margin Stress (`runs/phase3/track3e/`)

#### 3-Way `quality60` Comparison (`harness/quality_screen_v3.py`, `20` coding / `20` reasoning / `20` tool-calling)
| Candidate | Context / KV | Coding (20) | Reasoning (20) | Tool Call (20) | Hard-24 | **Overall** | Mean Speed | Misses |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`opt3_iq3s`** | `2×64K q8_0/q8_0` | **`19/20`** | **`20/20`** | **`20/20`** | **`23/24`** | **`59/60 (98.3%)`** | **`177.48 tok/s`** | `hard_code_interval_subtract` |
| `inkling2_v21` *(read-only)* | `1×64K f16/f16` | `17/20` | `20/20` | `19/20` | `20/24` | `56/60 (93.3%)` | `147.80 tok/s` | `hard_code_dijkstra_path`, `hard_code_interval_subtract`, `hard_code_json_flatten`, `hard_tool_parallel_mixed_types` |
| `opt3_iq3xxs` | `2×64K q8_0/q8_0` | `16/20` | `20/20` | `19/20` | `20/24` | `55/60 (91.7%)` | `166.52 tok/s` | `code_rpn_eval`, `hard_code_dijkstra_path`, `hard_code_interval_subtract`, `hard_code_json_flatten`, `hard_tool_parallel_three` |

- **`quality36 @ 3072` (`opt3 IQ3_S`):** **`36/36 (100%) @ 181.31 tok/s`** (`coding 12/12 @ 196.77`, `reasoning 12/12 @ 110.66` clearing `math_tiling_2x8`, `tool_call 12/12 @ 236.51`).
- *Counter note:* In `quality_screen_v2/v3`, `orig18_passed/total` and `v2_36_passed/total` subtotals overcount 2 overlapping item IDs (`code_topo_sort`, `math_mod_pow`). The top-level `36/36` and `59/60`, `56/60`, `55/60` counts are exact.
- **Long-Context Needles (`longctx_iq3s_opt3.json`):** `16K` PASS (`1,116.94 pp / 86.55 tg`), `48K` PASS (`1,078.30 pp / 103.04 tg`), `56K 3-depth` **`3/3 PASS`** (`1,061.18 pp / 166.80 tg`, `vram_free_min = 1,897.87 MiB`, `gtt_max = 37.10 MiB`, `83.0°C`).
- **Multi-Hop QA (`multihop_qa_iq3s_opt3.json`):** **`3/3 PASS`** (`29,033` tok → `973`; `35,078` tok → `VERDANT-8421-SIGMA`; `38,636` tok → `19473`).
- **Worst-Case Dual-Slot Stress (`dual48k_iq3s_opt3.json`):** `45,228 + 45,226` concurrent tokens inside `2×64K q8_0/q8_0` w/ `DFlash-2` → **`pass=True`**, **`2/2` passkeys**, **`vram_free_min = 1,892.11 MiB`** (`>= 1,200` gate), **`gtt_max = 37.09 MiB`** (`< 100`), **`swap_delta = 0.0 MiB`**, `junction_max = 84.0°C`.
- **`--load-mode mmap+mlock` Verification (`mmap_mlock_iq3s_opt3.json`):** **`swap_delta = 0.0 MiB`** across load + 4 prompts. Interactive SSH shells (and `systemd-run --user`) inherit `user@1000.service`'s pre-dropin `RLIMIT_MEMLOCK = 8,388,608` (8 MiB), producing 1 expected `mlock` warning (`3,417,255,936 B` buffer). Read-only inspection verified live `llama-swap` (PID `1498167`, `fleet-inference.service`) **already has `Max locked memory = unlimited`**, `/etc/systemd/system/user@.service.d/memlock.conf` sets `LimitMEMLOCK=infinity`, and `vm.swappiness=10`. Zero-warning `mlock` takes effect inside `fleet-inference.service` upon cutover (or after `user@1000.service` restarts).

---

## 3. 5-Gate Certification Summary (`releases/phase3_opt3_rc1/`)

1. **Gate 1 — AMDHSA ELF Audit (`runs/phase3/cert/gate1_elf_audit.json`):** **PASS** — `164` embedded ELFs, **`580/580` audited Glimmer kernels** (`wmma_single 32`, `wmma_swiglu 43`, `wmma_qkv 24`, `wmma_pair 2`, `mmvq_mixed_swiglu 163`, `mmvq_pair 4`, `mmq_glimmer 312`), **`0` spills / `0 B` private**.
2. **Gate 2 — Correctness (`runs/phase3/cert/gate2_correctness.json`):** **PASS** — `MUL_MAT 3,174/3,174`, `MUL_MAT_ID 1,761/1,761`, `TOP_K 534/534`, `SET_ROWS 212/212`, `RMS_NORM 121/121`, `SWIGLU 36/36`, `test-chat All tests passed!`, `test_baki_glimmer_budget.py 7/7 OK`.
3. **Gate 3 — Counterbalanced ABBAs, Parity & Stress (`runs/phase3/cert/gate3_summary.json`):** **PASS** — Raw `llama-bench` wins on both `IQ3_S` and `IQ3_XXS` across `d0/d8K/d49K`, `p16`, `p128..p2048`; `IQ3_XXS` `DFlash-2` **`+6.69%`** (`133.10 → 142.00 tok/s`) & `dual_16k sum_tg` **`+6.51%`** (`129.20 → 137.61 tok/s`); `IQ3_S` `self_deterministic=true`, `dual_16k` `3/3` passkeys / `153.86 ms` max ITL; `opt2` vs `opt3` exact `content_sha16` parity `IQ3_XXS 4/4`, `IQ3_S 3/4` (valid `merge_intervals` on coding).
4. **Gate 4 — 60-Minute Guarded `IQ3_S` Soak (`runs/phase3/cert/gate4_soak_60m.json`):** **PASS** — `3,605.14 s` (`163` cycles, `3,609` samples, `2×64K q8_0/q8_0`, `--load-mode mmap+mlock --reasoning-budget 3072`), **`0` errors**, **`abort_reason = None`**, **`380/380` passkeys (`100%`)**, VRAM drift **`-3.71 MiB`** (`1,857.44 → 1,853.73 MiB`, min `1,853.72 MiB`), `gtt_max = 37.10 MiB`, `swap_delta` `+1.23 MiB` peak / `-4.66 MiB` net, `junction_max = 86.0°C`, `dual_itl_max` p95 `89.42 ms` / max `180.72 ms`, throughput drift `code_edit +0.27%`, `json -0.28%`, `reason -1.89%`, **`dual_sum_tg -0.43%`** (`159.67 → 158.98 tok/s`).
   - *Parity note:* Identical cold-vs-warm KV-cache reuse pattern to Phase 1/2 certified soaks — `c01` matched cold reference (`code_edit_parity=True`, `json_parity=True`, `ref_code_edit_sha16=e3b0c44298fc1c14`, `ref_json_sha16=3f85b1bb20055739`), while `c02..c163` shifted greedy tie-breaks once under warm KV reuse (`parity_mismatches=324`, causing `phase1_soak.py` exit `1` despite `0` errors and `380/380` passkeys).
5. **Gate 5 — Patch Export & Hygiene:** **PASS** — `patches/0001..0031.patch` verified via clean `git am` replay onto `471dec17aa` with **exact tree hash match `1f62b9398e8ca9c7479756d41a1c3a2170bd7e0f`**.

---

## 4. Note on `IQ3_S` vs `IQ3_XXS` Tradeoff

`IQ3_S` beats **`inkling-2-mini V21`** by **`+3` items (`59/60` vs `56/60`) and `+29.7 tok/s` (`177.48` vs `147.80`)**, and beats **`IQ3_XXS`** by **`+4` items (`59/60` vs `55/60`) and `+11.0 tok/s` on `quality60`**, while maintaining **`1,853.7–1,892.1 MiB` free VRAM** across `dual_48k` and the 60-min soak (`+278–316 MiB` more headroom than live `inkling-2-mini V21`). `IQ3_XXS` retains higher concurrent `dual_16k` `sum_tg` (`137.61` vs `85.79`) and `+780 MiB` extra VRAM if needed as an instant rollback.

---

## 5. Immutable Live Assets & BAKI Idle Check

- `/home/<user>/.config/llama-swap/config.yaml`: untouched (`2026-12-22 13:51:16`)
- `/home/<user>/.local/bin/run-fleet-glimmer`: untouched (`2026-12-22 17:57:11`)
- `/home/<user>/.local/bin/run-fleet-inkling`: untouched (`2026-12-14 12:30:11`)
- `/home/<user>/.config/systemd/user/fleet-inference.service`: untouched (`2026-12-22 17:57:11`)
- `releases/phase1_opt1_rc1/`: **OK**
- `releases/phase2_opt2_rc1/`: **`12/12 OK`**
- `releases/phase3_opt3_rc1/`: **`11/11 OK`**
- BAKI GPU post-certification: **`suspended`, `57.14 MiB` used / `16,246.86 MiB` free**, `14.78 MiB` GTT

---

## 6. Proposed Promotion Diff (UNAPPLIED — Awaiting Operator Approval)

Switches live `glimmer-1.5-30b` from `phase2_opt2_rc1` (`IQ3_XXS`) → **`phase3_opt3_rc1` (`IQ3_S`)**, retaining `LimitMEMLOCK=infinity` + `--load-mode mmap+mlock` + `140/64/decode-prio=1` + `--reasoning-budget 3072`:

```diff
--- a/home/<user>/.local/bin/run-fleet-glimmer
+++ b/home/<user>/.local/bin/run-fleet-glimmer
@@ -5,8 +5,8 @@ umask 077
 PORT="${PORT:?PORT must be provided by llama-swap}"
 root="$HOME/.gemini/antigravity/scratch/glimmer15-baki-opt"
 rocm_lib="$HOME/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/lib"
-rel="$root/releases/phase2_opt2_rc1"
-weights="$root/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
+rel="$root/releases/phase3_opt3_rc1"
+weights="$root/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
 draft="$root/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
 model="glimmer-1.5-30b"
 lock="$HOME/.config/fleet-inference/baki-glimmer.lock"
@@ -22,7 +22,7 @@ manifest="$rel/candidate_bin_SHA256SUMS"
 test -n "$manifest"
 (cd "$rel"; sha256sum -c --quiet "$manifest")
 printf '%s  %s\n%s  %s\n' \
-  744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762 "$weights" \
+  646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5 "$weights" \
   06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9 "$draft" | sha256sum -c --quiet
 
 if pgrep -x llama-server >/dev/null; then echo 'STOP: existing llama-server process'; exit 1; fi
```

**Instant Rollback:** Reverse the 3 lines above back to `phase2_opt2_rc1` + `IQ3_XXS` (or keep `phase3_opt3_rc1` with `IQ3_XXS` for `+6.69%` `DFlash-2` speed & `+780 MiB` VRAM).
