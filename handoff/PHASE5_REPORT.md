# Phase 5 Report — `glimmer15-opt5-rc1` (Adaptive Fork Gate + Sampling Tree Verify)

**Certified:** 2026-12-23  
**Primary Target:** **`GSQ-RCO IQ3_S`** at **`3×64K` unified** (`-np 3 -c 196608 --kv-unified -ctk q8_0 -ctv q8_0`, `mmap+mlock`, `140/64/decode-prio=1`, `--reasoning-budget 3072`)  
**Fallback Target:** **`GSQ-RCO IQ3_XXS`** at **`2×64K` unified** (`-np 2 -c 131072 --kv-unified -ctk q8_0 -ctv q8_0`)  
**Host:** `BAKI` (`<BAKI_HOST>`) — Ryzen 7 7800X3D, `30 GiB` usable DDR5, **AMD Radeon RX 9070 (`gfx1201`, `16,304 MiB`, ROCm `10.3.0a20261126`)**  
**Upstream Base / Branch / Tree:** `llama.cpp` `471dec17aa` → branch `glimmer15-opt5` HEAD **`0162c99`** (tree **`1c28423499e592c1773bbf81750b2f181f1230c6`**, `patches/0001..0034.patch`)  
**Staged Release:** `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt/releases/phase5_opt5_rc1/` (`10/10 OK`, `llama-server` SHA `3f99a5dc…`, `libggml-hip.so.1.3.0` SHA `cf4c1601…`)  
**Live Serving:** **UNTOUCHED** (`releases/phase4_opt4_rc1/`, `10/10 OK`, idle at `57.14 MiB / suspended`)

---

## Executive Summary

Phase 5 delivers a **certified `+6.25%` net 5-workload speedup** on **`IQ3_S` `3×64K` unified** (`140.48 → 149.26 tok/s`) and **`+3.78%`** on **`IQ3_XXS` `2×64K` unified** (`147.01 → 152.58 tok/s`) vs immutable `releases/phase4_opt4_rc1/`, with **`5/5` bit-exact self-determinism**, **`58/60 (96.7%) @ 181.39 tok/s`** `quality60`, **`378/378` passkeys** across a **60-minute guarded soak (`162` cycles, `0` errors)**, and **all 5 certification gates PASS**.

| Track | Feature | Verdict | Headline Result |
|---|---|---|---|
| **5A** | Adaptive fork gate (`--spec-dflash-tree-ewma-cap 10.0`, `--spec-dflash-tree-min-p2`) | **GO (`e1af650`)** | `IQ3_S` `json_structured` `265.73 → 273.68` (`+2.99%`, `1` fork); `IQ3_XXS` `148.41 → 152.12` (`+2.50%`, `json +7.34%`) |
| **5B** | 2-branch tree verify for `temp > 0` (`--spec-dflash-tree-sampling 1`, match + exact residual rejection) | **GO (`0162c99`)** | `IQ3_S` `A-B-B-A` **`140.48 → 149.26 (+6.25%)`**; `reason_low +5.48%`, `reason_med +32.90%`; `10`-trial paired-seed **`+6.39%`** (`gm_075`) / **`+7.85%`** (`pr_075`); cold-cache `exact=True` on all 4 modes |
| **5C** | RDNA 4 `fattn-tile` / `fattn-mma-f16` `kv_rows` (`auto_fkvr=true`) | **NO-GO (reverted)** | `5C-1` saved `-88.42 MiB` target compute buffer (`+41.23 MiB` peak) but regressed `dual_16k` (`-11.8%`) & `112K` prefill (`-42%`); `5C-2` restored speed (`125.01` dual, `914.5/879.5 pp`) but F16 scratch erased 100% of VRAM savings (`448.34` vs `446.01 MiB`) and worsened `(nc2=8,nc1=8)` spill |
| **5D** | 5-gate certification (`releases/phase5_opt5_rc1/`) | **ALL 5 PASS** | ELF `268/268` (`0` spills), backend-ops `10,565/10,565`, `test-chat` OK, `budget` `7/7`, `quality60` `58/60 @ 181.39`, 60-min soak `162` cyc / `0` err / `378/378` / `27,592` forks (`24.5%` `b1_wins`), `34` patches `git am`-verified exact |

---

## Track 5A — Adaptive Fork Gate (`0033`, `e1af650`)

**Problem:** Phase 4 `tree_075` forked ~5–6 times on high-acceptance `json_structured` (`~12.5` tok/step), truncating Branch 0 (`15 → 11`) and regressing `IQ3_S` (`-3.13%`) and `IQ3_XXS` (`-7.12%`).

**Change:** Added opt-in `--spec-dflash-tree-min-p2` (default `0.0`) and `--spec-dflash-tree-ewma-cap` (default `0.0`, per-slot EWMA `alpha = 0.25` reset in `begin()`).

### Focused `IQ3_S` `3×64K` Sweep

| Config | Mean (`tok/s`) | `code_gen` | `code_edit` | `reason_low` | `reason_med` | `json_structured` | `json` forks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 4 base | `140.06` | `111.20` | `99.50` | `138.20` | `86.11` | `265.30` | `~6` |
| `min_p2=0.10` | `138.23` | `100.86` | `95.51` | `139.73` | `86.88` | `268.15` | `6` |
| `min_p2=0.15` | `137.30` | `109.76` | `84.63` | `138.83` | `86.47` | `266.82` | `6` |
| `min_p2=0.20` | `138.01` | `116.06` | `82.85` | `138.44` | `86.17` | `266.54` | `5` |
| `min_p2=0.25` | `136.40` | `112.51` | `77.38` | `138.36` | `86.17` | `267.59` | `4` |
| `ewma_cap=6.0` | `138.94` | `109.99` | `85.62` | `138.44` | `86.16` | `274.51` | `0` |
| `ewma_cap=8.0` | `141.36` | `108.41` | `99.64` | `138.33` | `86.10` | `274.34` | `0` |
| `ewma_cap=9.0` | **`142.08`** | **`111.83`** | **`99.70`** | `138.46` | `86.19` | `274.24` | `1` |
| **`ewma_cap=10.0`** | **`141.94`** | **`111.60`** | **`99.61`** | `138.24` | `86.17` | **`274.10`** | **`1`** |
| `ewma_cap=11.0` | `140.64` | `111.54` | `99.62` | `138.42` | `86.18` | `267.44` | `4` |
| `ewma_cap=12.0` | `140.57` | `111.56` | `99.63` | `138.35` | `86.15` | `267.15` | `4` |

### Counterbalanced Track 5A `A-B-B-A` vs Immutable `phase4_opt4_rc1` (`ewma_cap=10.0`)

- **`IQ3_S` `3×64K` unified:** `140.18 → 141.71 tok/s` (**`+1.09%`**), `json_structured` `265.73 → 273.68` (**`+2.99%`**), `code_gen 111.39` (`-0.08%`), `code_edit 99.41` (`-0.08%`), **`5/5` self-det** (`A` vs `B` also `5/5`).
- **`IQ3_XXS` `2×64K` unified:** `148.41 → 152.12 tok/s` (**`+2.50%`** vs Phase 4, **`+0.98%`** above Phase 3 `150.64`), `json_structured` `253.55 → 272.15` (**`+7.34%`**), **`5/5` self-det**.

**Verdict:** **GO** — `ewma_cap=10.0` sits cleanly in the center of the `9–10` plateau and recovers `json_structured` on both quantizations.

---

## Track 5B — Sampling Tree Verify for `temp > 0` (`0034`, `0162c99`)

**Key Finding:** `--spec-draft-sampling` defaults to `greedy` (`params.probabilistic = false`), while `slot.use_spec_rejection()` checks `temp > 0.0f`. In Phase 4, `reason_low` and `reason_med` (`temp = 0.6`) ran greedy draft + lossless target-sample-and-match (`common_sampler_sample_and_accept_n`), yet `use_tree` was suppressed by `!spec_reject`.

**Change:** Added `--spec-dflash-tree-sampling` (default `1`) supporting both:
1. **Case A (default `greedy` draft, `spec_draft_q` empty):** Lossless target-sample-and-match tree verification (target samples from exact `p` independently of proposed branches).
2. **Case B (opt-in `--spec-draft-sampling probabilistic`):** Exact lossless residual rejection sampling helper `common_sampler_sample_and_accept_tree_rejection` (`p_res = norm(max(0, p - q))` at `m_fork`; if residual draw `t* == b1[0]`, continues rejection sampling along Branch 1 using `result_tree->tokens_q`).

### 10-Trial Paired-Seed Validation (`seed=1..10`, `temp=0.6`, `IQ3_S` `3×64K`)

| Mode | `reason_low` (`tok/s` / acc) | `reason_med` (`tok/s` / acc) | Combined Mean | Δ vs `gm_lin` | Forks / `b1_wins` | Cold `512`-tok `seed=42` det |
|---|---:|---:|---:|---:|---:|---|
| `gm_lin` (`ts=0`) | `135.49` (`33.3%`) | `105.83` (`25.2%`) | `120.66` | — | `0` / `0` | **`exact=True` (`1244`, `div=-1`)** |
| **`gm_075` (`ts=1`, default)** | **`143.93` (`43.0%`)** | **`112.81` (`34.4%`)** | **`128.37`** | **`+6.39%`** | `2,218` / `494` (`22.3%`) | **`exact=True` (`1261`, `div=-1`)** |
| **`pr_075` (`prob`, `ts=1`)** | **`147.12` (`42.3%`)** | **`113.15` (`33.5%`)** | **`130.14`** | **`+7.85%`** | `1,834` / `300` (`16.4%`) | **`exact=True` (`1258`, `div=-1`)** |

**Note:** All four modes (`gm_lin`, `gm_075`, `pr_lin`, `pr_075`) passed cold-cache (`cache_prompt: false`) 512-token fixed-seed determinism (`exact=True`, `div=-1`). Primary certified serving uses **`gm_075`** (zero extra draft-sampling overhead, highest `b1_wins` rate `22.3%`). Both Case A and Case B are kept cleanly.

**Verdict:** **GO** — `gm_075` lifts `reason_mean` `+15.97%` in `dflash_sweep` ABBA and `+6.39%` on 10-trial paired-seed `temp=0.6`, with `58/60 @ 181.74 tok/s` `quality60`.

---

## Track 5C — RDNA 4 `kv_rows` Attention Investigation (NO-GO, Reverted Cleanly)

Both stages passed **`4,900/4,900` `FLASH_ATTN_EXT` backend-ops** and enabled `Flash Attention over K/V rows enabled` on `gfx1201`:

| Metric (`IQ3_S`, `3×64K --kv-unified`) | Phase 4 (`kv_rows` off) | Stage `5C-1` (tile-only) | Stage `5C-2` (hybrid `MMA_F16` + tile) |
|---|---:|---:|---:|
| Target `ROCm0 compute buffer` | `446.01 MiB` | **`357.59 MiB` (`-88.42`)** | `448.34 MiB` (`+2.33`) |
| Draft `ROCm0 compute buffer` | `454.10 MiB` | `454.17 MiB` | `454.17 MiB` |
| `triple_48k` `vram_free_min` | `1,337.91 MiB` | **`1,379.14 MiB` (`+41.23`)** | `1,313.35 MiB` (`-24.56`) |
| `dual_16k` `sum_tg` / ITL max | `95.43` / `131.22 ms` | `84.18` / `166.77 ms` (`-11.8%`) | `125.01` / `130.09 ms` |
| `96K` / `112K` `pp_tps` | `922.12` / `894.04` | `~520` (`-42%`, canceled at 78%) | `914.50` / `879.53` |
| `burst_needle` `vram_free_min` | `1,340.35 MiB` | — | `1,319.01 MiB` (`-21.34`) |
| `(nc2=8, nc1=8)` ELF spill | `188 B / 51 vspill` | `0` GQA `q8_0` spills (`45/45`) | `340 B / 85 vspill` |

**Why NO-GO:** `5C-1` genuinely saves `-88.42 MiB` target compute buffer (and `+41.23 MiB` peak VRAM) because `fattn-tile` reads `q8_0/q8_0` in-place, but lacks WMMA throughput for `Q->ne[1] >= 16` prefill/verify. `5C-2` restores WMMA throughput, but `need_f16_K / need_f16_V` scratch buffers erase 100% of the VRAM win and worsen `(nc2=8, nc1=8)` spills. Reverted cleanly to `0162c99`; artifact recorded at [`runs/phase5/track5c/track5c_summary.json`](../runs/phase5/track5c/track5c_summary.json).

**Future Phase 6 Recommendation:** Implement an **in-place `q8_0/q8_0` WMMA `fattn-mma-f16` kernel** (eliminating `K_f16/V_f16` scratch) to capture both WMMA speed and the `-88 MiB` `kq_mask` saving.

---

## Track 5D — 5-Gate Certification (`glimmer15-opt5-rc1`)

### Gate 1 — Read-Only `.hip_fatbin` ELF Audit (`PASS`)
- Binary: `releases/phase5_opt5_rc1/bin/libggml-hip.so.1.3.0` (`164` embedded ELFs, `11,041` raw kernels, `0` `llvm-objcopy`).
- Audited: **`268/268` kernels, `0` spills, `0 B` private** (`wmma_single 32`, `wmma_swiglu 43`, `wmma_qkv 24`, `wmma_pair 2`, `mmvq_mixed_swiglu 163`, `mmvq_pair 4`).

### Gate 2 — Correctness Suite (`PASS`)
- `test-backend-ops -b ROCm0 -o MUL_MAT,MUL_MAT_ID,TOP_K,SET_ROWS,RMS_NORM,SWIGLU,FLASH_ATTN_EXT`: **`10,565 / 10,565`** (`2/2 backends OK`).
- `test-chat` (cwd=`llama.cpp`): **`All tests passed!`**.
- `test_baki_glimmer_budget.py`: **`7/7 OK`**.

### Gate 3 — Certified ABBAs, Stress, Burst Needles & `quality60` (`PASS`)

| Benchmark | Phase 4 (`phase4_opt4_rc1`) | **Phase 5 (`phase5_opt5_rc1`)** | Δ |
|---|---:|---:|---:|
| **`IQ3_S` `3×64K` `A-B-B-A` Mean** | `140.48 tok/s` | **`149.26 tok/s`** *(`5/5` self-det)* | **`+6.25%`** |
| ↳ `code_gen` / `code_edit` | `111.65` / `99.68` | **`111.69` / `99.69`** | `+0.04%` / `+0.01%` |
| ↳ `reason_low` / `reason_med` | `138.44` / `86.22` | **`146.03` / `114.59`** | **`+5.48%` / `+32.90%`** |
| ↳ `json_structured` | `266.40` | **`274.32`** | **`+2.97%`** |
| **`IQ3_XXS` `2×64K` `A-B-B-A` Mean** | `147.01 tok/s` | **`152.58 tok/s`** *(`5/5` self-det)* | **`+3.78%`** |
| ↳ `IQ3_XXS` `json_structured` | `250.61` | **`280.55`** | **`+11.95%`** |
| `IQ3_S` `dual_16k` `sum_tg` / ITL max (p95) | `95.43` / `131.22` (`113.16`) | **`111.10` / `143.12` (`112.25`)** | **`+16.4%` sum_tg** |
| `IQ3_XXS` `dual_16k` `sum_tg` / ITL max (p95) | `149.26` / `148.79` (`109.37`) | `143.63` / `157.05` (`106.10`) | `PASS` (`<= 180 ms`) |
| `IQ3_S` `triple_48k_stress` | `3/3`, `1,337.9 MiB` free | **`3/3`, `1,334.2 MiB` free, `37.1` GTT, `86.0°C`** | **`PASS`** |
| `IQ3_S` Burst Needles (`96K` / `112K`) | `6/6`, `922.1 / 894.0 pp` | **`6/6`, `921.1 / 892.9 pp`, `1,340.4 MiB` free** | **`PASS`** |
| `IQ3_S` `quality60` (`budget=3072`) | `58/60 @ 179.26 tok/s` | **`58/60 @ 181.39 tok/s`** *(`18/20/20`)* | **`+2.13 tok/s`** |

### Gate 4 — 60-Minute Guarded Soak (`IQ3_S` `3×64K` unified, `mmap+mlock`, `PASS`)
- **Duration / Cycles / Samples:** `3,614.96 s` / **`162` cycles** / `3,618` samples.
- **Reliability:** **`0` errors**, `abort_reason = null`, **`378/378` passkeys (`100%`)**, `c01` cold parity `True/True` (`321` warm-KV diffs).
- **Tree Activity:** **`27,592` forks / `6,771` `b1_wins` (`24.5%`)** *(vs Phase 4: `21,361` forks / `22.5%`)*.
- **Throughput Drift (first third → last third):** `code_edit` `94.92 → 95.39` (`+0.50%`), `json` `260.71 → 260.44` (`-0.10%`), `reason` `144.08 → 142.00` (`-1.44%`), `dual_sum_tg` `180.07 → 180.13` (`+0.03%`).
- **ITL Tail:** `dual_itl_max_ms` `median=99.75 ms`, `p95=148.39 ms`, **`max=175.63 ms`** *(vs Phase 4 `194.95 ms`)*.
- **Memory & Thermals:** `vram_free_min = 1,293.48 MiB` (`-10.41 MiB` drift), `gtt_max = 37.09 MiB`, `swap_delta = +5.66 MiB`, `junction_max = 86.0°C`.

### Gate 5 — Patch Export, Live Integrity & Idle Verification (`PASS`)
- Exported **`patches/0001..0034.patch`** from `471dec17aa..0162c99`.
- Clean temporary clone `git am` replay matched exact tree **`1c28423499e592c1773bbf81750b2f181f1230c6`** bit-for-bit.
- Immutable `releases/phase4_opt4_rc1/` verified **`10/10 OK`**; live `/home/<user>/.local/bin/run-fleet-glimmer` and `/home/<user>/.config/llama-swap/config.yaml` verified untouched.
- Post-soak BAKI GPU idle: **`57.14 MiB` / `suspended`**.

---

## UNAPPLIED Live Promotion Diff (`phase4_opt4_rc1` → `phase5_opt5_rc1`)

> [!IMPORTANT]
> This diff is **NOT APPLIED**. Live serving on `llama-swap :8000` remains on `releases/phase4_opt4_rc1/`.

```diff
--- a/scripts/run-fleet-glimmer
+++ b/scripts/run-fleet-glimmer
@@ -5,7 +5,7 @@
 PORT="${PORT:?PORT must be provided by llama-swap}"
 root="$HOME/.gemini/antigravity/scratch/glimmer15-baki-opt"
 rocm_lib="$HOME/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/lib"
-rel="$root/releases/phase4_opt4_rc1"
+rel="$root/releases/phase5_opt5_rc1"
 weights="$root/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
 draft="$root/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
 model="glimmer-1.5-30b"
@@ -52,6 +52,7 @@
   --spec-draft-batch-slots 1 --spec-draft-batch-n 7 \
   --spec-dflash-tree-p1 0.75 --spec-dflash-tree-branch-len 4 \
   --spec-dflash-tree-max-depth 4 \
+  --spec-dflash-tree-ewma-cap 10.0 --spec-dflash-tree-sampling 1 \
   --load-mode mmap+mlock \
   --prefill-itl-target-ms 140 --prefill-itl-min-chunk 64 \
   --prefill-itl-decode-prio 1 9>&- &
```

When promoting manually: back up `/home/<user>/.local/bin/run-fleet-glimmer` to `.bak.phase4`, apply the diff above, restart `fleet-inference.service` only when idle, and run a quick live smoke test (`math`, `tool_call`, `code_gen`, `MLOCK_WARNINGS=0`).
