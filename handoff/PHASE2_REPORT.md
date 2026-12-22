# Phase 2 Certification Report — `glimmer15-opt2-rc1` (`Muse-Glimmer-1.5-30B-GSQ-RCO` on BAKI RX 9070 HIP)

**Date:** 2026-12-22  
**Campaign Repo:** `anpao47/glimmer15-baki-opt` (`main`, tag **`glimmer15-opt2-rc1`**)  
**Target Host (`BAKI`):** `AMD Radeon RX 9070` (`gfx1201`, `16,304 MiB` GDDR6, `ROCm 10.3.0a20261126`), Ryzen 7 7800X3D  
**`llama.cpp` Base / HEAD:** `471dec17aa` → **`0743da2`** (branch `glimmer15-opt2`, **20 patches** `0001..0020`, `git am`-verified byte-identical)  
**Staged Release:** `releases/phase2_opt2_rc1/` (`llama-server` SHA `2bb4fd6f...`, `libggml-hip.so.1.3.0` SHA `f6896717...`)  
**Live Serving Status:** Immutable `releases/phase1_opt1_rc1/` remains live on `llama-swap :8000` until operator approves the unapplied promotion diff in §6.

---

## 1. Executive Summary (`2×64K`, `q8_0/q8_0`, `IQ3_XXS`, Unsloth `dflash-Q4_K_M.gguf`)

All **5 certification gates PASS**.

| Metric | Stock Phase 0 HIP (`build-hip/`) | Phase 1 (`glimmer15-opt1-rc1`) | **Phase 2 (`glimmer15-opt2-rc1`)** | vs Stock HIP | vs Phase 1 |
|---|---:|---:|---:|---:|---:|
| Raw `llama-bench` `d=0` `tg128` | `35.40 tok/s` | `40.32 tok/s` | **`41.44 tok/s`** *(beats VK1 `41.17`!)* | **`+17.06%`** | **`+2.76%`** |
| Raw `llama-bench` `d=8K` / `49K` `tg128` | `34.62` / `33.16` | `39.34` / `37.50` | **`40.42` / `38.48 tok/s`** | **`+16.76%` / `+16.07%`** | **`+2.74%` / `+2.64%`** |
| Raw `llama-bench` `d=0` `p16` | `286.60 tok/s` | `329.93 tok/s` | **`425.48 tok/s`** | **`+48.46%`** | **`+28.96%`** |
| Raw `llama-bench` `d=0` `p32` | `458.03 tok/s` | `478.01 tok/s` | **`570.20 tok/s`** | **`+24.49%`** | **`+19.29%`** |
| Raw `llama-bench` `d=0` `p512` / `p2048` | `1,189.20` / `1,178.52` | `1,223.37` / `1,206.87` | **`1,248.75` / `1,232.10 tok/s`** | **`+5.01%` / `+4.55%`** | **`+2.07%` / `+2.09%`** |
| **`DFlash-2` 5-Workload Mean (`n_max=15`)** | `93.00 tok/s` | `111.93 tok/s` | **`133.10 tok/s`** | **`+43.13%`** | **`+18.92%`** |
| `code_gen` / `code_edit` | `48.33` / `98.75` | `64.41` / `95.34` | **`66.91` / `128.42 tok/s`** | `+38.4%` / `+30.0%` | `+3.9%` / **`+34.7%`** |
| `reason_low` / `reason_med` | `73.73` / `70.16` | `105.75` / `82.22` | **`123.10` / `91.03 tok/s`** | **`+67.0%`** / `+29.8%` | `+16.4%` / `+10.7%` |
| `json_structured` | `174.00 tok/s` | `211.91 tok/s` | **`256.06 tok/s`** | **`+47.17%`** | **`+20.84%`** |
| `2×64K` `q8_0/q8_0` Loaded / Free VRAM | `13,762.8` / `2,541.2` | `13,592.4` / `2,711.6` | **`13,434.8` / `2,869.2 MiB`** *(min `2,708.9`)* | **`+328.0 MiB` free** | **`+157.6 MiB` free** |
| `16K` / `48K` / `56K 3-depth` Needle | `3/3 (103.95 tg)` | `3/3 (120.55 tg)` | **`3/3 (143.91 tg)`** (`1,040.8 pp`) | **`+38.4%` tg** | **`+19.4%` tg** |
| `dual_16k` Concurrent `sum_tg` | `61.48 tok/s` | `93.88 tok/s` | **`129.20 tok/s`** (`3/3` passkeys) | **`+110.1%`** | **`+37.6%`** |
| Slot-1 ITL Freeze (16K prefill stall) | `1,919.71 ms` | `304.37 ms` (`151.4` p95) | **`151.2 ms` max (`139.1 ms` p95)** | **`-92.1%` (`12.7×`)** | **`-50.3%` (`2.0×`)** |
| `rocprofv3` (`DFlash-2 n=96`) Total GPU | — | `1,051.35 ms` (`34,440`) | **`887.65 ms` (`32,131` calls)** | — | **`-15.6%` GPU ms** |
| 36-Item Quality Gate (`12/12/12`) | — | — | **`35/36` (`161.79 tok/s`, `0.0 MiB` swap)** *(vs Inkling2 V21 `36/36 @ 148.58`)* | — | **`+8.9%` faster than Inkling2** |
| Guarded Soak Stability | — | `30m / 72 cyc / 0 err` | **`60m / 172 cyc / 0 err / 401/401 passkeys / -3.70 MiB VRAM drift`** | — | **2× duration, `0.0 MiB` swap** |

---

## 2. Track-by-Track Engineering Summary

### Track 2A — RDNA 4 `WMMA J=16` & `J=32` Spill Fixes (`0014`, `0015`)
- Extended `mul_mat_q_few_wmma` (Wave32 `v_wmma_i32_16x16x16_iu8`) to `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `Q2_K`, `Q3_K`, and `IQ4_XS` (`20/20` kernels `0` spills / `0 B` private).
- Eliminated all pre-existing RDNA 4 `J=32` `MMQ` VGPR spills (`k01_unroll`) and added `Q2_K J=96..128` prefill configs.
- Result: `p16 +13.4%`, `p32 +19.4%`, `DFlash-2` mean `112.10 → 127.39 tok/s (+13.65%)`, `rocprofv3` `1,051.35 → 976.68 ms`.

### Track 2B — Fused Dense `FFN` SwiGLU & Mixed `MMVQ` (`0016`, `0017`, `0018`)
- Extended `mul_mat_q_few_wmma` to the remaining 6 Glimmer types (`IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `Q2_0`, `Q8_0`) plus HIP-Graph-safe 4-slot `mmq_few_q8_1_cache`.
- Fused all **28 exact `(up, gate)` Glimmer FFN pairs** (covering **52/52 layers**) into `mul_mat_q_few_wmma_swiglu` (splitting `sum_up`/`sum_gate` sequential loops eliminated all `Q2_K` spills).
- Added `mul_mat_vec_q_mixed_swiglu` (`108` kernels, `n=1,2,7,8`) and `mul_mat_vec_q_pair` (`Q8_0`, `4` kernels).
- Result: Raw `d=0 tg128` surpassed stock Vulkan1 (`40.41 → 41.49` vs VK1 `41.17`), `p16` reached `420.30 tok/s (+25.1%)`, `DFlash-2` mean hit `133.03 tok/s (+18.71%)`, `rocprofv3` dropped to `915.28 ms`.

### Track 2C — `DFlash-2` `(Q4_K, Q4_K)` SwiGLU & `min_ncols=5` (`0019`)
- Added `(Q4_K, Q4_K)` to `mul_mat_q_few_wmma_swiglu` (`vgpr=160, 0 spills`, fired **75× / `21.23 ms`** in live profile), ordered `wmma_swiglu` before `mmvq_mixed_swiglu` in `fusion.cu`, and tuned RDNA 4 `min_ncols = 5` (`p=6: +19.1%`, `p=7: +32.1%`, `p=8: 155.0 → 221.1 tok/s +42.6%`).
- `rocprofv3` dropped to **`887.65 ms` (`32,131` calls)** (`-15.6%` vs Phase 1).
- **Reverted (cleanly rejected on empirical ABBA):**
  - `LLAMA_DFLASH_VOCAB_MAP` shortlist: `48K=114.49`, `64K=121.45`, `96K=127.22` vs `off=134.04 tok/s` (`output.weight` draft share is only `~1.8%`, so even tiny acceptance loss loses net speed).
  - `--spec-dflash-adaptive` (`{7,11,15}`): `131.99` vs `134.04 tok/s` (WMMA `p=5..16` is nearly flat at `34.9..37.6 ms/step`, so truncating streaks hurts).
  - `DFlash-2` FFN `Q4_K → IQ4_NL`: `122.71` vs `134.04 tok/s` (identical byte size `71.30 MiB/tensor`, loses fused `(Q4_K, Q4_K)` SwiGLU).
  - `--spec-draft-p-min` (`0.05/0.10/0.15`): neutral (`133.47..134.23 tok/s`).

### Track 2D — Draft-Time-Aware ITL, Swap Hygiene & `IQ3_S` Quality A/B (`0020`)
- **ITL Scheduler (`0020`):** Added draft-time subtraction (`ewma_draft_ms`), `--prefill-itl-decode-prio`, `--prefill-itl-draft-cap`, and lowered `ewma_prefill_tok_s` minimum chunk update threshold `128 → 32`.
  - `dual_16k` winner (`--prefill-itl-target-ms 140 --prefill-itl-min-chunk 64 --prefill-itl-decode-prio 1`): `sum_tg = 129.57` (cert **`129.20`**), Slot-1 `tg = 30.73`, **`itl_max = 151.2 ms / p95 = 139.1 ms`**, `S2 pp = 547.0 tok/s`, `3/3` passkeys, `2,664.5 MiB` free min.
  - Ultra-low-latency option (`--prefill-itl-target-ms 110 --prefill-itl-min-chunk 64 --prefill-itl-decode-prio 1 --prefill-itl-draft-cap 5`): `S1 itl_max = 129.9 ms / p95 = 128.5 ms` (`sum_tg = 125.97`).
- **Host Swap Hygiene (`runs/phase2/track2d/swap_hygiene_summary.json`):** BAKI enforces `RLIMIT_MEMLOCK = 8,192 KiB` (soft/hard) and `vm.swappiness = 60`, so unprivileged `--load-mode mlock` / `mmap+mlock` warn `Cannot allocate memory`. `--load-mode none` avoids mmap pageouts (`proc_rss_max = 3.7 GiB` vs `12.6 GiB`, `load = 3.57 s` vs `2.83 s`). To enable true `--load-mode mmap+mlock` under live serving, grant `LimitMEMLOCK=infinity` on the `llama-swap` systemd unit (and/or `vm.swappiness=10`) with operator approval.
- **36-Item Quality Gate (`IQ3_XXS` vs `IQ3_S` vs `inkling-2-mini V21`):**

| Model | Context / KV | Orig 18 | **Full 36** | Coding (12) | Reasoning (12) | Tool Call (12) | Mean Speed | Min Free VRAM | Swap Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`glimmer15-opt2 IQ3_XXS`** *(promoted)* | `2×64K q8_0/q8_0` | `17/18` | **`35/36`** | `11/12` @ `175.4` | **`12/12`** @ `102.8` | **`12/12`** @ `207.2` | **`161.79 tok/s`** | **`2,700.8 MiB`** | **`0.0 MiB`** |
| `glimmer15-opt2 IQ3_S` *(optional)* | `2×64K q8_0/q8_0` | `17/18` | `35/36` | **`12/12`** @ `179.0` | `11/12` @ `105.6` | **`12/12`** @ `226.3` | `170.30 tok/s` | `1,919.0 MiB` | `+0.6 MiB` |
| `inkling-2-mini V21` | `1×64K f16/f16` | `18/18` | **`36/36`** | `12/12` @ `146.1` | `12/12` @ `135.3` | `12/12` @ `164.3` | `148.58 tok/s` | `1,575.8 MiB` | `+68.3 MiB` |

- **Why `IQ3_XXS` remains the primary release target:** Ties `IQ3_S` on both `18`-item (`17/18`) and `36`-item (`35/36`), delivers **`+52%` faster `dual_16k sum_tg`** (`129.57` vs `85.13` because `IQ3_S` has `15/26` FFN pairs = `19/52` layers missing from `MMQ_FEW_WMMA_SWIGLU_PAIRS`), retains **`+780 MiB` more free VRAM**, loads faster (`2.77 s` vs `3.88 s`), and hits `0.0 MiB` swap delta.

---

## 3. `rocprofv3` Kernel Budget Progression (`DFlash-2 n=96`)

| Stage | Total GPU ms | Calls | Δ vs Phase 1 |
|---|---:|---:|---:|
| Phase 1 (`glimmer15-opt1-rc1`) | `1,051.35 ms` | `34,440` | baseline |
| Track 2A (`WMMA J=16` top 6 + `J=32` spill fix) | `976.68 ms` | `35,840` | `-7.10%` |
| Track 2B (`WMMA` 12 types + 28 FFN SwiGLU + `MMVQ` SwiGLU) | `915.28 ms` | `32,175` | `-12.94%` |
| **Track 2C (`Q4_K` SwiGLU + `min_ncols=5`)** | **`887.65 ms`** | **`32,131`** | **`-15.57%`** |

---

## 4. 5-Gate Certification Summary (`releases/phase2_opt2_rc1/`)

1. **Gate 1 — AMDHSA ELF Audit (`runs/phase2/cert/gate1_elf_audit.json`):** **PASS** — `164` embedded ELFs, `7,234` total kernels, **`444` audited new/modified kernels** (`wmma_single 32`, `wmma_swiglu 29`, `mmvq_mixed_swiglu 108`, `mmvq_pair 4`, `mmq_j16 100`, `mmq_j32 100`, `top_k 7`, `set_rows 42`, `fwht 22`), **`0` VGPR spills / `0` non-zero private segments** (`max_vgpr=256`).
2. **Gate 2 — Correctness (`runs/phase2/cert/gate2_correctness.json`):** **PASS** — `MUL_MAT 3,174/3,174`, `MUL_MAT_ID 1,761/1,761`, `TOP_K 534/534`, `SET_ROWS 212/212`, `RMS_NORM 121/121`, `SWIGLU 36/36`, `test-chat PASS`, `baki-glimmer-budget 7/7 PASS`.
3. **Gate 3 — Symmetric 6-Way ABBAs & Memory:** **PASS** — see §1 table (`5/5` bit-exact self-parity `o1 == o2`, `2,869.2 MiB` free loaded / `2,664.5–2,708.9 MiB` min, `37.1 MiB` GTT max, `0.0 MiB` swap delta, `56K 3/3` needles, `dual_16k 3/3` passkeys, `151.2 ms` max ITL).
4. **Gate 4 — 60-Minute Guarded Soak (`runs/phase2/cert/gate4_soak_60m.json`):** **PASS** — `3,616.31 s` (`172` cycles, `3,619` samples), **`0` errors**, **`abort_reason = None`**, **`401/401` passkeys (`100%`)**, VRAM drift **`-3.70 MiB`** (`2,639.38 → 2,635.68 MiB`), `swap_delta = 0.0 MiB`, junction max **`86.0°C`**, mean power `216.0 W`, throughput drift `code_edit -0.43%`, `json -0.32%`, `reason -1.95%`, **`dual_sum_tg -0.18%`** (`158.08 → 157.80 tok/s`).
   - *Parity note:* `c01` cold prefill matched Gate 3 bit-for-bit (`code_edit df533a076249afad`, `json 8fa3f935a42137fd`). Warm KV-cache reuse (`c02..c172`, `prompt_n=5`) shifts greedy tie-breaks once relative to cold prefill (`code_edit 7d82e6c33b9bc8ed`, `json 5a969781d88e4f28`) and was independently verified **3/3 bit-exact self-deterministic** (same cold-vs-warm mechanism as Phase 1's soak).
5. **Gate 5 — Patch Export & Release Hygiene:** **PASS** — `patches/0001..0020.patch` replayed cleanly via `git am` onto `471dec17aa` with empty `git diff 0743da2`.

---

## 5. Immutable Live Assets & BAKI Idle Check

- `/home/<user>/.config/llama-swap/config.yaml`: untouched (`2026-12-22 13:51:16`)
- `/home/<user>/.local/bin/run-fleet-glimmer`: untouched (`2026-12-22 13:51:43`)
- `/home/<user>/.local/bin/run-fleet-inkling`: untouched (`2026-12-14 12:30:11`)
- `releases/phase1_opt1_rc1/`: `sha256sum -c --quiet candidate_bin_SHA256SUMS` **OK**
- BAKI GPU post-certification: **`suspended`, `57.14 MiB` used / `16,246.86 MiB` free**, `14.78 MiB` GTT

---

## 6. Proposed Promotion Diff (UNAPPLIED — Awaiting Operator Approval)

```diff
--- a/scripts/run-fleet-glimmer
+++ b/scripts/run-fleet-glimmer
@@ -5,7 +5,7 @@ umask 077
 PORT="${PORT:?PORT must be provided by llama-swap}"
 root="$HOME/.gemini/antigravity/scratch/glimmer15-baki-opt"
 rocm_lib="$HOME/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/lib"
-rel="$root/releases/phase1_opt1_rc1"
+rel="$root/releases/phase2_opt2_rc1"
 weights="$root/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
 draft="$root/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
 model="glimmer-1.5-30b"
@@ -50,7 +50,8 @@ trap 'exit 0' TERM INT
   --model-draft "$draft" -ngld 99 --spec-type draft-dflash \
   --spec-draft-device ROCm0 --spec-draft-n-max 15 \
   --spec-draft-batch-slots 1 --spec-draft-batch-n 7 \
-  --prefill-itl-target-ms 110 --prefill-itl-min-chunk 64 9>&- &
+  --prefill-itl-target-ms 140 --prefill-itl-min-chunk 64 \
+  --prefill-itl-decode-prio 1 9>&- &
 p=$!
```

*Optional systemd swap-hygiene addition (requires operator approval):* set `LimitMEMLOCK=infinity` on the `llama-swap` unit and add `--load-mode mmap+mlock`, or set `vm.swappiness=10` host-wide.
