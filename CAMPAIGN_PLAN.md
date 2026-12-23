# Campaign Plan — Muse-Glimmer-1.5-30B-GSQ-RCO on BAKI (RX 9070 16 GiB)

## Hard Safety Invariants
1. Live `inkling-2-mini` assets (`~/.config/llama-swap/config.yaml`, `~/.local/bin/run-fleet-inkling`, `inkling2-baki-starter-kit`, `~/.local/share/baki-inkling2`) remain untouched until an explicit cutover decision.
2. Only read-only reuse `toolchain/cmake` and `toolchain/rocm-10.3.0a20261126` from `inkling2-baki-starter-kit`.
3. Every GPU run uses `127.0.0.1:8092`, enforces `card1` idle preflight (`< 200 MiB` VRAM used, no `llama-server`), aborts on junction temp `>= 98°C` or free VRAM `< 512 MiB`, and verifies clean idle recovery (`~57 MiB` VRAM, `suspended`).

## 5-Gate Promotion Criteria — Phase 1 (`glimmer15-opt1-rc1`) ALL PASS
1. **Numerical Parity & Coherence (PASS):** `test-chat` PASS, `test-backend-ops -b ROCm0` 100% PASS (`MUL_MAT 3,174/3,174`, `MUL_MAT_ID 1,761/1,761`, `TOP_K 534/534`, `SET_ROWS 212/212`, `RMS_NORM 121/121`), `5/5` bit-exact self-parity across Gate 3 ABBAs, `72/72` exact `json_structured` soak parity.
2. **Kernel & Compiler Audit (PASS):** `476` audited new/modified `gfx1201` kernels (`164` embedded AMDGPU ELFs), `0` real spills / `0 B` private (`max_vgpr=219`).
3. **Memory & Power Envelope (PASS):** **`2,711.6 MiB` free VRAM** at `2×64K` (`q8_0/q8_0`, `+170.4 MiB` vs stock), `37.1 MiB` GTT, `0.0 MiB` swap delta across Gate 3 `opt1` ABBA & footprint, `85°C` max junction during 30-min soak.
4. **Concurrency & Quality (PASS):** Raw `tg128 +13.93%`, `DFlash-2` mean **`+20.36%`** (`92.98 → 111.91 tok/s`), `dual_16k sum_tg +52.7%` (`61.48 → 93.88`), Slot-1 ITL freeze **`-84.1%`** (`1,919.7 → 304.4 ms` max, `151.4 ms` p95), `56K 3/3` needles (`120.55 tok/s`), `16/18` corrected quality screen vs `inkling-2-mini V21` (`18/18`).
5. **Stability Soak (PASS):** `1,824.2 s` (`72` cycles) guarded mixed-concurrency soak: `0` errors, `168/168` passkeys (`24/24` `24K` needles), VRAM drift `-2.19 MiB`, throughput drift `-0.51%..-0.48%` (`+0.29%` dual), clean idle return (`57.14 MiB / suspended`).

## Phase 0 — Empirical Baseline (COMPLETE — see `handoff/PHASE0_REPORT.md`)
- Primary backend decided: **ROCm HIP (`gfx1201`, `GGML_HIP_GRAPHS=ON`)**.

## Phase 1 — `glimmer15-opt1-rc1` (COMPLETE — see `handoff/PHASE1_REPORT.md`)
- **Track 1A (COMPLETE — `0001..0004`):** `ggml_hip_neg4_pos` / `sign4_bit2` / `Q3_K` perm, direct exact `IQ1_M` `MMQ` (`+404 MiB` free VRAM, `hipBLAS -99.43%`), RDNA 4 `J=16` `(64,6,32,16)` (`0` spill), `MMVQ` `nwarps=2/4` & `rpb=2`.
- **Track 1B (COMPLETE — `0005..0008`):** Promoted Unsloth INT4-QAT `dflash-Q4_K_M.gguf` (`+5.62%`, `5/5` parity), `BAKI V15` block-radix `top_k` (`-53.4%`), opt-in vocab-shortlist `lm_head` (`default=0`), prompt-lookup (`min=16`) + batch-aware `n_max` cap (`batch-slots=1, batch-n=7`).
- **Track 1C (COMPLETE — `0009..0011`):** HIP-Graph-safe 4-slot `MMQ` `src1_q8_1` cache (`quantize_mmq_q8_1 -47.2%` calls), `BAKI V20` standalone `FWHT(64/128)+SET_ROWS` + ISWA adjacency (`k_set_rows_quant 2,184 → 0`).
- **Track 1D (COMPLETE — `0012..0013`):** Busy-aware dynamic prefill ITL cap (`110/64`), `dual_16k` passkey harness, `plugins/baki-glimmer-budget/` (`7/7` tests), 18-item paired quality screen vs `inkling-2-mini V21`.
- **Track 1E (COMPLETE):** All 5 gates passed, 13 patches exported & `git am`-verified byte-identical, `MANIFEST.json` + `PHASE1_REPORT.md` + proposed (unapplied) `llama-swap` cutover diff, tagged `glimmer15-opt1-rc1`.

## Live Cutover (2026-12-22 — COMPLETE)
- **`glimmer-1.5-30b`** is live on `llama-swap` (`<BAKI_HOST>:8000`, `ttl: 600`) alongside intact **`inkling-2-mini`** (`~/.config/llama-swap/config.yaml.bak.20261222` backup preserved).
- Immutable binary snapshot: `releases/phase1_opt1_rc1/` (`candidate_bin_SHA256SUMS`-verified by `/home/<user>/.local/bin/run-fleet-glimmer`).
- Hermes middleware installed at `~/.hermes/plugins/baki-glimmer-budget/`.

## Phase 2 — `glimmer15-opt2-rc1` (COMPLETE — see `handoff/PHASE2_REPORT.md`)
- **Track 2A (COMPLETE — `0014..0015`):** Extended `mul_mat_q_few_wmma` (`v_wmma_i32_16x16x16_iu8`) to `IQ3_S/IQ3_XXS/IQ2_S/Q2_K/Q3_K/IQ4_XS` (`0` spills); fixed all RDNA 4 `J=32` `MMQ` spills (`k01_unroll`); `p16 +13.4%`, `p32 +19.4%`, `DFlash-2 112.10 → 127.39 tok/s`.
- **Track 2B (COMPLETE — `0016..0018`):** Extended `mul_mat_q_few_wmma` to remaining 6 types + HIP-Graph-safe `mmq_few_q8_1_cache`; fused all 28 Glimmer FFN pairs (52/52 layers) in `mul_mat_q_few_wmma_swiglu`; added `mul_mat_vec_q_mixed_swiglu` (`108` kernels) + `mul_mat_vec_q_pair` (`Q8_0`); raw `d=0 tg128` beat stock VK1 (`41.17`), `DFlash-2 → 133.03 tok/s`.
- **Track 2C (COMPLETE — `0019`):** Fused `DFlash-2` `(Q4_K, Q4_K)` WMMA SwiGLU (`vgpr=160, 0 spills`, 75 calls/`21.23 ms`) + lowered RDNA 4 `min_ncols=5` (`p=8 +42.6%`). Reverted empirically regressive/neutral ablations (`LLAMA_DFLASH_VOCAB_MAP`, `--spec-dflash-adaptive`, `DFlash-2 FFN IQ4_NL`). `rocprofv3`: `1,051.35 → 887.65 ms (-15.57%)`.
- **Track 2D (COMPLETE — `0020`):** Draft-time-aware ITL budget + `--prefill-itl-decode-prio 1` (`140/64/prio=1`: `dual_16k sum_tg 129.20`, Slot-1 `itl_max 151.2 ms / p95 139.1 ms`, `3/3` passkeys). Documented swap hygiene (`RLIMIT_MEMLOCK=8 MiB`, `vm.swappiness=60`). Evaluated `IQ3_S` vs `IQ3_XXS` vs `inkling-2-mini V21` on 36-item gate (`IQ3_XXS 35/36 @ 161.79`, `IQ3_S 35/36 @ 170.30` w/ `19/52` unfused FFN pairs & `-780 MiB` VRAM, `Inkling2 36/36 @ 148.58`); retained `IQ3_XXS` as primary release target.
- **Track 2E (COMPLETE — PROMOTED LIVE):** All 5 gates PASS — ELF `444/444` audited / `0` spills / `0` private, `test-backend-ops` 100% + `test-chat` + `7/7` middleware, symmetric 6-way ABBAs (`tg128 41.44`, `DFlash-2 133.10`, `2,869.2 MiB` free loaded, `56K 3/3`), 60-min guarded soak (`172` cycles, `0` errors, `401/401` passkeys, `-3.70 MiB` VRAM drift, `0.0 MiB` swap delta, `86°C` max), 20 patches `0001..0020` `git am`-verified byte-identical. **`releases/phase2_opt2_rc1/` is live on `llama-swap :8000`** (`vm.swappiness=10` & `LimitMEMLOCK=infinity` applied on BAKI); `releases/phase1_opt1_rc1/` preserved as immutable rollback.

## Phase 3 — `glimmer15-opt3-rc1` (COMPLETE & LIVE — see `handoff/PHASE3_REPORT.md`)
- **Primary Target:** **`GSQ-RCO IQ3_S`**, promoted live to `llama-swap :8000` at **`3×64K` (`-np 3 -c 196608 -ctk q8_0 -ctv q8_0`, `mmap+mlock`, `MLOCK_WARNINGS=0`)** after passing `triple_48k_stress` (`3/3` passkeys, `1,347.73 MiB` free min, `37.10 MiB` GTT, `83°C` max) and `dual_16k` at `3×64K` (`176.43 ms` ITL max, `139.89 ms` p95, `3/3` passkeys, `0.0 MiB` swap Δ). Live smoke: `math 138.3 tok/s`, `tool_call 234.8 tok/s`, `1,342.99 MiB` free VRAM.
- **Track 3A (COMPLETE — `0021`):** Added 14 compatible `IQ3_S` `(up, gate)` SwiGLU pairs (`33/52 → 51/52` fused layers, `0` spills); `p32 +20.75%`, `dflash_sweep 132.76 → 133.62`, `dual_16k sum_tg 84.14`.
- **Track 3B (COMPLETE — `0022..0025`):** Vectorized `IQ3_S/IQ3_XXS` WMMA loads, `NWARPS=8`, `Q2_K dp4a+shfl`, and sibling `wmma_qkv`/`wmma_pair` fusion (`IQ3_S 132.92 → 138.60`, `IQ3_XXS 133.48 → 142.87`).
- **Track 3C (COMPLETE — `0026..0031`):** Consecutive `QKV` emit in `muse-glimmer.cpp` (live `wmma_qkv` `867×`), hoisted `dA` loads, `Q3_K` `Q8_0` SRAM layout at `J>=80`, `nw_j` warp split with `nthreads=512` strictly on `Q3_K/Q2_K J=128` (`Q3_K -16.35%`, `Q2_K -8.77%`, `p512/p2048 +2.8..4.3%`). Verified `MMQ` beats `dequant+hipBLAS` across all batch sizes (`-15%..-62%`).
- **Track 3D (COMPLETE — NO-GO / DEFERRED):** Backward DP scored `+0.26%` (`< 1.5%`, reverted). 2-branch tree verify deferred to Phase 4A (`--kv-unified`).
- **Track 3E (COMPLETE):** `quality36 @ 3072` **`36/36 @ 181.31`**, `quality60` **`IQ3_S 59/60 @ 177.48`** vs `inkling-2-mini V21 56/60 @ 147.80` vs `IQ3_XXS 55/60 @ 166.52`, `longctx 16K/48K/56K 3/3`, `multihop_qa 3/3`, `dual_48k` PASS (`1,892.11 MiB` free min, `37.09 MiB` GTT, `0.0 MiB` swap Δ). Also evaluated `Magnitude QAD IQ3_XXS` (`11.29 GB`, `52/52` fused FFN): **`58/60 @ 173.20`**, `p16 472.05`, `DFlash-2 142.45`, `longctx 3/3`, `2,112 MiB` free min (`runs/phase3/mag_qad_eval/`); retained `GSQ-RCO IQ3_S` as primary live target (`59/60`, `BF16` embeddings).
- **Track 3F (COMPLETE — ALL 5 GATES PASS & LIVE):** Staged `releases/phase3_opt3_rc1/` (`11/11 OK`), Gate 1 `580/580` / `0` spills, Gate 2 100% backend-ops + `test-chat` + `7/7` budget tests, Gate 3 ABBAs (`IQ3_XXS +6.69%` `DFlash-2` / `+6.51%` `dual_16k`), Gate 4 60-min `IQ3_S` soak (`163` cycles, `0` errors, `380/380` passkeys, `-3.71 MiB` VRAM drift, `86.0°C` max), Gate 5 `patches/0001..0031.patch` exact tree match (`1f62b9398e8ca9c7479756d41a1c3a2170bd7e0f`). Tagged **`glimmer15-opt3-rc1`**.

## Phase 4 — `glimmer15-opt4` (Handoff Ready — see `handoff/phase4-hip-opt4-handoff/`)
- **Track 4B (Quick Diagnostic):** Profile & close `IQ3_S` concurrent `dual_16k` gap (`85.8` at `2×64K` / `78.8` at `3×64K` vs `159.0` soak & `137.6` `IQ3_XXS`) via per-slot accept/batch histogram, `rocprofv3`, and `--spec-draft-batch-slots`/`batch-n`/ITL sweep.
- **Track 4A (`--kv-unified` + 2-Branch Tree):** Enable & validate `--kv-unified` (`auto_fkvr=true` + ISWA + `DFlash-2`, `96K`–`112K` burst needle), then implement 2-branch speculative tree verify (`<= 15` draft nodes) from `DFlash-2` top-`k=16` lattice.
- **Track 4C (Certification):** 5-gate certification (incl. 60-min guarded soak + `IQ3_XXS` regression ABBA), patch export, `MANIFEST.json`, `PHASE4_REPORT.md`, tag `glimmer15-opt4-rc1`, and unapplied promotion diff.
