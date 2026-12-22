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

## Phase 2 Candidates (Future, After Operator Cutover Decision)
- Full `SWE-bench` / `LCB v6` / `BFCL` evaluation comparing `glimmer15-opt1` (`IQ3_XXS`) vs optional `IQ3_S` backbone.
- Operator-approved `llama-swap` cutover on `<BAKI_HOST>:8000` (proposed diff in `handoff/PHASE1_REPORT.md`).
- Optional `DFlash-2` FFN quant (`Q4_K_M -> IQ4_NL`), sibling dense `MMVQ` (`STRATA 0059`), and `0035`-style decode-priority interleaving if `< 200 ms` strict worst-case ITL ceiling is desired.
