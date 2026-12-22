# Campaign Plan — Muse-Glimmer-1.5-30B-GSQ-RCO on BAKI (RX 9070 16 GiB)

## Hard Safety Invariants
1. Live `inkling-2-mini` assets (`~/.config/llama-swap/config.yaml`, `~/.local/bin/run-fleet-inkling`, `inkling2-baki-starter-kit`, `~/.local/share/baki-inkling2`) remain untouched until an explicit cutover decision.
2. Only read-only reuse `toolchain/cmake` and `toolchain/rocm-10.3.0a20261126` from `inkling2-baki-starter-kit`.
3. Every GPU run uses `127.0.0.1:8092`, enforces `card1` idle preflight (`< 200 MiB` VRAM used, no `llama-server`), aborts on junction temp `>= 98°C` or free VRAM `< 512 MiB`, and verifies clean idle recovery (`~57 MiB` VRAM, `0.0 MiB` swap delta).

## 5-Gate Promotion Criteria (Phase 1+)
1. **Numerical Parity & Coherence:** `0` NaNs/garbled output; greedy cross-backend/baseline parity or `0.00000000` KLD for lossless fusions; full `test-chat` and backend op parity.
2. **Kernel & Compiler Audit:** `0 B` private/VGPR/SGPR spill on new/modified `gfx1201` HIP kernels; `100%` `test-backend-ops` pass on modified ops.
3. **Memory & Power Envelope:** `>= 1.5-2.0 GiB` free VRAM at `2x64K`, `0.0 MiB` swap delta, clean idle/D3cold behavior documented.
4. **Concurrency & Quality:** Measurable improvement in decode, prefill, or concurrent ITL latency without regressing coding/reasoning/tool-call accuracy.
5. **Stability Soak:** Zero errors, zero leaks, flat drift across sustained 30-60 minute guarded soak.

## Phase 0 — Empirical Baseline (COMPLETE — see `handoff/PHASE0_REPORT.md`)
- **Primary backend decided:** **ROCm HIP (`gfx1201`, `GGML_HIP_GRAPHS=ON`)** — `+20..+99%` faster with `DFlash-2`, `+66.6%` faster `dual_16k`, `2.84 s` load, `2,541 MiB` free VRAM at `2×64K` (`q8_0/q8_0`; even `f16/f16` fits with `1,678 MiB` free), zero `#35129` corruption, `3/3` exact needles at `50.1K`.
- **Vulkan1 fallback:** PR `#34121` verified `PR34121_CLEAN_APPLY` on `471dec17aa`.

## Phase 1+ — Ranked Optimization Backlog (Grounded in Phase 0 `rocprofv3`)
- **P1. Dense IQ Kernel Coverage (`gfx1201` HIP — ~45% of live `DFlash-2` time, ~56–60% of raw `tg`/`pp`):**
  - Port `STRATA` `ggml_hip_neg4_pos` (`7a675d9`/`3552eae`) to `MMQ` (tiles `16`, `80`, `128`) and `MMVQ` across `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`; audit `IQ1_M` direct path (`2.30%` FP16 dequant fallback) and `n=16` tile tuning.
- **P2. `DFlash-2` Speculative Acceleration (~11%+ of live time):**
  - Vocab-shortlisted `lm_head` (`STRATA 0062` `dflash-U2.1` / `qwen4 DVM3`) for `202,048` vocab (`output.weight` `IQ4_XS` = `3.40%` / `1.31 ms/call`).
  - Prompt-lookup fast path (`qwen4-opt14d/19b`) ahead of `DFlash-2` on exact `>= 12`-token coding/edit spans.
  - Fuse `build_dflash2_conv` (`src/models/dflash2.cpp`), port `BAKI V15` 2-stage block-radix `top_k`, audit `DFlash-2` FFN quant (`Q4_K` `4.67%` -> `IQ4_NL`/`Q3_K`), and test batch-aware `n_max` backoff (`qwen4-opt19a 0065`).
- **P3. Dense Per-Layer Activation Reuse & Dispatch Compression (`50,547` calls / 96 tok):**
  - 4-slot HIP-Graph-safe `src1_q8_1` activation cache (`STRATA f5307e6`) across `Q/K/V/wqkv_gate` and `ffn_gate/ffn_up`.
  - `BAKI V20` `fwht_set_rows_f32` (`fwht_cuda` + `k_set_rows_quant`), fused `attn_post_norm`/`ffn_post_norm` (`rms_norm+mul+add`, `eps=1e-8`), fused `RMSNorm -> Q8_1` (`BAKI V11`), and sibling dense `MMVQ` (`STRATA 0059`).
- **P4. Serving Concurrency & Quality Guardrails:**
  - Busy-aware dynamic prefill chunk cap (`qwen4-opt19a 0064`: `--prefill-itl-target-ms 120-150`, targeting `1,971 ms -> ~150-200 ms` freeze!).
  - Effort/reasoning-budget middleware (`baki-inkling-budget` / `bonsai_tiers` adapted for Glimmer `low`/`medium`/`high`/`xhigh` — confirmed mandatory after `dual_16k` `384`-tok reasoning exhaustion).
  - Full `SWE-bench` / `BFCL` / `LCB v6` quality screen against live `inkling-2-mini V21` before cutover.
