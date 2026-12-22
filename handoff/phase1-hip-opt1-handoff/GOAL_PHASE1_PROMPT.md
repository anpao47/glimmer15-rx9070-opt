/goal Execute Phase 1 (`glimmer15-opt1`, Tracks 1A → 1B → 1C → 1D → 1E) of the Muse-Glimmer-1.5-30B-GSQ-RCO optimization campaign on BAKI's AMD Radeon RX 9070 (`ROCm0`, `gfx1201`, `16,304 MiB`) following `handoff/phase1-hip-opt1-handoff/PHASE1_HANDOFF.md` and `handoff/phase1-hip-opt1-handoff/state_phase1.json`.

**Baseline & Workspace**:
- Repo root (`GYLF`): `/home/<user>/Projects/glimmer15-baki-opt` (`origin`: `https://github.com/anpao47/glimmer15-baki-opt.git`, `main`)
- Target host (`BAKI`): `ssh baki` (`<BAKI_HOST>`) — Ryzen 7 7800X3D (AVX-512), `30 GiB` usable DDR5, RX 9070 (`gfx1201`, `16,304 MiB`, PCIe 5.0 ×16), SN850X 2 TB (`1.5 TiB` free).
- Isolated BAKI workspace: `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt`
- Upstream `llama.cpp`: `.../glimmer15-baki-opt/llama.cpp` pinned at `471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5` — create branch `glimmer15-opt1` off `471dec17aa`. Keep stock `build-hip/` and `build-vk/` untouched as immutable ABBA references; build Phase 1 in `build-hip-opt1/` (`-DLLAMA_BUILD_TESTS=ON`).
- Read-only reused toolchains: `cmake 4.5.1` (`inkling2-baki-starter-kit/toolchain/cmake/bin/cmake`), `rocm-10.3.0a20261126` (`inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126`, Clang 24 direct, `gfx1201`, `GGML_HIP_GRAPHS=ON`).
- Models (verified exact HF LFS OID SHA-256s):
  - `.../models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`11.75 GiB`, `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762`)
  - `.../models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`1.53 GiB`, `c3e5501f312c505bd77debe4094e45a192aa7b06ec0d7e3a7a3ce0492b15d076`)
- Stock Phase 0 HIP baselines to beat (`q8_0/q8_0`, `2×64K`, `DFlash-2 n_max=15`):
  - `llama-bench` (raw, no spec): `pp512 = 1,198.2` / `pp2048 = 1,201.9` / `tg128 d=0 = 35.85` (`d=49K = 33.30`) *(stock VK1 raw `tg128 = 41.17`)*
  - `2×64K` footprint: `load = 2.844 s`, `13,762.8 MiB` used / **`2,541.2 MiB` free**, `37.1 MiB` GTT *(`f16/f16`: `1,678.2 MiB` free)*
  - `DFlash-2` 5-workload sweep (`n_max=15`): `code_gen = 48.2` (`13.6%`), `code_edit = 98.5` (`35.2%`), `reason_low = 73.6` (`24.2%`), `reason_med = 70.0` (`22.9%`), `json_structured = 173.8` (`67.7%`)
  - Long-context: `16K` `1,057.5 pp / 75.2 tg`, `48K` `1,015.1 pp / 61.5 tg`, `50.1K` 3-depth needle **`3/3` PASS (`103.95 tg`)**
  - `dual_16k`: `sum_tg = 61.48 tok/s` (`A=43.27, B=18.21`), Slot-1 ITL freeze **`1,970.9 ms`**, `0.0 MiB` swap

**Hard Invariants**:
1. Never modify live `inkling-2-mini` assets (`/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.local/bin/run-fleet-inkling`, `inkling2-baki-starter-kit/`, `~/.local/share/baki-inkling2/`). Only read-only reuse `toolchain/cmake` and `toolchain/rocm-10.3.0a20261126`.
2. Bind test servers strictly to `127.0.0.1:8092`, always run `baki_guard.py preflight` (`pgrep -x llama-server` empty, `card1` `< 200 MiB`), pass `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 --device ROCm0`, abort at junction `>= 98°C` or free VRAM `< 512 MiB`, and confirm clean idle return (`~57 MiB` `suspended`, `0.0 MiB` swap delta).
3. Enforce **`0 B` private/VGPR/SGPR spill** ELF audit on every new/modified `gfx1201` kernel, **100% `test-backend-ops -b ROCm0`** pass on modified ops, `test-chat` pass, and counterbalanced ABBA benchmarking vs immutable `build-hip/`. Revert any experiment that regresses speed, parity, or memory ceilings (`>= 2,000 MiB` free VRAM at `2×64K`, `0.0 MiB` swap delta).
4. Never push to external upstream `llama.cpp` remotes; export patches into `patches/0001..*.patch`.

**Execution Order**:
1. **Track 1A (Dense IQ `MMQ`/`MMVQ` + `IQ1_M`):** Port `STRATA` `ggml_hip_neg4_pos` (`7a675d9`/`3552eae`) to `MMQ` (`16/80/128`) & `MMVQ` across `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`; eliminate `IQ1_M` FP16 dequant fallback (`2.30%`); tune RDNA 4 `n=16` `MMQ` tiles. Verify `0 B` spill + `test-backend-ops` + ABBA.
2. **Track 1B (`DFlash-2` & `lm_head`):** First run a 5-min A/B of Unsloth's INT4-QAT `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.75 GiB`, `+227 MiB`, `99.92%` vs `77.57%` weight match, `~2.3 GiB` free at `2×64K`) paired with ISTA `IQ3_XXS` against ISTA's `dflash-Q4_K.gguf` — promote whichever drafter wins net `tok/s` (keep ISTA `IQ3_XXS` / fallback `IQ3_S` backbone; Unsloth `UD-Q4_K_XL`/`UD-Q3_K_XL` don't fit `2×64K + DFlash-2` on 16 GiB). Then port `STRATA 0062` vocab-shortlist `lm_head` (`202K -> 32K/64K/98K`) & `BAKI V15` block-radix `top_k` for `build_dflash2_selector`; fuse `build_dflash2_conv`; port prompt-lookup fast path (`>= 12`-tok exact match) ahead of `DFlash-2`; ablate `DFlash-2` FFN quant (`Q4_K -> IQ4_NL`) & batch-aware `n_max` backoff (`0065`); diagnose `dual_16k` slot asymmetry (`A=43.3 vs B=18.2`).
3. **Track 1C (Dense Reuse & Dispatch Fusions):** Port `STRATA f5307e6` 4-slot HIP-Graph-safe `src1_q8_1` activation cache, `BAKI V20` `fwht_set_rows_f32`, fused `muse-glimmer.cpp` `attn_post_norm`/`ffn_post_norm` (`rms_norm+mul+add`, `eps=1e-8`); ablate `rms_norm -> q8_1` (`BAKI V11`), `attn_gate`, and sibling dense `MMVQ` (`STRATA 0059`).
4. **Track 1D (Concurrency, Budgets & Quality Gate):** Port `qwen4-opt19a 0064` busy-aware dynamic prefill ITL cap (`1,971 ms -> <= 200 ms`); fix `dual_16k` harness with explicit `reasoning_budget` to verify concurrent passkeys; adapt `baki-inkling-budget` / `bonsai_tiers` into `plugins/baki-glimmer-budget/`; run paired coding/reasoning/tool-call screen vs `inkling-2-mini V21` (optional `IQ3_S` spot-check if `IQ3_XXS` lags).
5. **Track 1E (Certification & Export):** Pass all 5 gates incl. 30–60 min guarded soak, export `patches/0001..*.patch`, write `handoff/PHASE1_REPORT.md` + `runs/phase1/MANIFEST.json`, update `README.md` & `CAMPAIGN_PLAN.md`, commit & push `origin/main`, tag `glimmer15-opt1-rc1`, verify BAKI `card1` idle (`~57 MiB`), and present a proposed (unapplied) `llama-swap` cutover diff for operator approval.
