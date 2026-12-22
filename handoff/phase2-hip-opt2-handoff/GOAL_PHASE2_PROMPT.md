/goal Execute Phase 2 (`glimmer15-opt2`, Tracks 2A → 2B → 2C → 2D → 2E) of the Muse-Glimmer-1.5-30B-GSQ-RCO optimization campaign on BAKI's AMD Radeon RX 9070 (`ROCm0`, `gfx1201`, `16,304 MiB`) following `handoff/phase2-hip-opt2-handoff/PHASE2_HANDOFF.md` and `handoff/phase2-hip-opt2-handoff/state_phase2.json`.

**Baseline & Workspace**:
- Repo root (`GYLF`): `/home/<user>/Projects/glimmer15-baki-opt` (`origin`: `https://github.com/anpao47/glimmer15-baki-opt.git`, `main`, Phase 1 tag `glimmer15-opt1-rc1`)
- Target host (`BAKI`): `ssh baki` (`<BAKI_HOST>`) — Ryzen 7 7800X3D, `30 GiB` usable DDR5, RX 9070 (`gfx1201`, `16,304 MiB`), SN850X 2 TB (`1.5 TiB` free).
- Isolated BAKI workspace: `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt`
- Upstream `llama.cpp`: `.../glimmer15-baki-opt/llama.cpp` pinned at `471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5`, Phase 1 branch `glimmer15-opt1` HEAD `f7e8563` — create branch `glimmer15-opt2` off `f7e8563`. Build Phase 2 in **`build-hip-opt2/`** (`-DLLAMA_BUILD_TESTS=ON`). Keep live `releases/phase1_opt1_rc1/`, stock `build-hip/`, and stock `build-vk/` strictly untouched!
- Read-only reused toolchains: `cmake 4.5.1` (`inkling2-baki-starter-kit/toolchain/cmake/bin/cmake`), `rocm-10.3.0a20261126` (`inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126`).
- Phase 1 certified baselines to beat (`2×64K`, `q8_0/q8_0`, Unsloth `dflash-Q4_K_M.gguf`, `n_max=15`, `batch-slots=1/batch-n=7`, `itl=110/64`):
  - `llama-bench` raw: `d0 tg128 = 40.34`, `d8K tg128 = 39.32`, `d49K tg128 = 37.50`, `d0 p16 = 336.09`, `d0 p512 = 1,218.03`, `d0 p2048 = 1,206.39` *(stock VK1 raw `tg128 = 41.17`)*
  - `DFlash-2` 5-workload mean: **`111.91 tok/s`** (`code_gen 64.47`, `code_edit 95.34`, `reason_low 105.73`, `reason_med 82.24`, `json_structured 211.77`)
  - `rocprofv3` (`n=96`): **`1,051.35 ms`** (`34,440` calls; `~56.6%` `J=16 MMQ`, `11.0%` `MMVQ`, `11.4%` `J=32/80 MMQ`, `5.2%` `DFlash-2 Q4_K`, `3.5%` `output.weight IQ4_XS`)
  - `2×64K` footprint: `load = 2.83 s`, `13,592.4 MiB` used / **`2,711.6 MiB` free**, `37.1 MiB` GTT, `0.0 MiB` swap delta
  - `dual_16k` (`110/64`): `sum_tg = 93.88 tok/s`, `3/3` passkeys, Slot-1 **`itl_max = 304.37 ms` / `p95 = 151.38 ms`**
  - Quality screen (18-item): `16/18` vs `inkling-2-mini V21` `18/18`

**Hard Invariants**:
1. NEVER modify live serving assets (`/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.local/bin/run-fleet-glimmer`, `/home/<user>/.local/bin/run-fleet-inkling`, `releases/phase1_opt1_rc1/`, `inkling2-baki-starter-kit/`, `~/.local/share/baki-inkling2/`, `~/.hermes/plugins/`).
2. Bind test servers strictly to `127.0.0.1:8092`, always run `baki_guard.py preflight` first (confirm `llama-swap` is idle!), pass `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 --device ROCm0`, abort at junction `>= 98°C` or free VRAM `< 512 MiB`, confirm clean idle return (`~57 MiB` `suspended`).
3. Enforce **`0` real spills / `0 B` private** AMDHSA ELF audit on every new/modified `gfx1201` kernel, **100% `test-backend-ops -b ROCm0`** + `test-chat`, and counterbalanced ABBA vs immutable `releases/phase1_opt1_rc1/`. Revert regressions.
4. Never push to external upstream `llama.cpp` remotes; export patches into `patches/0001..*.patch` (`git am`-verified byte-identical on `471dec17aa`).

**Execution Order**:
1. **Track 2A (RDNA 4 `WMMA J=16` & `J=32/80`):** Extend `mul_mat_q_few_wmma` / Wave32 `WMMA` `J=16` `MMQ` to `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `Q2_K`, `Q3_K` (`~40%` of live GPU time); fix pre-existing `J=32` `IQ2/IQ3` VGPR spills and tune `J=32/80` prefill tiles (`11.4%`).
2. **Track 2B (Fused Dense `FFN` & Sibling `MMVQ`):** Fuse `ffn_gate + ffn_up + SwiGLU` in `MMQ J=16` for IQ / same-`D4` pairs (`-133 MB/step`); port `STRATA 0059` sibling dense `MMVQ` pair/triple (`11.0%`, target raw `tg128 > 41.17`).
3. **Track 2C (`DFlash-2` Adaptive `n_max` & Freq-Indexed `lm_head`):** Adaptive per-slot `n_draft ∈ {7, 11, 15}` via EWMA acceptance / confidence; offline frequency-sorted `32K–48K` + `2,048` control-token gather `lm_head` for `DFlash-2` ONLY (`output.weight IQ4_XS 3.5%`, lossless target verify); ablate Unsloth `DFlash-2` FFN quant (`Q4_K_M -> IQ4_NL/Q4_0`) & `mmq_few` `src1_q8_1` cache.
4. **Track 2D (Strict `<= 180 ms` ITL, Swap Hygiene & `IQ3_S` Quality A/B):** Port `qwen4-opt19a 0035` decode-priority prefill interleaving + draft-time-aware ITL budget (`304.4 ms -> <= 180 ms`); test `--mlock` on CPU `token_embd` for `0.0 MiB` 60-min soak swap; A/B `ISTA-DASLab` `IQ3_S` (`10.01 GiB` GPU, `~1.7–1.8 GiB` free at `2×64K q8_0/q8_0`) on expanded quality gate vs `IQ3_XXS` & `inkling-2-mini V21`.
5. **Track 2E (5-Gate Certification & Release):** Pass all 5 gates incl. 60-min guarded soak, export `patches/0001..*.patch`, write `runs/phase2/MANIFEST.json` + `handoff/PHASE2_REPORT.md`, update `README.md` & `CAMPAIGN_PLAN.md`, commit/push/tag `glimmer15-opt2-rc1`, verify BAKI idle, and present an **unapplied** promotion diff (`releases/phase1_opt1_rc1` → `releases/phase2_opt2_rc1`) for operator approval.
