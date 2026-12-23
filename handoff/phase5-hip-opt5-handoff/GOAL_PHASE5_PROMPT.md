/goal Execute Phase 5 (`glimmer15-opt5`, Tracks 5A → 5B → 5C → 5D) of the Muse-Glimmer-1.5-30B-GSQ-RCO optimization campaign on BAKI's AMD Radeon RX 9070 (`ROCm0`, `gfx1201`, `16,304 MiB`), keeping **`GSQ-RCO IQ3_S` at `3×64K` unified (`-np 3 -c 196608 --kv-unified`, `q8_0/q8_0`)** as the primary target, following `handoff/phase5-hip-opt5-handoff/PHASE5_HANDOFF.md` and `handoff/phase5-hip-opt5-handoff/state_phase5.json`.

**Baseline & Workspace**:
- Repo root (`GYLF`): `/home/<user>/Projects/glimmer15-baki-opt` (`origin`: `https://github.com/anpao47/glimmer15-baki-opt.git`, `main`, Phase 4 tag `glimmer15-opt4-rc1` at `97167ae`).
- Target host (`BAKI`): `ssh baki` (`<BAKI_HOST>`) — Ryzen 7 7800X3D, `30 GiB` usable DDR5, RX 9070 (`gfx1201`, `16,304 MiB`). Host tuning applied: `vm.swappiness=10`, `LimitMEMLOCK=infinity` (`MLOCK_WARNINGS=0` live).
- Isolated BAKI workspace: `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt`.
- Upstream `llama.cpp`: `.../glimmer15-baki-opt/llama.cpp` pinned at `471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5`, Phase 4 branch `glimmer15-opt4` HEAD `333fa56` (`patches/0001..0032`, tree `b9877e7d55a421c1692a4e2bbf62f2a90b1525f0`). Create branch **`glimmer15-opt5`** off `333fa56` and build in **`build-hip-opt5/`** (`-DLLAMA_BUILD_TESTS=ON`).
- Live serving (DO NOT TOUCH): `releases/phase4_opt4_rc1/` serving `GSQ-RCO IQ3_S` at `3×64K` unified (`-np 3 -c 196608 --kv-unified -ctk q8_0 -ctv q8_0`, `--spec-dflash-tree-p1 0.75 --spec-dflash-tree-branch-len 4 --spec-dflash-tree-max-depth 4`, `--spec-draft-batch-slots 1 --spec-draft-batch-n 7`, `mmap+mlock`, `140/64/decode-prio=1`, `--reasoning-budget 3072`). Rollbacks `phase3_opt3_rc1/`, `phase2_opt2_rc1/`, `phase1_opt1_rc1/` strictly untouched.
- Phase 4 baselines to beat (`GSQ-RCO IQ3_S`, `3×64K` unified + `tree_075`):
  - `A-B-B-A` 5-workload mean **`140.06 tok/s`** (`code_gen 111.20`, `code_edit 99.50`, `reason_low 138.20`, `reason_med 86.11`, `json_structured 265.30` vs linear `275.15`), `5/5` self-det.
  - `dual_16k`: `sum_tg = 95.43` (`s1_itl_max = 131.22 ms`, `p95 = 113.16 ms`, `1,325.74 MiB` free min).
  - Burst needles: `96K` `3/3` + `112K` `3/3` (`1,340.35 MiB` free min, `37.09 MiB` GTT).
  - `triple_48k_stress`: `3/3` (`1,337.91 MiB` free min, `37.09 MiB` GTT).
  - `quality60`: `58/60 @ 179.26 tok/s` (`coding 18/20`, `reasoning 20/20`, `tool_call 20/20`).
  - 60-min soak: `160 cyc`, `0` err, `373/373` passkeys, `21,361` tree forks (`22.5%` `b1_wins`), `dual_sum_tg = 182.48 tok/s`, `-9.52 MiB` VRAM drift, `84.0°C` max.
  - `IQ3_XXS` fallback (`2×64K`): `A-B-B-A = 148.44 tok/s` (`json_structured -7.12%`), `dual_16k sum_tg = 149.26` (`148.79 ms` max ITL).

**Hard Invariants**:
1. NEVER modify live serving assets (`/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.local/bin/run-fleet-glimmer`, `/home/<user>/.local/bin/run-fleet-inkling`, `/home/<user>/.config/systemd/user/fleet-inference.service`, `releases/phase4_opt4_rc1/`, `releases/phase3_opt3_rc1/`, `releases/phase2_opt2_rc1/`, `releases/phase1_opt1_rc1/`, `inkling2-baki-starter-kit/`, `~/.local/share/baki-inkling2/`, `~/.hermes/plugins/`).
2. NEVER run `llvm-objcopy` on any binary; use read-only Python `.hip_fatbin` ELF parsing.
3. Bind test servers strictly to `127.0.0.1:8092`, always run `baki_guard.py preflight` first (confirm `llama-swap` is idle!), pass `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 --device ROCm0`, abort at junction `>= 98°C` or free VRAM `< 512 MiB`, confirm clean idle return (`~57 MiB` `suspended`).
4. Enforce `0` real spills / `0 B` private on every new/modified `gfx1201` kernel, `100%` `test-backend-ops -b ROCm0` (incl. `FLASH_ATTN_EXT` for Track 5C) + `test-chat` + `7/7` `test_baki_glimmer_budget.py`, and counterbalanced ABBAs vs immutable `releases/phase4_opt4_rc1/`. Revert regressions.
5. Never push to external upstream `llama.cpp` remotes; export `patches/0001..*.patch` (`git am`-verified exact tree onto `471dec17aa`).

**Execution Order**:
1. **Track 5A (Quick Win — Adaptive Fork Gate):** Add opt-in `--spec-dflash-tree-min-p2` (`0.10..0.25`) and `--spec-dflash-tree-ewma-cap` (`6.0..10.0`) to eliminate `json_structured` fork truncation (`-3.13%` `IQ3_S`, `-7.12%` `IQ3_XXS`) while preserving `code_gen`/`code_edit` wins. Revert if `< +1.0%` net gain vs Phase 4.
2. **Track 5B (Sampling Tree Verify for `temp > 0`):** Extend 2-branch speculative tree verification to probabilistic rejection sampling (`reason_low`, `reason_med` at `temp=0.6`) with exact residual rejection sampling at `m_fork`. Revert cleanly if `< +3.0%` on `reason_low`+`reason_med`, non-deterministic for fixed seed, or regresses `quality60`.
3. **Track 5C (RDNA 4 `fattn-tile.cuh` `kv_rows` Support):** Enable `use_kv_rows` indirection in `fattn-tile.cuh` for RDNA 4 `q8_0/q8_0` (`fattn.cu:1045`, `auto_fkvr=true`) to eliminate dense F16 `kq_mask` padding under `--kv-unified` and reclaim `~100–190 MiB` peak VRAM. Require `0` spills, `100%` `FLASH_ATTN_EXT` backend-ops, and measurable VRAM/latency improvement.
4. **Track 5D (5-Gate Certification & Release):** Stage `releases/phase5_opt5_rc1/`, pass Gates 1–5 (incl. `IQ3_S` `3×64K` unified 60-min guarded soak w/ `mmap+mlock` + `IQ3_XXS` regression ABBA), export `patches/0001..*.patch`, write `runs/phase5/MANIFEST.json` + `handoff/PHASE5_REPORT.md` (with **UNAPPLIED** promotion diff from live `phase4_opt4_rc1`), update `README.md` & `CAMPAIGN_PLAN.md`, commit/push/tag `glimmer15-opt5-rc1`, verify BAKI idle.
