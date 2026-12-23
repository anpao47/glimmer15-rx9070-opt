# Phase 4 Handoff — `glimmer15-opt4` (`Track 4B` Concurrent `dual_16k` + `Track 4A` `--kv-unified` & 2-Branch Tree Verify)

**Created:** 2026-12-22  
**Campaign Repo:** `https://github.com/anpao47/glimmer15-baki-opt` (`main`, Phase 3 tag **`glimmer15-opt3-rc1`**)  
**Previous Phase:** [`handoff/PHASE3_REPORT.md`](../PHASE3_REPORT.md) (`runs/phase3/MANIFEST.json`)  
**Machine-Readable State:** [`state_phase4.json`](state_phase4.json)  
**Starting Prompt:** [`GOAL_PHASE4_PROMPT.md`](GOAL_PHASE4_PROMPT.md)

---

## 1. Provenance, Live Cutover & Immutable References

| Item | Value |
|---|---|
| **Local Workspace (`GYLF`)** | `/home/<user>/Projects/glimmer15-baki-opt` (`origin`: `https://github.com/anpao47/glimmer15-baki-opt.git`, branch `main`, Phase 3 tag `glimmer15-opt3-rc1` at `145033b`) |
| **Target Host (`BAKI`)** | `ssh baki` (`<BAKI_HOST>`) — Ryzen 7 7800X3D (8c/16t Zen 4, AVX-512), `30 GiB` usable DDR5, SN850X 2 TB (`1.5 TiB` free), **RX 9070 (`gfx1201`, `16,304 MiB`, PCIe 5.0 ×16)** |
| **BAKI Isolated Scratch** | `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt` |
| **Upstream `llama.cpp` Base** | `.../glimmer15-baki-opt/llama.cpp` pinned at **`471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5`**; Phase 3 branch **`glimmer15-opt3`** HEAD **`6c979d7`** (`patches/0001..0031`, exact tree `1f62b9398e8ca9c7479756d41a1c3a2170bd7e0f`) |
| **Phase 4 Branch & Build Dir** | Create branch **`glimmer15-opt4`** off **`6c979d7`**; build in **`build-hip-opt4/`** (`-DLLAMA_BUILD_TESTS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`) |
| **Immutable References (DO NOT TOUCH)** | • **Live Phase 3 release:** `.../releases/phase3_opt3_rc1/` (`llama-server` SHA `a49594e4…`, `libggml-hip.so.1.3.0` SHA `e311b1cb…`)<br>• **Rollback Phase 2 release:** `.../releases/phase2_opt2_rc1/` (`12/12 OK`)<br>• **Rollback Phase 1 release:** `.../releases/phase1_opt1_rc1/`<br>• **Stock Phase 0 HIP / VK1:** `.../build-hip/`, `.../build-vk/` |
| **Live `llama-swap` (`:8000`)** | `~/.config/llama-swap/config.yaml` (`fleet-inference.service`, `LimitMEMLOCK=infinity`, `vm.swappiness=10`) serves **`glimmer-1.5-30b`** via `/home/<user>/.local/bin/run-fleet-glimmer` → **`phase3_opt3_rc1`**, **`IQ3_S`**, **`-np 3 -c 196608`** (`3×64K`, `q8_0/q8_0`), `--load-mode mmap+mlock` (**verified `MLOCK_WARNINGS=0` live!**), `140/64/decode-prio=1`, `--reasoning-budget 3072`, `ttl: 600`. Backup launchers: `run-fleet-glimmer.bak.phase2`, `run-fleet-glimmer.bak.phase1`. |
| **Primary Target (`GSQ-RCO IQ3_S`)** | `.../models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (`13,442,362,880 B`, SHA `646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5`) |
| **Fallback (`GSQ-RCO IQ3_XXS`)** | `.../models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`12.63 GB`, SHA `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762`) |
| **Evaluated Alternative (`Magnitude QAD IQ3_XXS`)** | `.../models/Muse-Glimmer-1.5-30B-Magnitude-QAD-IQ3_XXS.gguf` (`11,285,113,248 B`, SHA `f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98`, OpenEvals Index `69.0`) — see `runs/phase3/mag_qad_eval/` |
| **Promoted Draft (`Q4_K_M`)** | `.../models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.755 GiB`, SHA `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9`) |

---

## 2. Hard Safety & Engineering Invariants

1. **Zero changes to live serving during Phase 4 dev:** NEVER modify `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.local/bin/run-fleet-glimmer`, `/home/<user>/.local/bin/run-fleet-inkling`, `/home/<user>/.config/systemd/user/fleet-inference.service`, `releases/phase3_opt3_rc1/`, `releases/phase2_opt2_rc1/`, `releases/phase1_opt1_rc1/`, `inkling2-baki-starter-kit/`, `~/.local/share/baki-inkling2/`, `build-hip/`, or `build-vk/`. Only read-only reuse `toolchain/cmake` and `toolchain/rocm-10.3.0a20261126`.
2. **Test isolation & GPU guards:** Bind test servers strictly to `127.0.0.1:8092`. Run `python3 scripts/baki_guard.py preflight` before every GPU run (`pgrep -x llama-server` empty, `card1 < 200 MiB` — confirm `llama-swap` is idle before benchmarking!). Abort at junction `>= 98°C` or free VRAM `< 512 MiB`. Verify clean idle recovery (`~57 MiB` `suspended`).
3. **Compiler & parity discipline:**
   - Every new/modified `gfx1201` kernel MUST pass read-only Python `.hip_fatbin` ELF audit (**`0` real spills / `0 B` private**; NEVER run `llvm-objcopy`!).
   - `100%` `test-backend-ops -b ROCm0` (`MUL_MAT`, `MUL_MAT_ID`, `TOP_K`, `SET_ROWS`, `RMS_NORM`, `SWIGLU`) + `test-chat` (cwd=`llama.cpp`) + `7/7` `test_baki_glimmer_budget.py`.
   - Counterbalanced ABBAs vs immutable `releases/phase3_opt3_rc1/` (`GSQ-RCO IQ3_S` primary + `IQ3_XXS` regression). Revert regressions.
4. **Git discipline:** Never push to external upstream `llama.cpp` remotes; export `patches/0001..*.patch` (`git am`-verified exact tree onto `471dec17aa`); never commit `.csv`, `.log`, `.db`, binaries, or secrets.

---

## 3. Verified Phase 3 Baselines (`releases/phase3_opt3_rc1/`, `GSQ-RCO IQ3_S`)

### Live `3×64K` (`-np 3 -c 196608 -ctk q8_0 -ctv q8_0`, `140/64/prio=1`, `budget=3072`)
- **Live smoke (`llama-swap :8000`):** `math 138.3 tok/s ('493')`, `tool_call 234.8 tok/s (read_file)`, `Max locked memory = unlimited`, **`MLOCK_WARNINGS=0`**, `1,342.99 MiB` free VRAM, `37.09 MiB` GTT, `0.0 MiB` swap Δ.
- **`triple_48k_stress` (`45.2K + 45.2K + 41.6K` concurrent):** **`pass=True`**, **`3/3` passkeys**, `loaded_free = 1,546.04 MiB`, **`vram_free_min = 1,347.73 MiB`**, `gtt_max = 37.10 MiB`, `junction_max = 83.0°C`.
- **`dual_16k` at `3×64K`:** **`3/3` passkeys**, `sum_tg = 78.83 tok/s`, **`s1_itl_max = 176.43 ms`** (`p95 = 139.89 ms`), `s2_pp = 518.66`, `s2_tg = 175.46`, `vram_free_min = 1,340.21 MiB`, `swap_delta = 0.0 MiB`.

### Certified `2×64K` Baselines (`phase3_opt3_rc1`)
- **`IQ3_S` Raw `llama-bench`:** `d0 tg128 = 40.84`, `d8K = 39.16`, `d49K = 37.37`, `p16 = 448.95`, `p32 = 580.48`, `p64 = 843.87`, `p128 = 1,070.86`, `p256 = 1,202.76`, `p512 = 1,284.05`, `p2048 = 1,267.96`.
- **`IQ3_S` `DFlash-2` 5-Workload Mean:** **`131.64 tok/s`** (`code_gen 86.92`, `code_edit 80.03`, `reason_low 132.67`, `reason_med 98.47`, `json_structured 260.11`, self-det. `5/5`).
- **`IQ3_S` `dual_16k` (`2×64K`):** **`sum_tg = 85.79`**, `s1_itl_max = 153.86 ms` (`p95 = 140.14 ms`), `3/3` passkeys, `1,883.50 MiB` free min. *(Contrast with **`158.98–159.67 tok/s`** `dual_sum_tg` in the 60-min soak!)*
- **`IQ3_S` Quality & Long-Context:** `quality36 @ 3072 = 36/36 @ 181.31 tok/s`, **`quality60 = 59/60 (98.3%) @ 177.48 tok/s`**, `56K 3-depth = 3/3 (1,061.18 pp / 166.80 tg)`, `multihop_qa = 3/3`, `dual_48k = 2/2 (1,892.11 MiB free min)`.
- **`IQ3_S` 60-Min Soak:** `163 cyc`, `0` err, `380/380` passkeys, `-3.71 MiB` VRAM drift, `86.0°C` max.
- **`IQ3_XXS` Fallback:** `d0 tg128 = 42.29`, `p16 = 447.47`, `DFlash-2 = 142.00 tok/s`, `dual_16k sum_tg = 137.61` (`161.57 ms` max ITL), `quality60 = 55/60 @ 166.52`.
- **`Magnitude QAD IQ3_XXS` Reference (`runs/phase3/mag_qad_eval/`):** `11.29 GB`, `52/52` fused FFN, `p16 = 472.05`, `p2048 = 1,326.45`, `DFlash-2 = 142.45`, `dual_16k sum_tg = 92.90`, `quality60 = 58/60 @ 173.20`, `longctx 3/3`, OpenEvals Index `69.0`.

### Prior Track 3D Oracle Facts (Why Tree Verify Waits on `--kv-unified`)
- `DFlash-2` metadata: `selector_top_k = 16`, `selector_rank = 256`, `block_size = 16`, `n_extract = 5`.
- Oracle (`runs/phase3/track3d/oracle_diag_iq3s.json`, `659` verify steps, `mean_accepted = 3.716`):
  - **`173/659 = 26.25%`** of steps hit the **rank-2 draft token** on early mismatch `m ∈ {0..3}`!
  - **`141/659 = 21.40%`** hit rank-2 early mismatch specifically when `p1 < 0.80`!
  - Truncation loss at depth `10` is `0.423 tok/step` → keep total draft nodes `<= 15` (same `~36 ms` `p=16` WMMA cost).
- Constraint discovered in Track 3D: with `kv_unified=false` (`n_stream=2` or `3`), there is no free scratch `seq_id` inside `llama_kv_cache`. Enabling `--kv-unified` also enables `cparams.auto_fkvr=true` in `src/llama-context.cpp:424`, requiring careful validation with Glimmer's ISWA (`2,048`-token sliding window) and `DFlash-2` checkpoints.

---

## 4. Phase 4 Execution Order (`Tracks 4B → 4A → 4C`)

*Run quick diagnostic **Track 4B** first (~15–30 min) before the larger **Track 4A** architectural work.*

### Track 4B — Diagnose & Close `IQ3_S` Concurrent `dual_16k` Throughput Gap (`85.8` vs `159.0` soak / `137.6` `IQ3_XXS`)
1. **Measure per-slot acceptance & batch sizes:** Run `dual_16k` (both `2×64K` and `3×64K`) on `IQ3_S`, `GSQ-RCO IQ3_XXS`, and `Magnitude QAD IQ3_XXS` logging per-slot `draft_n`, `draft_n_accepted`, `predicted_n`, `tg_tps`, and actual verify batch size histogram (`n=2..16`).
2. **`rocprofv3` (`rocpd`) concurrent profile:** Capture a 2-slot active decode window (`IQ3_S` `dual_16k`) to check whether any `n=2..8` kernel path falls back to slow/unfused code (e.g., the 1 remaining unfused `IQ3_XXS+Q4_K` layer or an `n=2..8` `MMVQ`/`WMMA` dispatch boundary).
3. **Sweep multi-slot drafting parameters:** Test `--spec-draft-batch-slots` (`1` vs `2` vs `3`), `--spec-draft-batch-n` (`3, 5, 7, 11, 15`), and `--prefill-itl-target-ms` (`140` vs `160`) on `IQ3_S` at `3×64K` — require `s1_itl_max <= 180 ms` (or clearly report tradeoff).
4. **Fix any real kernel/dispatch bottleneck** (0 spills, `test-backend-ops` 100% PASS) or document empirically if the gap is purely prompt-specific `DFlash-2` acceptance variance.

### Track 4A — `--kv-unified` Dynamic KV Pool + 2-Branch Speculative Tree Verification
1. **Step 4A-1: Enable & validate `--kv-unified` on `IQ3_S` (`-c 196608 -np 3`):**
   - Test `cparams.auto_fkvr=true` interaction with Glimmer's `13/52` full-attention + `39/52` ISWA (`2,048` window) layers and `DFlash-2` checkpoints.
   - Verify:
     - `test-backend-ops` / `test-chat` PASS.
     - Single request **bursting to `96K`–`128K` tokens** inside the shared `192K` pool (`1` needle at `96K`/`112K` depth!).
     - Concurrent `dual_16k` (`3/3` passkeys, `s1_itl_max <= 180 ms`) and `triple_48k_stress` (`3/3` passkeys, `vram_free_min >= 1,200 MiB`, `gtt_max < 100 MiB`).
     - Self-determinism & `quality60` parity (must stay `>= 59/60` or no regression).
2. **Step 4A-2: Implement 2-branch speculative tree verification (`<= 15` draft nodes):**
   - Refactor `server_batch` + `DFlash-2` `dev_features` / tree mask / scratch `seq_id` allocation cleanly on top of `--kv-unified`.
   - Use `DFlash-2`'s top-`k=16` selector lattice: when confidence drops (`p1 < threshold`, sweep `0.65..0.85`) at early draft position `m ∈ {0..3}`, fork a 2nd branch from the rank-2 token while keeping total draft nodes `<= 15` (so target verify fits in the exact same `p=16` WMMA wave).
   - Verify `code_gen` (`86.9 → ?`), `code_edit` (`80.0 → ?`), `reason_med` (`98.5 → ?`), and ensure `json_structured` (`260.1`) does NOT regress.
   - Enforce **`5/5` bit-exact self-determinism** and `>= 59/60` on `quality60`. Revert cleanly if net mean gain is `< +2.5%` or non-deterministic.

### Track 4C — 5-Gate Certification (`glimmer15-opt4-rc1`) & Release Prep
1. **Gate 1 (ELF):** Read-only Python `.hip_fatbin` audit (`0` spills / `0 B` private across all audited Glimmer kernels).
2. **Gate 2 (Correctness):** `test-backend-ops -b ROCm0` (`MUL_MAT`, `MUL_MAT_ID`, `TOP_K`, `SET_ROWS`, `RMS_NORM`, `SWIGLU`) + `test-chat` + `7/7` `test_baki_glimmer_budget.py`.
3. **Gate 3 (ABBAs & Memory):** Counterbalanced ABBAs vs immutable `releases/phase3_opt3_rc1/` (`IQ3_S` primary + `IQ3_XXS` fallback), `dual_16k <= 180 ms` ITL, `triple_48k_stress` PASS (`>= 1,200 MiB` free), `96K`–`112K` unified-KV needle PASS (if `--kv-unified` lands), `quality60 >= 59/60`.
4. **Gate 4 (60-Min Guarded Soak):** `IQ3_S` at `3×64K` (or unified `192K`), `q8_0/q8_0`, `--load-mode mmap+mlock --reasoning-budget 3072`: `0` errors, `0` thermal/VRAM aborts, `100%` passkeys, flat VRAM drift, `0.0 MiB` net swap delta.
5. **Gate 5 (Export & Promotion Diff):** Stage `releases/phase4_opt4_rc1/`, export `patches/0001..*.patch` (`git am`-verified exact tree onto `471dec17aa`), write `runs/phase4/MANIFEST.json` + `handoff/PHASE4_REPORT.md` (with **UNAPPLIED** promotion diff from live `phase3_opt3_rc1`), update `README.md` & `CAMPAIGN_PLAN.md`, commit/push/tag `glimmer15-opt4-rc1`, verify BAKI GPU cleanly idle (`~57 MiB / suspended`).

---

## 5. Explicit Skip List (Already Exhausted / Disproven)
- Further single-token `MMVQ` (`~412 GB/s`), `flash_attn` (`2.9%`), `rms_norm` (`2.2%`), `fwht` (`0.8%`), `top_k` (`0.2%`) micro-tweaks.
- Unsloth `Q8_0` (`29.6 GB`), `NVFP4` (`16.4 GB`), or `UD-Q4_K_XL` (`15.7 GB`) on 16 GiB RX 9070 (cannot fit all-GPU with `DFlash-2` + KV).
- `LLAMA_DFLASH_VOCAB_MAP` shortlist, `--spec-dflash-adaptive` linear `{7,11,15}`, `DFlash-2` FFN `IQ4_NL`, backward DP on `DFlash-2` lattice (`+0.26%`), `rows_per_warp=32`, `k01_unroll=4`, `nthreads=1024`, `stream_k=true` at `J=128`, `dequant+hipBLAS` FP16 (`-15%..-62%`).
