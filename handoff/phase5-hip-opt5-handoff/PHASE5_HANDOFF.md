# Phase 5 Handoff — `glimmer15-opt5` (Adaptive Tree Fork Gate + Sampling Tree Verify + RDNA 4 `fattn-tile` `kv_rows`)

**Created:** 2026-12-23  
**Campaign Repo:** `https://github.com/anpao47/glimmer15-baki-opt` (`main`, Phase 4 tag **`glimmer15-opt4-rc1`** at `97167ae`)  
**Previous Phase:** [`handoff/PHASE4_REPORT.md`](../PHASE4_REPORT.md) (`runs/phase4/MANIFEST.json`)  
**Machine-Readable State:** [`state_phase5.json`](state_phase5.json)  
**Starting Prompt:** [`GOAL_PHASE5_PROMPT.md`](GOAL_PHASE5_PROMPT.md)

---

## 1. Provenance, Live Cutover & Immutable References

| Item | Value |
|---|---|
| **Local Workspace (`GYLF`)** | `/home/<user>/Projects/glimmer15-baki-opt` (`origin`: `https://github.com/anpao47/glimmer15-baki-opt.git`, branch `main`, Phase 4 tag `glimmer15-opt4-rc1` at `97167ae`) |
| **Target Host (`BAKI`)** | `ssh baki` (`<BAKI_HOST>`) — Ryzen 7 7800X3D (8c/16t Zen 4, AVX-512), `30 GiB` usable DDR5, SN850X 2 TB, **RX 9070 (`gfx1201`, `16,304 MiB`, PCIe 5.0 ×16)** |
| **BAKI Isolated Scratch** | `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt` |
| **Upstream `llama.cpp` Base** | `.../glimmer15-baki-opt/llama.cpp` pinned at **`471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5`**; Phase 4 branch **`glimmer15-opt4`** HEAD **`333fa56`** (`patches/0001..0032`, exact tree `b9877e7d55a421c1692a4e2bbf62f2a90b1525f0`) |
| **Phase 5 Branch & Build Dir** | Create branch **`glimmer15-opt5`** off **`333fa56`**; build in **`build-hip-opt5/`** (`-DLLAMA_BUILD_TESTS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`) |
| **Immutable References (DO NOT TOUCH)** | • **Live Phase 4 release:** `.../releases/phase4_opt4_rc1/` (`llama-server` SHA `7d39d46b…`, `libggml-hip.so.1.3.0` SHA `7dc2b194…`, `10/10 OK`)<br>• **Rollback Phase 3 release:** `.../releases/phase3_opt3_rc1/` (`11/11 OK`)<br>• **Rollback Phase 2 release:** `.../releases/phase2_opt2_rc1/` (`12/12 OK`)<br>• **Rollback Phase 1 release:** `.../releases/phase1_opt1_rc1/` (`12/12 OK`)<br>• **Stock Phase 0 HIP / VK1:** `.../build-hip/`, `.../build-vk/` |
| **Live `llama-swap` (`:8000`)** | `~/.config/llama-swap/config.yaml` (`fleet-inference.service`, `LimitMEMLOCK=infinity`, `vm.swappiness=10`) serves **`glimmer-1.5-30b`** via `/home/<user>/.local/bin/run-fleet-glimmer` → **`phase4_opt4_rc1`**, **`IQ3_S`**, **`-np 3 -c 196608 --kv-unified`** (`3×64K` dynamic unified pool, `q8_0/q8_0`), `--spec-dflash-tree-p1 0.75 --spec-dflash-tree-branch-len 4 --spec-dflash-tree-max-depth 4`, `--spec-draft-batch-slots 1 --spec-draft-batch-n 7`, `--load-mode mmap+mlock` (**verified `MLOCK_WARNINGS=0` live!**), `140/64/decode-prio=1`, `--reasoning-budget 3072`, `ttl: 600`. Rollback launchers: `run-fleet-glimmer.bak.phase3`, `.bak.phase2`, `.bak.phase1`. |
| **Primary Target (`GSQ-RCO IQ3_S`)** | `.../models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (`13,442,362,880 B`, SHA `646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5`) |
| **Fallback (`GSQ-RCO IQ3_XXS`)** | `.../models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`12.63 GB`, SHA `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762`) |
| **Promoted Draft (`Q4_K_M`)** | `.../models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.755 GiB`, SHA `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9`) |

---

## 2. Hard Safety & Engineering Invariants

1. **Zero changes to live serving during Phase 5 dev:** NEVER modify `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.local/bin/run-fleet-glimmer`, `/home/<user>/.local/bin/run-fleet-inkling`, `/home/<user>/.config/systemd/user/fleet-inference.service`, `releases/phase4_opt4_rc1/`, `releases/phase3_opt3_rc1/`, `releases/phase2_opt2_rc1/`, `releases/phase1_opt1_rc1/`, `inkling2-baki-starter-kit/`, `~/.local/share/baki-inkling2/`, `build-hip/`, or `build-vk/`. Only read-only reuse `toolchain/cmake` and `toolchain/rocm-10.3.0a20261126`.
2. **Test isolation & GPU guards:** Bind test servers strictly to `127.0.0.1:8092`. Run `python3 scripts/baki_guard.py preflight` before every GPU run (`pgrep -x llama-server` empty, `card1 < 200 MiB` — confirm `llama-swap` is idle before benchmarking!). Abort at junction `>= 98°C` or free VRAM `< 512 MiB`. Verify clean idle recovery (`~57 MiB` `suspended`).
3. **Compiler & parity discipline:**
   - Every new/modified `gfx1201` kernel MUST pass read-only Python `.hip_fatbin` ELF audit (**`0` real spills / `0 B` private**; NEVER run `llvm-objcopy`!).
   - `100%` `test-backend-ops -b ROCm0` (add **`FLASH_ATTN_EXT`** for Track 5C alongside `MUL_MAT`, `MUL_MAT_ID`, `TOP_K`, `SET_ROWS`, `RMS_NORM`, `SWIGLU`) + `test-chat` (cwd=`llama.cpp`) + `7/7` `test_baki_glimmer_budget.py`.
   - Counterbalanced ABBAs vs immutable `releases/phase4_opt4_rc1/` (`GSQ-RCO IQ3_S` primary + `IQ3_XXS` regression). Revert regressions.
4. **Git discipline:** Never push to external upstream `llama.cpp` remotes; export `patches/0001..*.patch` (`git am`-verified exact tree onto `471dec17aa`); never commit `.csv`, `.log`, `.db`, binaries, or secrets.

---

## 3. Verified Phase 4 Baselines (`releases/phase4_opt4_rc1/`, `GSQ-RCO IQ3_S`)

### Live Cutover Smoke (`llama-swap` `<BAKI_HOST>:8000`, `PID=2009131`, `3×64K --kv-unified + tree_075`)
- **Models registered:** `['glimmer-1.5-30b', 'inkling-2-mini']`
- **`math` (`17 * 29`):** **`148.7 tok/s`** (`'493'`, `draft=48/93`) *(+10.4 vs Phase 3 live `138.3`)*
- **`tool_call` (`read_file` JSON):** **`187.3 tok/s`** (`draft=80/145`, exact JSON)
- **`code_gen` (Python `OrderedDict` LRU):** **`179.6 tok/s`** (`draft=189/349` = `54.2%` accept)
- **Host / Memory:** `Max locked memory = unlimited`, **`MLOCK_WARNINGS=0`**, **`VRAM_FREE=1,372.11 MiB`**, `GTT_USED=37.09 MiB`, **`SWAP_DELTA=0.00 MiB`**

### Certified Phase 4 Benchmarks (`releases/phase4_opt4_rc1/` vs `phase3_opt3_rc1/`)
- **`IQ3_S` `3×64K` `DFlash-2` `A-B-B-A` Mean:** **`140.06 tok/s`** (`+4.60%` vs `133.91` P3, `5/5` bit-exact self-det):
  - `code_gen = 111.20` (`+11.69%`), `code_edit = 99.50` (`+38.25%`), `reason_low = 138.20` (`+0.23%`), `reason_med = 86.11` (`-0.15%`), **`json_structured = 265.30`** (`-3.13%` vs P3 unified/linear `273.86–275.15`).
- **`IQ3_S` `3×64K` `dual_16k`:** **`sum_tg = 95.43 tok/s`** (`+21.1%` vs P3 `78.83`), **`s1_itl_max = 131.22 ms`** (`p95 = 113.16 ms`), `s2_pp = 561.52`, `3/3` passkeys, `1,325.74 MiB` free min.
- **`IQ3_S` `soak_8k_sync` (true 2-slot active decode):** `167.49 tok/s` (non-unified) / `171.42 tok/s` (unified), `batch-slots=1, batch-n=7` confirmed optimal.
- **`IQ3_S` Burst Needles (`3×64K --kv-unified`):** `96K` (`87,479` tok) `3/3 @ 922.12 pp / 129.43 tg`, `112K` (`102,045` tok) `3/3 @ 894.04 pp / 149.00 tg`, `1,340.35 MiB` free min, `37.09 MiB` GTT.
- **`IQ3_S` `triple_48k_stress`:** `pass=True` (`3/3`), `1,583.88 MiB` loaded free, `1,337.91 MiB` free min, `37.09 MiB` GTT, `85.0°C` max.
- **`IQ3_S` `quality60` (`budget=3072`):** `58/60 @ 179.26 tok/s` (`coding 18/20`, `reasoning 20/20`, `tool_call 20/20`).
- **`IQ3_S` 60-Min Soak (`3×64K` unified + `tree_075`):** `160 cyc`, `0` err, `373/373` passkeys, **`21,361` tree forks / `4,809` `b1_wins` (`22.5%`)**, **`dual_sum_tg = 182.48 tok/s`** (`-0.15%` drift), `code_edit 91.88 → 94.15`, `json 260.00 → 259.19`, `-9.52 MiB` VRAM drift, `1,294.96 MiB` free min, `84.0°C` max, `c01` cold parity `True/True`, `-2.92 MiB` post-load swap drift.
- **`IQ3_XXS` Fallback (`2×64K`):** `A-B-B-A 150.64 → 148.44 tok/s` (`-1.46%`, `code_gen +6.40%`, `code_edit +2.06%`, **`json_structured -7.12%` (`272.86 → 253.41`)**), `dual_16k sum_tg = 149.26 tok/s` (`+8.5%`, `148.79 ms` ITL max, `2,684.3 MiB` free min).

---

## 4. Phase 5 Execution Order (`Tracks 5A → 5B → 5C → 5D`)

*Start with quick, low-risk **Track 5A** (~30–60 min) before **Track 5B** (sampling tree verify) and **Track 5C** (`fattn-tile` `kv_rows` kernel work).*

### Track 5A — Adaptive Fork Gate (`p2` + Slot EWMA Acceptance Length)
**Why:** In Phase 4, `tree_075` forked `~6` times on `json_structured`, truncating Branch 0 (`15 → 11`) on a `12.5`-tok/step workload (`IQ3_S`: `273.86 → 265.30`, `-3.13%`; `IQ3_XXS`: `272.86 → 253.41`, `-7.12%`).
1. Add opt-in CLI flags in `common/common.h`, `common/arg.cpp`, `common/speculative.cpp`, and `tools/server/server-context.cpp`:
   - `--spec-dflash-tree-min-p2 <float>` (default `0.0`): only fork at `m` when the rank-2 candidate softmax probability `p2[m] >= min_p2` (sweep `0.10, 0.15, 0.20, 0.25`).
   - `--spec-dflash-tree-ewma-cap <float>` (default `0.0`): skip tree forking for a slot when its EWMA accepted tokens per verify step exceeds `ewma_cap` (sweep `6.0, 8.0, 10.0`; note `json_structured` averages `~12.5`, `code_gen/code_edit` average `~3.3–5.0`).
2. Sweep on both **`IQ3_S` (`3×64K`)** and **`IQ3_XXS` (`2×64K`)** counterbalanced vs `releases/phase4_opt4_rc1/`.
3. **Go/No-Go:** Recover `json_structured` back to **`>= 273 tok/s`** (`IQ3_S`) and flip `IQ3_XXS` `A-B-B-A` from `-1.46%` to **`>= +1.0%`**, while keeping `code_gen >= 110`, `code_edit >= 98`, **`5/5` bit-exact self-determinism**, and `quality60 >= 58/60`. Revert cleanly if net win is `< +1.0%` vs Phase 4.

### Track 5B — 2-Branch Speculative Tree Verify for Probabilistic Sampling (`temp > 0`)
**Why:** Phase 4 tree verify is greedy-only (`!use_spec_rejection()`), so `reason_low` and `reason_med` (`temp = 0.6`) received **`0` forks**.
1. Design exact lossless rejection sampling on a 2-branch fork node inside `tools/server/server-context.cpp` & `common/speculative.cpp`:
   - Pass `result_tree` even when `slot.use_spec_rejection()` is true (still keep `result_q` for Branch 0 and add `result_tree_q` for Branch 1).
   - At the fork node `m_fork`, draw token `t` using standard speculative rejection sampling against Branch 0 (`q_0`). If accepted as `b0[m_fork]`, follow Branch 0 normally. If rejected, compute the **exact residual target distribution** `p_res = norm(max(0, p - q_0))` — wait: if `b1[0]` carries probability `q_1` from the `DFlash-2` distribution, verify exact mathematical losslessness (sample from `p_res` using fixed `slot.smpl` RNG; if drawn token matches `b1[0]`, continue rejection-sampling along Branch 1 using `result_tree_q`!).
   - Guarantee exact same marginal distribution as unspeculated sampling AND identical output for fixed seed on self-determinism tests.
2. Sweep `tree_p1` (`0.65..0.85`) on `reason_low` and `reason_med` (`temp = 0.6`) + 5-workload `dflash_sweep` (`IQ3_S`).
3. **Go/No-Go:** Require **`>= +3.0%` combined gain on `reason_low` + `reason_med`** (no regression on greedy `code_gen`/`code_edit`/`json_structured`), deterministic fixed-seed repeatability, and `quality60 >= 58/60` (plus a 10-trial `temp=0.6` math/reasoning sanity check). Revert cleanly if `< +3.0%` or distribution mismatch.

### Track 5C — RDNA 4 `fattn-tile.cuh` `kv_rows` Support (`auto_fkvr = true`)
**Why:** On AMD `gfx1201`, `ggml/src/ggml-cuda/fattn.cu:1045-1048` returns `BEST_FATTN_KERNEL_NONE` for `kv_rows`, forcing dense F16 `kq_mask` (`n_kv_used × n_ubatch × 2 B` — up to `192 MiB` worst case!) across fragmented unified multi-slot pools.
1. Inspect `ggml/src/ggml-cuda/fattn.cu:1044-1061`, `ggml/src/ggml-cuda/fattn-common.cuh:766-1071`, and `ggml/src/ggml-cuda/fattn-tile.cuh:773-1270` (note `bias_indexed` already has a `use_kv_rows` template parameter in `fattn-tile.cuh`!).
2. Implement/enable `use_kv_rows` in `fattn-tile.cuh` for RDNA 4 (`q8_0/q8_0`, `DKQ=DV=128`, non-`bias_indexed` unified KV).
3. Enforce:
   - Read-only Python `.hip_fatbin` ELF audit (**`0` spills / `0 B` private**).
   - `100%` `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` (plus all standard ops).
   - Measure VRAM reclamation (`vram_free_min` delta on `triple_48k_stress` and `96K`/`112K` burst needles) and multi-slot attention latency delta (`dual_16k`, `triple_48k`, `soak_8k_sync`).
   - Revert cleanly if slower or spills cannot be eliminated without redesign.

### Track 5D — 5-Gate Certification (`glimmer15-opt5-rc1`) & Release Prep
1. **Gate 1 (ELF):** Read-only Python `.hip_fatbin` audit (`0` spills / `0 B` private across all audited Glimmer + any new `fattn-tile` `kv_rows` kernels).
2. **Gate 2 (Correctness):** `test-backend-ops -b ROCm0` (`MUL_MAT`, `MUL_MAT_ID`, `TOP_K`, `SET_ROWS`, `RMS_NORM`, `SWIGLU`, `FLASH_ATTN_EXT`) + `test-chat` + `7/7` `test_baki_glimmer_budget.py`.
3. **Gate 3 (ABBAs & Memory):** Counterbalanced `A-B-B-A` vs immutable `releases/phase4_opt4_rc1/` (`IQ3_S` `3×64K` unified + `IQ3_XXS` `2×64K`), `dual_16k <= 180 ms` ITL, `triple_48k_stress` PASS (`>= 1,200 MiB` free), `96K`+`112K` burst needle `6/6`, `quality60 >= 58/60` (`>= 59/60` target!).
4. **Gate 4 (60-Min Guarded Soak):** `IQ3_S` `3×64K` unified (`q8_0/q8_0`, `--load-mode mmap+mlock --reasoning-budget 3072` + winning flags): `0` errors, `abort_reason = None`, `100%` passkeys, flat VRAM drift, flat post-load swap drift.
5. **Gate 5 (Export & Promotion Diff):** Stage `releases/phase5_opt5_rc1/`, export `patches/0001..*.patch` (`git am`-verified exact tree onto `471dec17aa`), write `runs/phase5/MANIFEST.json` + `handoff/PHASE5_REPORT.md` (with **UNAPPLIED** promotion diff from live `phase4_opt4_rc1`), update `README.md` & `CAMPAIGN_PLAN.md`, commit/push/tag `glimmer15-opt5-rc1`, verify BAKI GPU cleanly idle (`~57 MiB / suspended`).

---

## 5. Explicit Skip List (Already Exhausted / Proven Non-Bugs)
- **Track 4B `dual_16k` gap:** Proven zero kernel/co-batching bug (`soak_8k_sync = 168.2–171.4 tok/s`, clean `rocprofv3` `mul_mat_q_few_wmma`). Do NOT re-tune `--spec-draft-batch-slots/n` away from `1 / 7` (`p=24` spills to a 2nd WMMA wave, `+46%`).
- Further single-token `MMVQ` (`~412 GB/s`), `rms_norm` (`2.2%`), `fwht` (`0.8%`), `top_k` (`0.2%`) micro-tweaks.
- Unsloth `Q8_0` (`29.6 GB`), `NVFP4` (`16.4 GB`), or `UD-Q4_K_XL` (`15.7 GB`) on 16 GiB RX 9070.
- `LLAMA_DFLASH_VOCAB_MAP` shortlist, `--spec-dflash-adaptive` linear `{7,11,15}`, `DFlash-2` FFN `IQ4_NL`, backward DP on `DFlash-2` lattice (`+0.26%`), `rows_per_warp=32`, `k01_unroll=4`, `nthreads=1024`, `stream_k=true` at `J=128`, `dequant+hipBLAS` FP16 (`-15%..-62%`).
