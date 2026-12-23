# Phase 6 Handoff — `glimmer15-opt6` (3-Branch Tree Verify + In-Place `q8_0/q8_0` WMMA `kv_rows` + Draft Buffer Sizing + Quality `60/60`)

**Created:** 2026-12-23  
**Campaign Repo:** `https://github.com/anpao47/glimmer15-baki-opt` (`main`, Phase 5 tag **`glimmer15-opt5-rc1`** at `5eb7e66`)  
**Previous Phase:** [`handoff/PHASE5_REPORT.md`](../PHASE5_REPORT.md) (`runs/phase5/MANIFEST.json`)  
**Machine-Readable State:** [`state_phase6.json`](state_phase6.json)  
**Starting Prompt:** [`GOAL_PHASE6_PROMPT.md`](GOAL_PHASE6_PROMPT.md)

---

## 1. Provenance, Live Cutover & Immutable References

| Item | Value |
|---|---|
| **Local Workspace (`GYLF`)** | `/home/<user>/Projects/glimmer15-baki-opt` (`origin`: `https://github.com/anpao47/glimmer15-baki-opt.git`, branch `main`, Phase 5 tag `glimmer15-opt5-rc1` at `5eb7e66`) |
| **Target Host (`BAKI`)** | `ssh baki` (`<BAKI_HOST>`) — Ryzen 7 7800X3D (8c/16t Zen 4, AVX-512), `30 GiB` usable DDR5, SN850X 2 TB (`1.5T` free after Phase 5 cleanup: `46G → 32G` scratch, **`14 GiB` reclaimed**), **RX 9070 (`gfx1201`, `16,304 MiB`, PCIe 5.0 ×16)** |
| **BAKI Isolated Scratch** | `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt` |
| **Upstream `llama.cpp` Base** | `.../glimmer15-baki-opt/llama.cpp` pinned at **`471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5`**; Phase 5 branch **`glimmer15-opt5`** HEAD **`0162c99`** (`patches/0001..0034`, exact tree `1c28423499e592c1773bbf81750b2f181f1230c6`) |
| **Phase 6 Branch & Build Dir** | Create branch **`glimmer15-opt6`** off **`0162c99`**; build in **`build-hip-opt6/`** (`-DLLAMA_BUILD_TESTS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`) |
| **Immutable References (DO NOT TOUCH)** | • **Live Phase 5 release:** `.../releases/phase5_opt5_rc1/` (`llama-server` SHA `3f99a5dc…`, `libggml-hip.so.1.3.0` SHA `cf4c1601…`, `10/10 OK`)<br>• **Rollback releases:** `phase4_opt4_rc1/`, `phase3_opt3_rc1/`, `phase2_opt2_rc1/`, `phase1_opt1_rc1/`<br>• **Stock baselines / prev build:** `build-hip/`, `build-vk/`, `build-hip-opt5/` *(superseded `build-hip-opt1..4` cleaned up)* |
| **Live `llama-swap` (`:8000`)** | `~/.config/llama-swap/config.yaml` (`fleet-inference.service`, `vm.swappiness=10`, unit has `LimitMEMLOCK=infinity`) serves **`glimmer-1.5-30b`** via `/home/<user>/.local/bin/run-fleet-glimmer` → **`phase5_opt5_rc1`**, **`IQ3_S`**, **`-np 3 -c 196608 --kv-unified -ctk q8_0 -ctv q8_0`**, `--spec-dflash-tree-p1 0.75 --spec-dflash-tree-branch-len 4 --spec-dflash-tree-max-depth 4 --spec-dflash-tree-ewma-cap 10.0 --spec-dflash-tree-sampling 1`, `--spec-draft-batch-slots 1 --spec-draft-batch-n 7`, `--load-mode mmap+mlock`, `140/64/decode-prio=1`, `--reasoning-budget 3072`, `ttl: 600`. Rollback launchers: `run-fleet-glimmer.bak.phase4`, `.bak.phase3`, `.bak.phase2`, `.bak.phase1`. |
| **Active Models (`27 GiB`)** | • Primary: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (`13G`, SHA `646f88d3…`)<br>• Fallback: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`12G`, SHA `744d7b43…`)<br>• Draft: `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.8G`, SHA `06617fd2…`)<br>*(Retired `Magnitude-QAD-IQ3_XXS` & `dflash-Q4_K` cleaned up)* |

> [!NOTE]
> Live `PID 2549367` showed `Max locked memory = 8388608 bytes` (user-level systemd hard `RLIMIT_MEMLOCK` ceiling despite `LimitMEMLOCK=infinity` in `fleet-inference.service`). `MLOCK_WARNINGS=0` and `SWAP_DELTA=-1.59 MiB` during smoke, so this is non-blocking, but worth noting if you later raise `/etc/security/limits.d/` for `mlock`.

---

## 2. Hard Safety & Engineering Invariants

1. **Zero changes to live serving during Phase 6 dev:** NEVER modify `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.local/bin/run-fleet-glimmer`, `/home/<user>/.local/bin/run-fleet-inkling`, `/home/<user>/.config/systemd/user/fleet-inference.service`, `releases/phase1..5/`, `inkling2-baki-starter-kit/`, `~/.local/share/baki-inkling2/`, `build-hip/`, `build-vk/`, or `build-hip-opt5/`. Only read-only reuse `toolchain/cmake` and `toolchain/rocm-10.3.0a20261126`.
2. **Test isolation & GPU guards:** Bind test servers strictly to `127.0.0.1:8092`. Run `python3 scripts/baki_guard.py preflight` before every GPU run (confirm `llama-swap` is idle!). Abort at junction `>= 98°C` or free VRAM `< 512 MiB`. Confirm clean idle recovery (`~57 MiB` `suspended`).
3. **Compiler & parity discipline:**
   - Every new/modified `gfx1201` kernel MUST pass read-only Python `.hip_fatbin` ELF audit (**`0` real spills / `0 B` private**; NEVER run `llvm-objcopy`!).
   - `100%` `test-backend-ops -b ROCm0` (`MUL_MAT,MUL_MAT_ID,TOP_K,SET_ROWS,RMS_NORM,SWIGLU,FLASH_ATTN_EXT`) + `test-chat` (cwd=`llama.cpp`) + `7/7` `test_baki_glimmer_budget.py`.
   - Counterbalanced `A-B-B-A`s vs immutable `releases/phase5_opt5_rc1/` (`IQ3_S` primary + `IQ3_XXS` regression). Revert regressions cleanly.
4. **Git discipline:** Never push to external upstream `llama.cpp` remotes; export `patches/0001..*.patch` (`git am`-verified exact tree onto `471dec17aa`); never commit `.csv`, `.log`, `.db`, binaries, or secrets.

---

## 3. Verified Phase 5 Baselines (`releases/phase5_opt5_rc1/`, `GSQ-RCO IQ3_S`)

### Live Cutover Smoke (`llama-swap` `<BAKI_HOST>:8000`, `PID=2549367`, `3×64K --kv-unified + ewma_cap=10.0 + tree_sampling=1`)
- **Models registered:** `['glimmer-1.5-30b', 'inkling-2-mini']`
- **`math` (`17 * 29`):** **`137.6 tok/s`** (`'493'`, `draft=49/108`)
- **`tool_call` (`read_file` JSON):** **`253.4 tok/s`** (`draft=74/101`, exact JSON) *(+35.3% vs Phase 4 live `187.3`)*
- **`code_gen` (Python `OrderedDict` LRU):** **`234.4 tok/s`** (`draft=152/236` = **`64.4%`** accept) *(+30.5% vs Phase 4 live `179.6`)*
- **Host / Memory:** `VRAM_FREE=1,329.55 MiB`, `GTT_USED=37.09 MiB`, `SWAP_DELTA=-1.59 MiB`, **`MLOCK_WARNINGS=0`**

### Certified Phase 5 Benchmarks (`releases/phase5_opt5_rc1/` vs `phase4_opt4_rc1/`)
- **`IQ3_S` `3×64K` `DFlash-2` `A-B-B-A` Mean:** **`149.26 tok/s`** (`+6.25%` vs `140.48` P4, `5/5` bit-exact self-det):
  - `code_gen = 111.69` (`+0.04%`), `code_edit = 99.69` (`+0.01%`), **`reason_low = 146.03` (`+5.48%`)**, **`reason_med = 114.59` (`+32.90%`)**, **`json_structured = 274.32` (`+2.97%`)**.
- **`IQ3_S` `3×64K` `dual_16k`:** **`sum_tg = 111.10 tok/s`** (`+16.4%` vs P4 `95.43`), **`s1_itl_max = 143.12 ms`** (`p95 = 112.25 ms`), `1,325.83 MiB` free min, `37.09 MiB` GTT.
- **`IQ3_S` Burst Needles (`3×64K --kv-unified`):** `96K` `3/3 @ 921.05 pp / 128.15 tg`, `112K` `3/3 @ 892.93 pp / 145.05 tg`, `1,340.36 MiB` free min, `37.10 MiB` GTT.
- **`IQ3_S` `triple_48k_stress`:** `pass=True` (`3/3`), `1,584.12 MiB` loaded free, `1,334.21 MiB` free min, `37.09 MiB` GTT, `86.0°C` max.
- **`IQ3_S` `quality60` (`budget=3072`):** `58/60 @ 181.39 tok/s` (`coding 18/20`, `reasoning 20/20`, `tool_call 20/20`; same 2 coding failures as Phase 4: `hard_code_interval_subtract`, `hard_code_json_flatten`).
- **`IQ3_S` 60-Min Soak:** `162 cyc`, `0` err, `378/378` passkeys, **`27,592` tree forks / `6,771` `b1_wins` (`24.5%`)**, `dual_sum_tg 180.07 → 180.13 (+0.03%)`, `dual_itl_max` med `99.75` / p95 `148.39` / **max `175.63 ms`**, `-10.41 MiB` VRAM drift (`1,293.48` min), `gtt_max 37.09 MiB`, `swap_delta +5.66 MiB`, `86.0°C` max.
- **`IQ3_XXS` Fallback (`2×64K` unified):** `A-B-B-A 147.01 → 152.58 tok/s` (**`+3.78%`**, **`json_structured +11.95%`**, `5/5` self-det), `dual_16k sum_tg = 143.63` (`157.05 ms` max ITL, `2,685.63 MiB` free min).

---

## 4. Phase 6 Execution Order (`Tracks 6A → 6B → 6C → 6D`)

### Track 6A — Speculative Tree Extensions & Probabilistic Sampling Evaluation *(Quick Win)*
**Why:** In Phase 5's 60-min soak, Branch 1 won **`24.5%`** of `27,592` forks. On 10-trial paired-seed `temp=0.6`, `--spec-draft-sampling probabilistic` (`pr_075`) hit `130.14 tok/s` (`+7.85%` vs `gm_lin`) vs `gm_075`'s `128.37 tok/s` (`+6.39%`) and passed cold-cache 512-tok determinism.
1. **3-branch shallow fork (opt-in, `<= 15` draft nodes total):**
   - Add `--spec-dflash-tree-p3-min` / `--spec-dflash-tree-branches` (`2` default, `3` opt-in) to fork a 3rd rank-3 branch at `m_fork` (e.g., `L0=9, L1=3, L2=3`, total `15` nodes; scratch seqs `n_parallel+i` and `2*n_parallel+i` under `kv_unified`).
   - Test on `IQ3_S` `3×64K` unified (`dflash_sweep`, `10`-trial paired-seed `temp=0.6`, `dual_16k`).
2. **Evaluate `--spec-draft-sampling probabilistic` (`pr_075`):**
   - Run full `quality60`, `A-B-B-A` vs `gm_075`, and `IQ3_XXS` check. Only adopt if clearly better (`>= +1.5%` on `reason_low+reason_med` AND `quality60 >= 58/60`, zero greedy regression).
3. **Go/No-Go:** Keep 3-branch fork only if `>= +1.5%` net gain over Phase 5 (`>= 151.5 tok/s`) with `5/5` self-det and `quality60 >= 58/60`; otherwise revert cleanly.

### Track 6B — In-Place `q8_0/q8_0` RDNA 4 WMMA `fattn-mma-f16` `kv_rows` + Draft Compute Buffer Sizing *(Architectural Win)*
**Why:** Track 5C proved BOTH halves separately:
- `5C-1` (in-place `q8_0/q8_0` `fattn-tile` `kv_rows`) cut target `ROCm0 compute buffer` by **`-88.42 MiB`** (`446.01 → 357.59 MiB`) and lifted `triple_48k vram_free_min` **`+41.23 MiB`** (`1,337.91 → 1,379.14 MiB`), but lacked WMMA speed for `Q->ne[1] >= 16`.
- `5C-2` (hybrid `MMA_F16` + tile `kv_rows`) lifted `dual_16k` to **`125.01 sum_tg`** (`130.09 ms` ITL max) and kept `96K`/`112K` prefill (`914.5/879.5 pp`), *but* `need_f16_K/V` scratch erased 100% of the VRAM win (`448.34 MiB`) and worsened `(nc2=8, nc1=8)` spill (`188 B/51v → 340 B/85v`).
- Meanwhile, **`ctx_dft` independently reserves `454.17 MiB` compute buffer** on top of target!
1. Audit `ctx_dft`'s `454.17 MiB` `sched_reserve` (`-lv 4` tensor breakdown) — identify the largest buffer(s) (e.g., `ubatch` / `lm_head` / selector scratch) and reclaim needless headroom.
2. Implement an **in-place `q8_0/q8_0` tile loader for RDNA 4 WMMA `fattn-mma-f16`** (`DKQ=DV=128`, `ncols2=8`, `use_kv_rows=true`, NO `K_f16`/`V_f16` scratch allocation!).
3. Enforce:
   - Read-only Python `.hip_fatbin` ELF audit (**`0` spills / `0 B` private**).
   - `100%` `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` (`4,900/4,900`+).
   - **Go/No-Go:** Measurable peak VRAM gain (**`>= +80 MiB`** `vram_free_min` vs Phase 5 `1,334.21 MiB` on `triple_48k_stress` / `1,340.36 MiB` on `96K`/`112K`) AND neutral-or-better throughput (`96K/112K pp >= 890`, `dual_16k sum_tg >= 111`, `dflash_sweep >= 149`).

### Track 6C — Quality Audit (`58/60 → 60/60`)
Both Phase 4 and Phase 5 failed the exact same 2 coding items (both finished cleanly with `stop`, well under budget):
- `hard_code_interval_subtract` (`384` tok, assertion mismatch on `merge_and_subtract([[1,5],[3,7],[10,12]], [[2,4],[6,11]])`)
- `hard_code_json_flatten` (`1,091` tok, `assert flatten_dict({}) == {} and unflatten_dict({}) == {}`)
1. Inspect full model outputs + prompts in `runs/phase5/cert/quality60_iq3s_opt5.json`.
2. Determine if these are edge-case reasoning slips (solvable via prompt/effort/sampling in `baki-glimmer-budget`) or `IQ3_S` quantization sensitivity (note: if Track 6B frees `>= 100–250 MiB` VRAM, selective higher-precision layer/tensor check is feasible).
3. **Go/No-Go:** Reach **`59–60/60`** without regressing `reasoning` (`20/20`), `tool_call` (`20/20`), or decode speed.

### Track 6D — 5-Gate Certification (`glimmer15-opt6-rc1`) & Release Prep
1. Stage immutable `releases/phase6_opt6_rc1/bin/` + `candidate_bin_SHA256SUMS` (with **`bin/` prefixes** matching `run-fleet-glimmer`!).
2. **Gate 1 (ELF):** Read-only Python `.hip_fatbin` audit (`0` spills / `0 B` private).
3. **Gate 2 (Correctness):** `test-backend-ops -b ROCm0` (`MUL_MAT,MUL_MAT_ID,TOP_K,SET_ROWS,RMS_NORM,SWIGLU,FLASH_ATTN_EXT`) + `test-chat` + `7/7` `test_baki_glimmer_budget.py`.
4. **Gate 3 (ABBAs & Stress):** Counterbalanced `A-B-B-A` vs immutable `releases/phase5_opt5_rc1/` (`IQ3_S` `3×64K` + `IQ3_XXS` `2×64K`, `5/5` self-det), `dual_16k <= 180 ms` ITL, `triple_48k_stress` PASS, `96K`+`112K` burst needles `6/6`, `quality60 >= 58/60` (`59–60/60` target!).
5. **Gate 4 (60-Min Guarded Soak):** `IQ3_S` `3×64K` unified (`mmap+mlock`, `budget=3072` + winning flags): `0` err, `abort_reason = None`, `100%` passkeys, flat VRAM & swap drift.
6. **Gate 5 (Export & Promotion Diff):** Export `patches/0001..*.patch` (`git am`-verified exact tree onto `471dec17aa`), write `runs/phase6/MANIFEST.json` + `handoff/PHASE6_REPORT.md` (with **UNAPPLIED** promotion diff from live `phase5_opt5_rc1`), update `README.md` & `CAMPAIGN_PLAN.md`, commit/push/tag `glimmer15-opt6-rc1`, verify BAKI idle (`~57 MiB / suspended`).

---

## 5. Explicit Skip List (Already Proven No-Go / Non-Bugs)
- **Tile-only `fattn-tile` `kv_rows` for prefill/verify (`5C-1`):** `-42%` `112K` prefill, `-11.8%` `dual_16k`.
- **F16-scratch `MMA_F16` `kv_rows` (`5C-2`):** `K_f16/V_f16` scratch erases `-88.42 MiB` `kq_mask` saving (`448.34` vs `446.01 MiB`) and spills `340 B/85v` on `(nc2=8, nc1=8)`.
- **`--spec-dflash-tree-min-p2` (`0.10..0.25`):** Regresses `code_edit` (`99.50 → 77.38`) and leaves `4–6` forks on `json_structured` (superseded by `--spec-dflash-tree-ewma-cap 10.0`).
- **Track 4B `dual_16k` re-tuning away from `batch-slots=1 / batch-n=7`** (`p=24` spills to a 2nd WMMA wave).
- Further single-token `MMVQ`, `rms_norm`, `fwht`, `top_k` micro-tweaks; Unsloth `Q8_0/NVFP4/UD-Q4_K_XL` on 16 GiB; backward DP on `DFlash-2` lattice (`+0.26%`); `dequant+hipBLAS` FP16 (`-15%..-62%`).
