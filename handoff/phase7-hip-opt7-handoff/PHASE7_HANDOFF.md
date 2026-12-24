# Phase 7 Handoff — `glimmer15-opt7` (Quality `60/60` + `112K` Prefill Polish + Upstream Rebase + Conditional `3×80K`/`4×48K`)

**Created:** 2026-12-23  
**Campaign Repo:** `https://github.com/anpao47/glimmer15-baki-opt` (`main`, Phase 6 tag **`glimmer15-opt6-rc1`** at `949884e`)  
**Previous Phase:** [`handoff/PHASE6_REPORT.md`](../PHASE6_REPORT.md) (`runs/phase6/MANIFEST.json`)  
**Machine-Readable State:** [`state_phase7.json`](state_phase7.json)  
**Starting Prompt:** [`GOAL_PHASE7_PROMPT.md`](GOAL_PHASE7_PROMPT.md)

---

## 1. Provenance, Live Cutover & Immutable References

| Item | Value |
|---|---|
| **Local Workspace (`GYLF`)** | `/home/<user>/Projects/glimmer15-baki-opt` (`origin`: `https://github.com/anpao47/glimmer15-baki-opt.git`, branch `main`, Phase 6 tag `glimmer15-opt6-rc1` at `949884e`) |
| **Target Host (`BAKI`)** | `ssh baki` (`<BAKI_HOST>`) — Ryzen 7 7800X3D (8c/16t Zen 4, AVX-512), `30 GiB` usable DDR5, SN850X 2 TB (`1.5T` free), **RX 9070 (`gfx1201`, `16,304 MiB`, PCIe 5.0 ×16)** |
| **BAKI Isolated Scratch** | `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt` |
| **Upstream `llama.cpp` Base** | `.../glimmer15-baki-opt/llama.cpp` pinned at **`471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5`**; Phase 6 branch **`glimmer15-opt6`** HEAD **`8b4e7ff`** (`patches/0001..0036`, exact tree `19f2bd6c771d2bd06235fed8722c76ed2029cce4`) |
| **Phase 7 Branch & Build Dir** | Create branch **`glimmer15-opt7`** (rebased onto newer upstream `llama.cpp` in Track 7C, or branched off `8b4e7ff` during Tracks 7A/7B); build in **`build-hip-opt7/`** (`-DLLAMA_BUILD_TESTS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_NATIVE=ON -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" -DCMAKE_BUILD_TYPE=Release`) |
| **Immutable References (DO NOT TOUCH)** | • **Live Phase 6 release:** `.../releases/phase6_opt6_rc1/` (`174M`, `llama-server` SHA `c8077001…`, `libggml-hip.so.1.3.0` SHA `7fd693c3…`, `10/10 OK`)<br>• **Rollback releases:** `phase5_opt5_rc1/` (`164M`), `phase4_opt4_rc1/` (`164M`), `phase3_opt3_rc1/` (`164M`), `phase2_opt2_rc1/` (`163M`), `phase1_opt1_rc1/` (`291M`)<br>• **Stock baselines:** `build-hip/` (`403M`), `build-vk/` (`463M`) *(superseded `build-hip-opt5/` [`429M`] & `build-hip-opt6/` [`448M`] may be retired ONLY in Track 7C after `build-hip-opt7/` succeeds)* |
| **Live `llama-swap` (`:8000`)** | `~/.config/llama-swap/config.yaml` (`fleet-inference.service`, `vm.swappiness=10`, unit has `LimitMEMLOCK=infinity`) serves **`glimmer-1.5-30b`** via `/home/<user>/.local/bin/run-fleet-glimmer` → **`phase6_opt6_rc1`**, **`IQ3_S`**, **`-np 3 -c 196608 --kv-unified -ctk q8_0 -ctv q8_0`**, `--spec-dflash-tree-p1 0.75 --spec-dflash-tree-branch-len 4 --spec-dflash-tree-max-depth 4 --spec-dflash-tree-ewma-cap 10.0 --spec-dflash-tree-sampling 1`, `--spec-draft-batch-slots 1 --spec-draft-batch-n 7`, `--load-mode mmap+mlock`, `140/64/decode-prio=1`, `--reasoning-budget 3072`, `ttl: 600`. Rollback launchers: `run-fleet-glimmer.bak.phase5`, `.bak.phase4`, `.bak.phase3`, `.bak.phase2`, `.bak.phase1`. |
| **Active Models (`27 GiB`)** | • Primary: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (`13G`, SHA `646f88d3…`)<br>• Fallback: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`12G`, SHA `744d7b43…`)<br>• Draft: `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.8G`, SHA `06617fd2…`) |

---

## 2. Hard Safety & Engineering Invariants

1. **Zero changes to live serving during Phase 7 dev:** NEVER modify `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.local/bin/run-fleet-glimmer`, `/home/<user>/.local/bin/run-fleet-inkling`, `/home/<user>/.config/systemd/user/fleet-inference.service`, `releases/phase1..6/`, `inkling2-baki-starter-kit/`, `~/.local/share/baki-inkling2/`, `~/.hermes/plugins/`, `build-hip/`, or `build-vk/`. Only read-only reuse `toolchain/cmake` and `toolchain/rocm-10.3.0a20261126`.
2. **Test isolation & GPU guards:** Bind test servers strictly to `127.0.0.1:8092`. Run `python3 scripts/baki_guard.py preflight` before every GPU run (confirm `llama-swap` is idle — never kill a live request!). Pass `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 --device ROCm0`. Abort at junction `>= 98°C` or free VRAM `< 512 MiB`. Confirm clean idle recovery (`~57 MiB` `suspended`). Never compile concurrently with GPU benchmarks.
3. **Compiler & parity discipline:**
   - Every new/modified `gfx1201` kernel MUST pass read-only Python `.hip_fatbin` ELF audit (**`0` real spills / `0 B` private**; NEVER run `llvm-objcopy`!).
   - `100%` `test-backend-ops -b ROCm0` (`MUL_MAT,MUL_MAT_ID,TOP_K,SET_ROWS,RMS_NORM,SWIGLU,FLASH_ATTN_EXT`) + `test-chat` (cwd=`llama.cpp`) + `7/7` `test_baki_glimmer_budget.py`.
   - Counterbalanced `A-B-B-A`s vs immutable `releases/phase6_opt6_rc1/` (`IQ3_S` primary + `IQ3_XXS` regression). Revert regressions cleanly.
4. **Git discipline:** Never push to external upstream `llama.cpp` remotes; export `patches/0001..*.patch` (`git am`-verified exact tree onto pinned upstream SHA); include `bin/` prefixes in `candidate_bin_SHA256SUMS`; never commit `.csv`, `.log`, `.db`, binaries, or secrets.

---

## 3. Verified Phase 6 Baselines (`releases/phase6_opt6_rc1/`, `GSQ-RCO IQ3_S`)

### Live Cutover Smoke (`llama-swap` `<BAKI_HOST>:8000`, `PID=4056891`, `3×64K --kv-unified`)
- **Models registered:** `['glimmer-1.5-30b', 'inkling-2-mini']`
- **Verified exe:** `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt/releases/phase6_opt6_rc1/bin/llama-server`
- **`math` (`17 * 29`):** **`197.7 tok/s`** (`'493'`, `pred=73`, `draft=65/101`) *(vs Phase 5 live `137.6`)*
- **`tool_call` (`read_file` JSON):** **`161.3 tok/s`** (`pred=304`, `draft=259/525`, exact JSON)
- **`code_gen` (Python `OrderedDict` LRU):** **`133.8 tok/s`** (`pred=943`, `draft=783/1932`)
- **Host / Memory:** **`VRAM_FREE=1,488.79 MiB`** *(+159.24 MiB vs Phase 5 live `1,329.55`!)*, `GTT_USED=37.09 MiB`, `SWAP_DELTA=0.00 MiB`, **`MLOCK_WARNINGS=0`**

### Certified Phase 6 Benchmarks (`releases/phase6_opt6_rc1/` vs `phase5_opt5_rc1/`)
- **`IQ3_S` `3×64K` `triple_48k_stress`:** `pass=True` (`3/3`), `1,674.17 MiB` loaded free, **`1,452.06 MiB` free min** (`+117.85 MiB` vs P5 `1,334.21`), `pp=807.60/443.47/952.97`, `37.09 MiB` GTT, `85.0°C` max.
- **`IQ3_S` Burst Needles (`96K` / `112K`):** `6/6` PASS — `96K: 897.81 pp / 140.85 tg`, `112K: 861.40 pp / 158.04 tg`, **`1,457.42 MiB` free min** (`+117.06 MiB` vs P5 `1,340.36`), `37.09 MiB` GTT.
- **`IQ3_S` `dual_16k`:** `sum_tg = 95.39`, **`s1_itl_max = 129.58 ms`** (`p95 = 114.17 ms`, `-13.54 ms` vs P5 `143.12`), **`1,448.86 MiB` free min** (`+123.03 MiB`), `37.09 MiB` GTT.
- **`IQ3_S` `DFlash-2` `A-B-B-A` (5 prompts):** `148.97 → 138.43 tok/s` (`-7.08%`, greedy trajectory acceptance variance; `5/5` self-det, `code_gen +0.37%`, **`+117.00 MiB` free VRAM**: `1,333.49 → 1,450.49`).
- **`IQ3_S` `quality60` (`budget=3072`):** `58/60 (96.7%) @ 180.69 tok/s` (`coding 18/20`, `reasoning 20/20`, `tool_call 20/20`, `1,465.04 MiB` free min; failed `hard_code_expr_eval`, `hard_code_interval_subtract`; `hard_code_json_flatten` passed). Track 6C 3-item diag: `IQ3_S medium` (`temp=0.0` and `temp=0.6, top_p=0.95, seed=42`) passed `expr_eval` + `json_flatten` (`2/3`, `59/60`-equivalent).
- **`IQ3_S` 60-Min Soak:** **`173` cycles** (`+6.8%` vs P5 `162`), `3,609.55 s`, `0` err, `403/403` passkeys, `24,009` forks / `4,975` `b1_wins` (`20.7%`), `code_edit 119.94→118.39` (`+25%` vs P5), `json 268.34→268.29` (`+3.0%`), `reason 144.89→143.29` (`+0.7%`), `dual_sum_tg 182.79→181.92` (`+1.3%`), **`dual_itl_max` med `95.95` / p95 `96.51` (`-35.0%` vs P5 `148.39`) / max `179.10 ms`**, **`vram_free_min 1,415.05 MiB`** (`+121.57 MiB` vs P5), `-10.15 MiB` drift, `gtt_max 37.09 MiB`, `swap_delta +5.88 MiB`, `87.0°C` max.
- **`IQ3_XXS` Fallback (`2×64K` unified):** `A-B-B-A 152.47 → 143.68` (`code_gen +23.39%`, `json +0.24%`, `5/5` self-det, **`+128.35 MiB` free VRAM**: `2,692.41 → 2,820.76`), `dual_16k sum_tg = 145.58` (`+1.95` vs P5), **`152.66 ms` max ITL**, **`2,819.99 MiB` free min** (`+134.36 MiB`).

---

## 4. Phase 7 Execution Order (`Tracks 7A → 7B → 7C → 7D [Conditional] → 7E`)

### Track 7A — Quality Push (`58/60 → 59–60/60`) *(Item 2)*
Track 6C showed the remaining failures (`hard_code_interval_subtract`, `hard_code_expr_eval`, `hard_code_json_flatten`) are minor edge-case slips at `reasoning_effort=low`, and `reasoning_effort=medium` + `temp=0.6, top_p=0.95` already lifts `expr_eval` + `json_flatten` to PASS (`59/60`-equivalent).
1. **Path 7A-1 — Selective Higher-Precision Hybrid Quant (using `+120 MiB` freed by Phase 6):**
   - Check whether BF16/FP16 source weights (e.g., `ISTA-DASLab/Muse-Glimmer-1.5-30B` or compatible HF repo) can be acquired cleanly within BAKI disk/network limits to bump sensitive attention / `ffn_down` tensors from `IQ3_S` to `IQ4_XS`/`Q4_K` (keep `BF16` embeddings and target `vram_free_min >= 1,200 MiB` on `3×64K` unified!).
   - If source weights are unavailable or too large for the budget, document cleanly and focus on Path 7A-2.
2. **Path 7A-2 — `baki-glimmer-budget` Policy & Sampling (repo only during dev):**
   - Test an opt-in or targeted coding-turn policy in `plugins/baki-glimmer-budget/` (NEVER touch live `~/.hermes/plugins/` during dev) verified with `scripts/test_baki_glimmer_budget.py` (`7/7`+ tests).
   - Investigate `hard_code_interval_subtract` (`list` vs `tuple` output contract slip across all efforts).
3. **Go/No-Go:** Target **`59–60/60`** on `quality60` without regressing `reasoning (20/20)`, `tool_call (20/20)`, or decode throughput. **Record exact post-7A peak `vram_free_min_mib` on `triple_48k_stress` / `burst_needle` — this gates Track 7D!**

### Track 7B — `112K` Prefill Polish (`861.40 → 900+ tok/s`) *(Item 3)*
Target the remaining `-3.4%` single-request `112K` prefill gap (`861.40` vs Phase 5 `892.93 tok/s`) in `ggml/src/ggml-cuda/fattn-mma-f16.cuh` / `fattn-common.cuh`:
1. **Option 7B-1:** Enable swizzled LDS writes (`swz=true`) for `flash_attn_load_tile_dequant` (`Q8_0` → `half2`) to eliminate LDS bank conflicts on WMMA `load_ldmatrix` reads.
2. **Option 7B-2:** Evaluate a small bounded (`<= 16 MiB`) chunked FP16 K/V prefill staging tile strictly for large `Q->ne[1] >= 128` prefill while keeping pure in-place `Q8_0/Q8_0` for verify/decode.
3. **Go/No-Go:** `0` real spills / `0 B` private across all `12/12` `Q8_0/Q8_0` WMMA kernels, `100%` `FLASH_ATTN_EXT`, **`96K/112K pp >= 900 / >= 890 tok/s`**, `triple_48k` prefill neutral-or-better, and **`>= +100 MiB` free VRAM vs Phase 5**. Revert cleanly if regressive or neutral.

### Track 7C — Upstream `llama.cpp` Rebase & Build Maintenance *(Item 4)*
1. Fetch upstream `llama.cpp` `master` (currently pinned at `471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5`) and create branch **`glimmer15-opt7`** off the new pinned upstream commit SHA (NEVER push to any external upstream remote!).
2. Replay `patches/0001..0036.patch` (+ accepted Track 7A/7B commits) cleanly onto the new base. Drop any patch superseded by upstream and record the exact upstream commit SHA.
3. Build in **`build-hip-opt7/`** (`-DLLAMA_BUILD_TESTS=ON`). Verify:
   - Gate 1 ELF audit (`0` real spills / `0 B` private across all custom kernels).
   - Gate 2 (`100%` `test-backend-ops -b ROCm0` + `test-chat`).
   - Counterbalanced `A-B-B-A` vs immutable `releases/phase6_opt6_rc1/` (`IQ3_S` `3×64K` + `IQ3_XXS` `2×64K`, `5/5` self-det).
4. **Safe Maintenance Cleanup:** Once `build-hip-opt7/` is verified working, optionally remove superseded `build-hip-opt5/` (`429M`) and `build-hip-opt6/` (`448M`). Strictly preserve `releases/phase1..6/`, `build-hip/`, and `build-vk/`.

### Track 7D — Conditional Context / Slot Capacity Expansion (`3×80K` / `4×48K`) *(Item 1)*
> [!IMPORTANT]
> **Explicit Headroom Gate:** Run Track 7D **ONLY IF** post-Track-7A/7B `3×64K` unified peak stress (`triple_48k_stress` / `burst_needle`) still has **`vram_free_min >= 1,400 MiB`** (`>= +200 MiB` margin above the `1,200 MiB` safety floor). If Track 7A's hybrid quant consumed the freed headroom (`vram_free_min < 1,400 MiB`), **SKIP Track 7D cleanly** and record `"deferred: headroom consumed by Track 7A quality push"`.

If headroom permits, evaluate:
1. **`3×80K` unified** (`-np 3 -c 245760 --kv-unified -ctk q8_0 -ctv q8_0`): loaded free, `triple_48k_stress` (plus `triple_64k` / `128K` burst needle if safe), `vram_free_min >= 1,200 MiB`, `GTT < 100 MiB`, zero decode/ITL regression.
2. **`4×48K` unified** (`-np 4 -c 196608 --kv-unified -ctk q8_0 -ctv q8_0`): 4-slot concurrency stability, ITL tail `<= 180 ms`, `vram_free_min >= 1,200 MiB`.
- Adopt a new context/slot profile only if every memory, GTT, thermal, passkey, and ITL gate passes; otherwise retain `3×64K` (`196,608`).

### Track 7E — 5-Gate Certification (`glimmer15-opt7-rc1`) & Release Prep
1. Stage immutable `releases/phase7_opt7_rc1/bin/` + `bin/`-prefixed `candidate_bin_SHA256SUMS` (10-artifact set including `libllama-bench-impl.so`).
2. **Gate 1 (ELF):** Read-only Python `.hip_fatbin` audit (`0` real spills / `0 B` private).
3. **Gate 2 (Correctness):** `test-backend-ops -b ROCm0` (`MUL_MAT,MUL_MAT_ID,TOP_K,SET_ROWS,RMS_NORM,SWIGLU,FLASH_ATTN_EXT`) + `test-chat` + `7/7`+ `test_baki_glimmer_budget.py`.
4. **Gate 3 (ABBAs & Stress):** Counterbalanced `A-B-B-A` vs immutable `releases/phase6_opt6_rc1/` (`IQ3_S` + `IQ3_XXS`, `5/5` self-det), `dual_16k <= 180 ms` ITL, `triple_48k_stress` PASS, `96K`+`112K` burst needles `6/6` (plus new capacity stress if Track 7D promoted), `quality60 >= 58/60` (`59–60/60` target).
5. **Gate 4 (60-Min Guarded Soak):** `IQ3_S` unified (`mmap+mlock`, `budget=3072` + winning flags): `0` err, `abort_reason = None`, `100%` passkeys, flat VRAM & swap drift, `junction_max < 98°C`.
6. **Gate 5 (Export & Promotion Diff):** Export `patches/0001..*.patch` (`git am`-verified exact tree onto the pinned upstream SHA), write `runs/phase7/MANIFEST.json` + `handoff/PHASE7_REPORT.md` (with **UNAPPLIED** promotion diff from live `phase6_opt6_rc1`), update `README.md` & `CAMPAIGN_PLAN.md`, commit/push/tag `glimmer15-opt7-rc1`, verify BAKI idle (`~57 MiB / suspended`).

---

## 5. Explicit Skip List (Already Proven No-Go / Non-Bugs)
- **3-branch shallow speculative tree fork (`<= 15` nodes, Track 6A):** Branch 0 truncation (`15 → 8–9`) regressed `code_edit` (`-13%..-19%`); best `146.44` vs `b2_sanity 148.99`.
- **`--spec-draft-sampling probabilistic` (`pr_075`, Track 6A):** `+0.03%` uncontended `A-B-B-A`, `quality60 58/60 @ 177.62` (`-3.77` vs Phase 5 `181.39`).
- **DFlash-2 `layer_inp_dev` in `BF16` or `F16` (Track 6B-1):** Measurable acceptance drop (`reason_med -4.4% / -2.35%`); keep lossless `GGML_TYPE_F32`.
- **Draft KV in `q8_0/q8_0` (`-ctkd q8_0 -ctvd q8_0`, Track 6B-2):** `reason_med` acceptance dropped `0.3542 → 0.3038`; keep lossless `f16/f16`.
- **`F16/F16` `fattn-tile` `kv_rows` fallback on DFlash draft model (Track 6B-2):** Uses FP16 accumulators; keep `F16` WMMA (FP32 accumulators) for `ctx_dft`.
- **Tile-only `fattn-tile` `kv_rows` for prefill/verify (`5C-1`):** `-42%` `112K` prefill, `-11.8%` `dual_16k`.
- **F16-scratch `MMA_F16` `kv_rows` (`5C-2`):** Erases `-88 MiB` saving and spills `340 B/85v`.
- **`--spec-dflash-tree-min-p2` (`0.10..0.25`):** Superseded by `--spec-dflash-tree-ewma-cap 10.0`.
- **Track 4B `dual_16k` re-tuning away from `batch-slots=1 / batch-n=7`** (`p=24` spills to 2nd WMMA wave).
- Further single-token `MMVQ`, `rms_norm`, `fwht`, `top_k` micro-tweaks; Unsloth `Q8_0/NVFP4/UD-Q4_K_XL` on 16 GiB; backward DP on `DFlash-2` lattice (`+0.26%`); `dequant+hipBLAS` FP16 (`-15%..-62%`).
