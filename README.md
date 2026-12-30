# Muse-Glimmer-1.5-30B-GSQ-RCO Optimization on AMD Radeon RX 9070 (16 GiB)

Optimization, `DFlash-2` speculative decoding (with 2-branch adaptive tree verification), ROCm HIP RDNA 4 (`gfx1201`) kernel fusion, in-place `Q8_0/Q8_0` WMMA FlashAttention, 5-gate certification, and serving repository for running **`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`** (`IQ3_S-hyb7a` primary, stock `IQ3_S` and `IQ3_XXS` options) paired with Unsloth INT4-QAT **`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`** (`1.755 GiB`) on a single **AMD Radeon RX 9070** (`Navi 48 / RDNA 4 gfx1201`, `16,304 MiB` GDDR6, ROCm HIP) with `llama.cpp`.

---

## Current Release — `glimmer15-opt7-rc1` (Phases 0–7 Complete)

- **Repository:** [`anpao47/glimmer15-rx9070-opt`](https://github.com/anpao47/glimmer15-rx9070-opt) (`main`, tags `glimmer15-opt1-rc1` .. `glimmer15-opt7-rc1`)
- **`llama.cpp` patch stack:** **37 patches** in [`patches/0001..0037.patch`](patches/) off upstream `ggml-org/llama.cpp` `1d113fe07aaf9ab8cd2348b386df10c6df711374` (`git am` verified exact tree SHA: `5a89ab4c584f04fa8522254b9a8f890aa3183557`).
- **5-Gate Certification Summary (`glimmer15-opt7-rc1`):**
  - **Gate 1 — ELF Audit (`PASS`):** `369` audited kernels (`354` live, `15` `DKQ=64` stubs excluded), **`0` real spills / `0 B` private**.
  - **Gate 2 — Correctness (`PASS`):** `test-backend-ops -b ROCm0` **`11,112/11,112`** (`+523` net vs Phase 6), `test-chat` PASS, and `10/10` budget middleware tests PASS.
  - **Gate 3 — Benchmarks & Stress (`PASS`):** `quality60` **`59/60 (98.3%) @ 180.07 tok/s`** (`19/20` coding, `20/20` reasoning, `20/20` tool-calling on `hyb7a`), `96K`/`112K` burst needles `6/6` at **`975.2 / 946.2 tok/s` pp** (`+8.6%/+9.8%` vs Phase 6), `triple_48k_stress` `3/3` (`1,356.7 MiB` free min on `hyb7a`), `dual_16k` **`142.20 sum_tg`** / `144.60 ms` max ITL (`114.41 ms` p95).
  - **Gate 4 — 60-Min Guarded Soak (`PASS`, `hyb7a`, `3×64K` unified, `mmap+mlock`):** **`167` cycles / `0` errors / `389/389` passkeys / `30,760` tree forks (`22.4%` `b1_wins`) / `dual_sum_tg 205.12` (`+12.8%` vs Phase 6) / `97.47 ms` p95 ITL / `1,319.36 MiB` free VRAM min (`-7.93 MiB` drift) / `+0.45 MiB` swap Δ / `82.0°C` max junction**.
  - **Gate 5 — Patch Replay (`PASS`):** Clean `git am` replay matched exact tree SHA `5a89ab4c584f04fa8522254b9a8f890aa3183557`.
- **Certified Model Profiles:**
  - **Primary (`3×64K` unified, `59/60` quality):** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-hyb7a.gguf` (`+136.37 MiB`, 10 selective BF16 slices upgraded via [`scripts/build_hyb7a_gguf.py`](scripts/build_hyb7a_gguf.py), SHA-256 `66852abe94b915c4e8b9878c2c8cb84973e8121006244e237bdf9785c60eb5a4`) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9`).
  - **Stock `IQ3_S` (`3×64K` unified, `+136 MiB` extra VRAM headroom):** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (`646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5`, `1,485–1,496 MiB` free VRAM, `975.2/946.2 pp`, `58/60` raw `low` or `59/60` with `baki-glimmer-budget` `coding_turn_min_effort: medium`).
  - **Compact Fallback (`2×64K` unified, max VRAM headroom):** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762`, `2,856.8 MiB` free VRAM, `143.79 tok/s` `DFlash-2` `A-B-B-A` mean, `142.75 sum_tg` `dual_16k`, `753.38 s2_pp`).
- **Reports:** [`PHASE7_REPORT.md`](handoff/PHASE7_REPORT.md) · [`PHASE6_REPORT.md`](handoff/PHASE6_REPORT.md) · [`PHASE5_REPORT.md`](handoff/PHASE5_REPORT.md) · [`PHASE4_REPORT.md`](handoff/PHASE4_REPORT.md) · [`PHASE3_REPORT.md`](handoff/PHASE3_REPORT.md) · [`PHASE2_REPORT.md`](handoff/PHASE2_REPORT.md) · [`PHASE1_REPORT.md`](handoff/PHASE1_REPORT.md) · [`PHASE0_REPORT.md`](handoff/PHASE0_REPORT.md) · [`CAMPAIGN_PLAN.md`](CAMPAIGN_PLAN.md)

---

## Certified Headline Results

### Phase 7 (`glimmer15-opt7-rc1`, LIVE) vs Phase 6 (`glimmer15-opt6-rc1`)

| Metric (`3×64K` unified unless noted) | Phase 6 (`phase6_opt6_rc1`, `IQ3_S`) | **Phase 7 (`phase7_opt7_rc1`, LIVE)** | Δ |
| :--- | :---: | :---: | :---: |
| **`quality60` (20/20/20, `budget=3072`)** | `58/60 @ 180.69` (`18/20/20`) | **`59/60 (98.3%) @ 180.07` (`19/20/20`, `hyb7a`)** | **`+1` pass (`1,372.1 MiB` free)** |
| **`96K` / `112K` Burst Needle `pp` (`IQ3_S`)** | `897.8 / 861.4 pp` (`1,457.4 MiB`) | **`975.2 / 946.2 pp` (`1,495.9 MiB`)** | **`+8.6%/+9.8%` pp, `+38.5 MiB` free** |
| **`IQ3_S` / `IQ3_XXS` `A-B-B-A` Free VRAM** | `1,450.4` / `2,821.3 MiB` | **`1,485.0` / `2,856.1 MiB`** (`5/5` det) | **`+34.6 / +34.9 MiB` (upstream `1d113fe`)** |
| **`hyb7a` `dflash_sweep` Mean** | — | **`146.22 tok/s`** (`1,350.6 MiB` free) | **`+5.15%` vs Phase 6 `IQ3_S`** |
| **`hyb7a` `dual_16k` `sum_tg` / ITL max (p95)** | `95.39` / `129.58` (`114.17 ms`) | **`142.20` / `144.60 ms` (`114.41 ms`)** | **`+49.1%` sum_tg, `1,351.8 MiB` free** |
| **`IQ3_XXS` `2×64K` `dual_16k` `s2_pp` / Free VRAM** | `635.13` / `2,820.0 MiB` | **`753.38` / `2,856.8 MiB`** (`107.51 ms` p95) | **`+18.6%` `s2_pp`, `+36.9 MiB` free** |
| **`triple_48k_stress` (`45.2+45.2+41.6K`)** | `3/3`, `1,452.1 MiB`, `807.6/443.5/953.0 pp` | **`3/3`, `1,356.7 MiB`, `471.7/870.9/999.6 pp` (`hyb7a`)** | **`sum_pp +6.3%` (`85.0°C` max)** |
| **60-Min Soak `dual_sum_tg` / `b1_wins`** | `181.92` / `24,009` (`20.7%`) | **`205.12` / `30,760` (`22.4%`, `hyb7a`)** | **`+12.8%` `dual_sum_tg`, `82.0°C` max** |
| **60-Min Soak `p95` ITL / VRAM Min / Drift / Swap Δ** | `96.51 ms` / `1,415.05` / `-10.15` / `+5.88 MiB` | **`97.47 ms` / `1,319.36` / `-7.93` / `+0.45 MiB`** | **`+25.9 MiB` vs Phase 5, flat swap** |

*Track 7D (`3×80K` = `-np 3 -c 245760`) was cleanly deferred: the `+331.5 MiB` KV delta drops even stock `IQ3_S` below the `1,200 MiB` free-VRAM safety floor.*

### Campaign Progression Across Phases 0–7

| Phase / Tag | Target & Layout | Key Change | Headline Result |
| :--- | :--- | :--- | :--- |
| **Phase 0** (baseline) | `IQ3_XXS`, `2×64K` | Stock `llama.cpp` `471dec1` HIP vs Vulkan1 | `35.40 tg128`, `93.00 DFlash-2`, `61.48 dual_16k`, `1,919.7 ms` ITL stall |
| **Phase 1** (`opt1-rc1`) | `IQ3_XXS`, `2×64K` | Direct `IQ1_M` MMQ, Unsloth INT4-QAT drafter, `FWHT+SET_ROWS`, ITL cap (`0001..0013`) | `40.32 tg128`, `111.93 DFlash-2` (`+20.4%`), `93.88 dual_16k`, `304.4 ms` ITL (`-84.1%`) |
| **Phase 2** (`opt2-rc1`) | `IQ3_XXS`, `2×64K` | `mul_mat_q_few_wmma` + SwiGLU fusion, DFlash-2 `(Q4_K,Q4_K)` WMMA, decode-prio (`0014..0020`) | `41.44 tg128` (beats VK1), `133.10 DFlash-2`, `129.20 dual_16k`, `151.2 ms` ITL, `35/36` quality |
| **Phase 3** (`opt3-rc1`) | `IQ3_S`, `2×64K` / `3×64K` | `51/52` fused `IQ3_S` FFN, vectorized WMMA, `nw_j` warp split, `QKV` fusion (`0021..0031`) | `59/60 quality60 @ 177.48 tok/s`, `p512 1,284`, `IQ3_XXS` `DFlash-2 142.00` |
| **Phase 4** (`opt4-rc1`) | `IQ3_S`, `3×64K` unified | `--kv-unified` + 2-branch `DFlash-2` tree verify `tree_075` (`0032`) | `140.06` `A-B-B-A` (`+4.6%`), `112K` burst ceiling, `182.48` soak `dual_sum_tg` |
| **Phase 5** (`opt5-rc1`) | `IQ3_S`, `3×64K` unified | Adaptive fork gate `ewma_cap=10.0` + `temp > 0` tree verify (`0033..0034`) | `149.26` `A-B-B-A` (`+6.25%`), `reason_med +32.9%`, `27,592` soak forks (`24.5%` `b1_wins`) |
| **Phase 6** (`opt6-rc1`) | `IQ3_S`, `3×64K` unified | In-place `Q8_0/Q8_0` WMMA FA `kv_rows` + DFlash `sched_reserve` trim (`0035..0036`) | `+111..134 MiB` free VRAM, `96.51 ms` soak p95 ITL (`-35%`), `173` soak cycles (`+6.8%`) |
| **Phase 7** (`opt7-rc1`, LIVE) | `IQ3_S-hyb7a`, `3×64K` unified | Hybrid `hyb7a` (`+136.4 MiB`), chunked FP16 prefill staging (`0037`), upstream `1d113fe` rebase | **`59/60 @ 180.07`**, **`975/946 pp`**, **`+34.6 MiB` VRAM**, **`205.12` soak `dual_sum_tg`** |

---

## Quick Start (Build from Patches & Run)

### 1. Apply the `glimmer15-opt7-rc1` Patch Stack onto `llama.cpp`

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 1d113fe07aaf9ab8cd2348b386df10c6df711374
git am /path/to/glimmer15-rx9070-opt/patches/*.patch
```

Expected tree SHA after applying all 37 patches: `5a89ab4c584f04fa8522254b9a8f890aa3183557`.

### 2. Build ROCm HIP Backend (`gfx1201`)

```bash
cmake -B build-hip -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_NATIVE=ON \
  -DAMDGPU_TARGETS=gfx1201
cmake --build build-hip --config Release -j "$(nproc)"
```

### 3. Acquire Model Weights (and Optional `hyb7a` Hybrid)

Download:
- Base backbone (`IQ3_S` primary, or `IQ3_XXS` compact fallback) from **`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`**
- Draft model **`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`** from **`unsloth/Muse-Glimmer-1.5-30B-GGUF`**

*(Optional, recommended for `59/60` quality)* Build the reproducible `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-hyb7a.gguf` (`+136.37 MiB`, fetches only the 10 target BF16 slices / `1,326 MiB` via HTTP Range from `meta-models/Muse-Glimmer-1.5-30B`):

```bash
python3 /path/to/glimmer15-rx9070-opt/scripts/build_hyb7a_gguf.py \
  --src-gguf /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --out-gguf /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-hyb7a.gguf \
  --libggml-base ./build-hip/bin/libggml-base.so.1.3.0 \
  --cache-dir ./hyb7a_bf16_cache
```

Expected SHA-256: `66852abe94b915c4e8b9878c2c8cb84973e8121006244e237bdf9785c60eb5a4`.

### 4. Launch `llama-server` (`3×64K` Unified, Certified Phase 7 Flags)

```bash
export HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$(pwd)/build-hip/bin:${ROCM_LIB:-/opt/rocm/lib}"

./build-hip/bin/llama-server \
  -m /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-hyb7a.gguf \
  --alias glimmer-1.5-30b \
  --host 127.0.0.1 --port 8000 \
  --no-webui --no-webui-mcp-proxy \
  -np 3 -c 196608 --kv-unified -ngl 99 -fa on \
  --device ROCm0 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 --jinja \
  --reasoning-format auto --reasoning-budget 3072 \
  --reasoning-budget-message $'\nOkay, I have thought enough. Let me give my final answer clearly now.' \
  --model-draft /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf -ngld 99 \
  --spec-type draft-dflash --spec-draft-device ROCm0 --spec-draft-n-max 15 \
  --spec-draft-batch-slots 1 --spec-draft-batch-n 7 \
  --spec-dflash-tree-p1 0.75 --spec-dflash-tree-branch-len 4 \
  --spec-dflash-tree-max-depth 4 --spec-dflash-tree-ewma-cap 10.0 \
  --spec-dflash-tree-sampling 1 \
  --load-mode mmap+mlock \
  --prefill-itl-target-ms 140 --prefill-itl-min-chunk 64 \
  --prefill-itl-decode-prio 1
```

### 5. Optional Hermes Budget Middleware

[`plugins/baki-glimmer-budget/`](plugins/baki-glimmer-budget/) provides an `llm_request` middleware enforcing effort-tiered reasoning budgets (`low=1536`, `medium=3072`, `high=6144`, `xhigh=8192`, `high_tool=3072`), greedy-loop temperature guarding (`0 -> 0.6 / top_p=0.95`), prefix-cache-safe coding step-budget nudges, and opt-in `coding_turn_min_effort` (default `"off"`).

```bash
python3 scripts/test_baki_glimmer_budget.py  # 10/10 OK
```

---

## Target Hardware & Model Architecture

| Component | Spec |
| :--- | :--- |
| **GPU** | AMD Radeon RX 9070 (`Navi 48 / RDNA 4 gfx1201`, `16,304 MiB` GDDR6, `56` CUs, `~576 GB/s` effective BW, Wave32) |
| **Interconnect** | PCIe 5.0 ×16 (`32.0 GT/s`) |
| **CPU** | AMD Ryzen 7 7800X3D (8c/16t Zen 4, AVX-512 VNNI/VBMI/BF16, `96 MiB` 3D V-Cache) |
| **System RAM** | `30 GiB` usable DDR5 (`8.0 GiB` swap) |
| **Software Stack** | Linux kernel `7.0.0-48-generic`, ROCm `10.3.0a20261126` (Clang 24, `GGML_HIP_GRAPHS=ON`) |

| Model Spec | Value |
| :--- | :--- |
| **Backbone** | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` (`IQ3_S-hyb7a` / `IQ3_S` / `IQ3_XXS`) |
| **Architecture** | `52` layers (`3× SWA(2048, RoPE) + 1× Global(NoPE)`), GQA `32 Q / 2 KV`, `head_dim=128`, `vocab=202,048` (`IQ4_XS` head) |
| **CPU Embedding** | `BF16` `token_embd` kept in host RAM (`~2.69 GB`) so GPU weights fit comfortably in `16 GiB` GDDR6 |
| **Draft Model (`DFlash-2`)** | Unsloth INT4-QAT `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.755 GiB` GPU, `5` layers, `block_size=16`, `selector_top_k=16`) |

---

## Key Optimizations (`patches/0001..0037.patch`)

- **Phase 1 (`0001..0013`):** Fast `neg4_pos` / `sign4_bit2` / `Q3_K` perm; direct exact `IQ1_M` MMQ (`Q3_K` 16-elem SRAM); RDNA 4 `J=16` spill fix & MMVQ `nwarps=2/4`; 2-stage `0`-spill block-radix `top_k`; opt-in vocab-shortlist `lm_head`; prompt-lookup fast path (`min=16`) & batch-aware `n_max` cap; HIP-Graph-safe 4-slot `MMQ` `src1_q8_1` cache; standalone `FWHT(64/128)+SET_ROWS` fusion; busy-aware dynamic prefill ITL chunk cap.
- **Phase 2 (`0014..0020`):** Extended `mul_mat_q_few_wmma` (`v_wmma_i32_16x16x16_iu8`) to `IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS`/`IQ1_M`/`IQ1_S`/`Q2_K`/`Q3_K`/`Q2_0`/`Q8_0`/`IQ4_XS` with activation cache; fixed RDNA 4 `J=32` MMQ spills; fused dense `ffn_up+ffn_gate+SwiGLU` & mixed-type `MMVQ+SwiGLU`; fused `DFlash-2` `(Q4_K, Q4_K)` WMMA SwiGLU (`min_ncols=5`); draft-time-aware ITL budget & decode-prio interleaving.
- **Phase 3 (`0021..0031`):** 14 compatible `IQ3_S` FFN SwiGLU pairs (`51/52` fused layers); vectorized `IQ3_S/IQ3_XXS` WMMA loads & `nwarps=8`; `Q2_K` `dp4a+shfl`; consecutive `Q/K/V` emit in `muse-glimmer.cpp` + sibling `wmma_qkv` / `wmma_pair` fusion; hoisted `dA` scale loads; lossless `Q8_0` SRAM layout for `Q3_K` at `J>=80`; `nw_j` warp split (`nthreads=512` strictly on `Q3_K/Q2_K` `J=128`).
- **Phase 4 (`0032`):** Opt-in 2-branch `DFlash-2` tree verification under `--kv-unified` (zero extra SWA allocation).
- **Phase 5 (`0033..0034`):** Adaptive fork gate (`--spec-dflash-tree-min-p2`, `--spec-dflash-tree-ewma-cap`) and `temp > 0` tree verification supporting both greedy-draft match and residual rejection sampling (`--spec-dflash-tree-sampling 1`).
- **Phase 6 (`0035..0036`):** Trimmed `DFlash` `sched_reserve()` to `n_seqs * dflash_block_size`; in-place `Q8_0/Q8_0` RDNA 4 WMMA FlashAttention with `kv_rows` (zero `K_f16/V_f16` scratch, bit-exact `v_perm_b32` FP16 magic dequant).
- **Phase 7 (`0037` + `1d113fe` rebase):** Bounded `<= 10.25 MiB` packed chunked FP16 prefill staging (`chunk_kv=2048`, `compact_cfg=true`, `dim3(32,8,1)`) for `Q8_0/Q8_0` RDNA 4 WMMA prefill (`Q->ne[1] >= 128`), plus full rebase onto upstream `llama.cpp` `1d113fe07aaf9ab8cd2348b386df10c6df711374` (`+34.6..+34.9 MiB` free VRAM from device-side DFlash feature gather).

---

## Release Tags

`glimmer15-opt1-rc1` · `glimmer15-opt2-rc1` · `glimmer15-opt3-rc1` · `glimmer15-opt4-rc1` · `glimmer15-opt5-rc1` · `glimmer15-opt6-rc1` · **`glimmer15-opt7-rc1` (LIVE)**

---

## Directory Layout

- `patches/` — 37 clean `llama.cpp` patches (`0001..0037.patch`) off `1d113fe07aaf9ab8cd2348b386df10c6df711374`
- `plugins/baki-glimmer-budget/` — Hermes `llm_request` reasoning-budget, sampling, and coding step-budget middleware (`10/10` tests)
- `harness/` — Guarded telemetry (`baki_guard.py`), `phase0_bench.py`, `diag_dual16k.py`, `unified_burst_needle.py`, `quality_screen.py`, `quality_screen_v2.py`, `quality_screen_v3.py`, `dual_48k_stress.py`, `triple_48k_stress.py`, `track3e_extra.py`, `phase1_soak.py`
- `scripts/` — `build_hyb7a_gguf.py`, `elf_spill_audit.py`, `quality_screen_v2.py`, `run-fleet-glimmer`, `run_phase0_ab.sh`, `run_phase0_cd.sh`, `test_baki_glimmer_budget.py`
- `runs/phase0/` .. `runs/phase7/` — Recorded benchmark JSONs & `MANIFEST.json` certification manifests
- `handoff/` — Phase certification reports (`PHASE0_REPORT.md`–`PHASE7_REPORT.md`) and handoff packages
- `CAMPAIGN_PLAN.md` — Full campaign log and safety invariants

*This repository contains no model weights, compiled binaries, or credentials. Historical logs and handoff reports have private host IPs and local user paths redacted.*
