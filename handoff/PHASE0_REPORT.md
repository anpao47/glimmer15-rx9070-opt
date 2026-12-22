# Phase 0 Baseline Report — Muse-Glimmer-1.5-30B-GSQ-RCO on BAKI (RX 9070 16 GiB)

**Date:** 2026-12-22  
**Host:** `BAKI` (`<BAKI_HOST>`) — AMD Ryzen 7 7800X3D (8c/16t Zen 4, AVX-512), `30 GiB` usable DDR5, `WD_BLACK SN850X 2 TB` (`1.5 TiB` free), **AMD Radeon RX 9070 (`gfx1201`, `16,304 MiB`, PCIe 5.0 ×16)**, kernel `7.0.0-48-generic`, Mesa `26.2.4` RADV, ROCm `10.3.0a20261126` (read-only reused).  
**Live Service Safety:** Untouched. `llama-swap` (`:8000`, `inkling-2-mini`) was never modified or restarted. All Phase 0 runs executed on isolated `127.0.0.1:8092`.

---

## 1. Provenance

- **`ggml-org/llama.cpp` baseline:** `471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5` (`vulkan: optimize FA for Linux Intel B70 (#35083)`)
  - Confirmed `src/models/muse-glimmer.cpp`, `src/models/dflash.cpp`, `src/models/dflash2.cpp`.
  - **HIP build (`build-hip/`):** Clang 24.0.0 direct, `-DAMDGPU_TARGETS=gfx1201 -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_NATIVE=ON` -> `ROCm0: AMD Radeon RX 9070 (16304 MiB)`. FA KV combos built: `f16-f16;q4_0-q4_0;q8_0-q8_0;bf16-bf16;f8_e4m3-f8_e4m3`.
  - **Vulkan build (`build-vk/`):** Userspace LunarG Vulkan SDK `1.4.370.0` + system `/usr/lib/x86_64-linux-gnu/libvulkan.so.1` (Mesa `26.2.4` RADV) -> `Vulkan1: AMD Radeon RX 9070 (RADV GFX1201) (16304 MiB)` (`Vulkan0` is the Ryzen iGPU).
- **Model weights (`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`), exact HF LFS OID SHA-256 match:**
  - `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`11.75 GiB` / `12.63 GB`): `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762`
  - `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`1.53 GiB` / `1.65 GB`): `c3e5501f312c505bd77debe4094e45a192aa7b06ec0d7e3a7a3ce0492b15d076`

---

## 2. Executive Summary & Phase 1 Backend Decision

**Phase 1 Primary Backend Verdict: `ROCm HIP (gfx1201, GGML_HIP_GRAPHS=ON)`**

While stock Vulkan1 beats stock HIP on **raw no-spec decode** (`41.17` vs `35.85 tok/s`, `+14.8%`), **`DFlash-2` transforms decode into batched `n=16` verify (`MMQ`)** where HIP dominates decisively across every serving metric:

| Metric | Stock **ROCm HIP** (`ROCm0`) | Stock **Vulkan1** (`RADV 26.2.4`) | Winner / Delta |
|---|---:|---:|---|
| Raw `pp512` / `pp2048` (`d=0`, `q8_0/q8_0`) | **`1,198.2` / `1,201.9 tok/s`** | `1,056.1` / `1,031.6 tok/s` | **HIP `+13.5% / +16.5%`** |
| Raw `pp2048` (`d=49,152`, `q8_0/q8_0`) | **`909.3 tok/s`** | `819.2 tok/s` | **HIP `+11.0%`** |
| Raw `tg128` (`d=0` / `d=49,152`, no spec) | `35.85` / `33.30 tok/s` (`~356 GB/s`) | **`41.17` / `39.88 tok/s`** (`~410 GB/s`) | VK `+14.8% / +19.8%` |
| `2×64K` `q8_0/q8_0` + `DFlash-2` Load Time | **`2.844 s`** | `6.791 s` (+ `1.79 s` warmup stall) | **HIP `2.39×` faster** |
| `2×64K` `q8_0/q8_0` + `DFlash-2` Peak / Free VRAM | `13,762.8` / **`2,541.2 MiB` free** | `12,960.6` / **`3,343.4 MiB` free** | VK `+802 MiB` (both easy fit!) |
| `DFlash-2` (`n_max=15`) `code_edit` | **`98.5 tok/s`** (`35.2%` acc) | `49.4 tok/s` (`18.4%` acc) | **HIP `+99.4%`** |
| `DFlash-2` (`n_max=15`) `reason_low` / `reason_med` | **`73.6` / `70.0 tok/s`** | `71.0` / `60.7 tok/s` | **HIP `+3.7% / +15.3%`** |
| `DFlash-2` (`n_max=15`) `json_structured` | **`173.8 tok/s`** (`67.7%` acc) | `155.8 tok/s` (`73.9%` acc) | **HIP `+11.6%`** |
| `dual_16k` Concurrent `sum_tg` (`n_max=15`) | **`61.48 tok/s`** (`wall 38.03 s`, `37.1 MiB` GTT) | `36.91 tok/s` (`wall 51.71 s`, `179.9 MiB` GTT) | **HIP `+66.6%` (`-26.5%` wall)** |
| `dual_16k` Slot-1 ITL Freeze (Slot-2 `16K` prefill) | **`1,970.9 ms`** | `2,226.5 ms` | **Both need Patch `0064`!** |
| `50.1K` 3-Depth Needle Recall (`DFlash-2 n_max=15`) | **`3/3` PASS** (`1,000.1 pp` / **`103.95 tg`**) | — | **Verified** |

Keep **Vulkan1** (`build-vk/`, with upstream PR **`#34121`** verified to apply cleanly on `471dec17aa`) as an optional comparison/fallback track.

---

## 3. Detailed Phase 0 Results

### Exp 0A — Canonical `llama-bench` (Raw Backbone, No Spec)

| Backend & KV | `d=0` `pp512` | `d=0` `pp2048` | `d=0` `tg128` | `d=8K` `pp2048` / `tg128` | `d=32K` `pp2048` / `tg128` | `d=49K` `pp2048` / `tg128` |
|---|---:|---:|---:|---:|---:|---:|
| **HIP `q8_0/q8_0`** | `1,198.2` | `1,201.9` | `35.85` | `1,119.7` / `35.04` | `984.7` / `34.00` | `909.3` / `33.30` (`92.9%`) |
| **HIP `f16/f16`** | `1,204.4` | `1,189.1` | `36.11` | `1,112.5` / `35.34` | — | — |
| **VK1 `q8_0/q8_0`** | `1,056.1` | `1,031.6` | `41.17` | `980.3` / `41.55` | `881.5` / `40.69` | `819.2` / `39.88` (`96.9%`) |
| **VK1 `f16/f16`** | `1,045.2` | `1,026.1` | `41.97` | `969.7` / `42.13` | — | — |

- **`#35129` Negative Check (HIP `f16/f16`, `ub ∈ {64, 512, 1024}`, `fa ∈ {0, 1}`):** Zero corruption or anomalies. `fa=1` beats `fa=0` at every depth (`d=8192`: `1,104.6 pp / 35.32 tg` vs `906.8 pp / 29.02 tg` at `ub=512`). `ub=512` matches `ub=1024` (`1,195.3` vs `1,194.0 tok/s`).

### Exp 0B — `2×64K` Footprint, D3cold & Cross-Backend Parity (`DFlash-2 n_max=15`)

- **VRAM / Host Memory (`--ctx-size 131072 --parallel 2 -ub 512`):**
  - `HIP q8_0/q8_0`: loaded `13,205.2 MiB` (`3,098.8` free), post-warm **`13,762.8 MiB` (`2,541.2 MiB` free)**, GTT `37.1 MiB`, RSS `3,477.4 MiB`, `ram_avail_min 26,460 MiB`, `swap_delta 7.01 MiB` (one-time OS settling; `0.0 MiB` on every subsequent run), `junction_max 76°C`.
  - `HIP f16/f16`: post-warm **`14,625.8 MiB` (`1,678.2 MiB` free)**, GTT `37.1 MiB`, `0.0 MiB` swap delta — even full FP16 KV fits comfortably at `2×64K`!
  - `VK1 q8_0/q8_0`: post-warm **`12,960.6 MiB` (`3,343.4 MiB` free)**, GTT `30.2 MiB`, RSS `2,935.8 MiB`, `0.0 MiB` swap delta, `load 6.79 s`, `wake_ttft 1,790.8 ms` (vs HIP `163.3 ms`).
- **Idle D3cold observation:** At `25 s` idle with server alive, both HIP (`14 W`) and Vulkan (`11 W`) stayed `runtime_status=active`. Once `llama-server` exits (or `llama-swap` hits `ttl: 600`), `card1` returns cleanly to `suspended` (`57.14 MiB` VRAM).
- **Greedy parity & coherence (`temp=0`, `seed=42`):** All 3 configs (`HIP q8_0`, `HIP f16`, `VK1 q8_0`) produced coherent, bug-free outputs. `HIP q8_0` == `HIP f16` exact SHA-256 on `coding` (`40a95b34548edd41`) and `json_tool` (`8ff25e73be5dd9ba`); `VK1 q8_0` matched `8ff25e73be5dd9ba` on `json_tool`. `HIP q8_0` led `VK1` on `coding` (`82.8` vs `65.3`), `json_tool` (`122.8` vs `102.2`), and `reasoning_low` (`91.9` vs `62.4`).

### Exp 0C — `DFlash-2` Sweep, Long-Context & Dual-Slot Concurrency

| Run | `code_gen` | `code_edit` | `reason_low` | `reason_med` | `json_struct` | Min Free VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **HIP `n_max=0` (raw)** | `35.2` | `35.1` | `35.1` | `35.1` | `35.1` | `4,756 MiB` |
| **HIP `n_max=7`** | `37.3` (`27.3%`) | `53.0` (`45.2%`) | `55.2` (`47.3%`) | `51.4` (`43.3%`) | `94.4` (`91.9%`) | `2,524 MiB` |
| **HIP `n_max=11`** | **`48.4`** (`18.2%`) | `88.4` (`41.7%`) | **`75.0`** (`33.4%`) | `66.6` (`29.0%`) | `152.4` (`79.5%`) | `2,524 MiB` |
| **HIP `n_max=15`** | `48.2` (`13.6%`) | **`98.5`** (`35.2%`) | `73.6` (`24.2%`) | **`70.0`** (`22.9%`) | **`173.8`** (`67.7%`) | `2,524 MiB` |
| **VK1 `n_max=15`** | `42.0` (`14.8%`) | `49.4` (`18.4%`) | `71.0` (`29.1%`) | `60.7` (`24.2%`) | `155.8` (`73.9%`) | `3,296 MiB` |

- **Long-context (`HIP n_max=15`, `min_free 2,519.8 MiB`, `0.0 MiB` swap, `84°C` max):**
  - `ctx_16k` (`14,695` tok): `pp 1,057.5 tok/s`, `tg 75.19 tok/s` (`26.5%` acc), `hit=True`.
  - `ctx_48k` (`43,673` tok): `pp 1,015.1 tok/s`, `tg 61.46 tok/s` (`21.3%` acc), `hit=True`.
  - `needle_56k_3depth` (`50,134` tok): `pp 1,000.1 tok/s`, **`tg 103.95 tok/s`** (`41.5%` acc), **`3/3` exact needles** (`VAULT_NORTH`, `VAULT_CENTER`, `VAULT_SOUTH`).
- **Dual-slot `dual_16k` & ITL freeze:**
  - `HIP n_max=15`: `sum_tg = 61.48 tok/s` (`A=43.27, B=18.21`, `wall 38.03 s`), `itl_p95 63.3 ms`, **`itl_max 1,970.9 ms`**, `0.0 MiB` swap.
  - `HIP n_max=7`: `sum_tg = 52.49 tok/s` (`A=18.37, B=34.12`, `wall 37.84 s`), `itl_p95 78.4 ms`, **`itl_max 1,966.0 ms`**.
  - `HIP n_max=0`: `sum_tg = 45.57 tok/s` (`A=28.06, B=17.51`, `wall 38.79 s`), `itl_p95 35.5 ms`, **`itl_max 1,913.7 ms`**.
  - `VK1 n_max=15`: `sum_tg = 36.91 tok/s` (`A=13.36, B=23.55`, `wall 51.71 s`), `itl_p95 75.9 ms`, **`itl_max 2,226.5 ms`**, `179.9 MiB` GTT.
  - *Note on `dual_16k` `hit=False`:* Confirmed all 4 slots ended with `finish=length`, `predicted_n=384`, `reasoning_chars=1658..2008`, `content_len=0` — `max_tokens=384` was exhausted inside `reasoning_content` under `reasoning_effort=low` (no `reasoning_budget` set in `dual` mode). Not a KV/context bug; highlights that explicit `reasoning_budget` middleware is mandatory for Glimmer on BAKI.

### Exp 0D — Kernel Hotspot Profiling (`rocprofv3` & `GGML_VK_PERF_LOGGER=1`)

See [`runs/phase0/exp0d_hip_hotspots.txt`](../runs/phase0/exp0d_hip_hotspots.txt) and [`runs/phase0/exp0d_vk_hotspots.txt`](../runs/phase0/exp0d_vk_hotspots.txt).

- **Live HIP `DFlash-2` (`n_max=15`, `n=96` tok — `1,464.1 ms` total GPU, `50,547` kernel calls):**
  - **`73.76%` (`1,079.9 ms`) `mul_mat_q` (`MMQ`, mostly tile `16`):**
    - `IQ3_S` (`type 21`): `10.55%` (`154.4 ms`, `1,170` calls) + `2.01%` tile-80
    - `IQ3_XXS` (`type 18`): `10.42%` (`152.5 ms`, `1,098` calls) + `1.89%` tile-80
    - `IQ2_S` (`type 22`): `8.73%` (`127.9 ms`, `864` calls) + `1.78%` tile-80
    - `Q2_K` (`type 10`): `5.36%` (`78.4 ms`)
    - `Q3_K` (`type 11`): `4.79%` (`70.2 ms`) + `0.98%` tile-80
    - **`Q4_K` (`type 12`, `mul_mat_q_few_wmma` — DFlash-2 draft weights!): `4.67%` (`68.3 ms`, `1,074` calls)**
    - `Q8_0` (`type 8`): `3.59%` (`52.5 ms`, `1,872` calls)
    - **`IQ4_XS` (`type 23`, `output.weight` `202K×6656`!): `3.40%` (`49.8 ms`, `1.31 ms/call`!)**
    - `IQ2_XS` (`type 17`): `2.75%`, `IQ2_XXS` (`type 16`): `1.94%`, `IQ1_S` (`type 19`): `1.37%`, `Q2_0` (`type 42`): `1.10%`
  - **`12.87%` (`188.4 ms`) `mul_mat_vec_q` (`MMVQ`)**
  - **`2.52%` (`36.9 ms`) `dequantize`** (`IQ1_M` fallback `dequantize_block_iq1_m<__half>` = `2.30%`!)
  - **`2.73%` (`39.9 ms`) hipBLAS `Cijk_Alik_Bljk`** (small `M=16/32` `DFlash-2` selector/head matmuls)
  - **`2.09%` `flash_attn`**, **`1.68%` `rms_norm` (`8,421` calls)**, **`1.15%` `quantize_*_q8_1` (`8,595` calls)**, **`0.76%` `unary_gated_op`**, **`0.45%` `fwht_cuda` (`5,200` calls)**, **`0.32%` `k_set_rows_quant` (`2,600` calls)**, **`0.26%` `top_k/argsort`**.
- **Raw HIP `tg32` (`d=0`):** `91.91%` `MMVQ` (only `~356 GB/s` vs `576 GB/s` ceiling!), `3.62%` `rms_norm` (`10,362` calls), `1.51%` `flash_attn`, `0.93%` `fwht_cuda` (`6,864` calls), `0.74%` `k_set_rows_quant` (`3,432` calls), `0.56%` `quantize_*_q8_1`.
- **Raw HIP `pp512` (`d=0`):** `87.82%` `MMQ` (`IQ3_S 18.6%`, `IQ3_XXS 17.7%`, `IQ2_S 16.2%`, `Q2_K 10.1%`, `Q3_K 9.4%`), `2.62%` `unary_gated_op`, `2.19%` `rms_norm`, `2.19%` `quantize_*_q8_1`, `1.66%` `flash_attn`.
- **Raw Vulkan1 `tg32` (`d=0`):** `IQ3_S` `18.7%`, `IQ3_XXS` `16.5%`, `IQ2_S` `14.1%`, `Q3_K` `7.0%`, `MUL_MAT+SIGMOID` `6.0%`, `output.weight` `5.9%` (`1.43 ms/call`!).

### Exp 0E — Upstream Vulkan PR `#34121` Check
- `git apply --check` of `ggml-org/llama.cpp#34121` (`vulkan: implement mmvq for iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s and iq4_nl`) returned **`PR34121_CLEAN_APPLY`** on `471dec17aa`.

---

## 4. Ranked Phase 1 Optimization Backlog (ROCm HIP Primary)

1. **P1 (Highest ROI — ~45% of `DFlash-2` live time, ~56% of raw `tg32`, ~60% of raw `pp512`):**
   - Port **`STRATA` `ggml_hip_neg4_pos` (`7a675d9` / `3552eae`)** to `MMQ` (tile `16`, `80`, `128`) and `MMVQ` for `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, plus audit `IQ1_M` direct `MMQ`/`MMVQ` (eliminating `2.30%` FP16 dequant fallback) and `n=16` RDNA 4 `MMQ` tile tuning.
2. **P2 (DFlash-2 & `lm_head` Acceleration — ~11%+ of live time):**
   - Port **`STRATA 0062` (`dflash-U2.1` vocab-shortlist `lm_head`)** + `DVM3` shortlist for Glimmer's `202,048` vocab (cuts `output.weight` `1.31 ms/call`, DFlash-2 `lm_head`, and `ggml_top_k(202048, 16)` in `dflash2.cpp` by `2–6×`!).
   - Port **prompt-lookup fast path (`qwen4-opt14d/19b`)** ahead of `DFlash-2` on exact `>= 12`-token coding/edit spans (turns `code_edit` `98.5 tok/s` into `300–500+ tok/s`!).
   - Fuse **`build_dflash2_conv`** (`src/models/dflash2.cpp`) and audit quantizing DFlash-2's 5 FFN layers (`Q4_K` -> `IQ4_NL`/`Q3_K`).
   - Port **BAKI V15 2-stage block-radix `top_k`** for `build_dflash2_selector`.
   - Test **batch-aware `n_max` backoff** (`qwen4-opt19a 0065`) and investigate `dual_16k` slot asymmetry (`A=43.3 vs B=18.2`).
3. **P3 (Dense Activation Reuse & Dispatch Compression — cutting `50,547` calls & `3.44 µs/dispatch` CP barriers):**
   - Port **`STRATA f5307e6` 4-slot HIP-Graph-safe `src1_q8_1` activation cache** (eliminates redundant quantizations across `Q/K/V/wqkv_gate` and `ffn_gate/ffn_up`).
   - Port **`BAKI V20` `fwht_set_rows_f32`** (fuses `fwht_cuda` + `k_set_rows_quant` — eliminates `2,600` calls per 96 tok).
   - Fuse `muse-glimmer.cpp` **`attn_post_norm` / `ffn_post_norm`** (`rms_norm` + `mul` + `add`, `eps=1e-8`) and `rms_norm -> q8_1` (`BAKI V11`).
   - Evaluate **`STRATA 0059` sibling dense `MMVQ` pair/triple** for `n=1` decode headroom.
4. **P4 (Serving Concurrency, Budget Middleware & Quality Gate):**
   - Port **`qwen4-opt19a 0064` busy-aware dynamic prefill ITL chunk cap** (`--prefill-itl-target-ms 120-150`, targeting **`1,971 ms -> ~150-200 ms`** Slot-1 freeze!).
   - Adapt `baki-inkling-budget` / `bonsai_tiers` middleware with explicit `--reasoning-budget` caps for Glimmer `low`/`medium`/`high`/`xhigh`.
   - Run full quality screen (`SWE-bench` / `BFCL` / `LCB v6`) vs live `inkling-2-mini V21` before any cutover decision.
