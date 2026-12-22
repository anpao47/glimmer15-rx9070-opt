# Muse-Glimmer-1.5-30B-GSQ-RCO Optimization on BAKI (RX 9070 16 GiB)

Optimization, speculative decoding (`DFlash-2`), and multi-slot serving certification campaign for running **`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`** (`IQ3_XXS`, `3.00 bpw`, `9.26 GiB` GPU weights + `2.69 GB` CPU BF16 embedding) paired with **`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`** (`1.53 GiB` GPU) on **BAKI** (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` GDDR6).

- **GitHub:** [`anpao47/glimmer15-baki-opt`](https://github.com/anpao47/glimmer15-baki-opt) (`main`)
- **Next Stage:** [`handoff/phase1-hip-opt1-handoff/`](handoff/phase1-hip-opt1-handoff/) ([`PHASE1_HANDOFF.md`](handoff/phase1-hip-opt1-handoff/PHASE1_HANDOFF.md) · [`GOAL_PHASE1_PROMPT.md`](handoff/phase1-hip-opt1-handoff/GOAL_PHASE1_PROMPT.md) · [`state_phase1.json`](handoff/phase1-hip-opt1-handoff/state_phase1.json))

## Target Hardware (`BAKI`)

| Component | Spec |
|---|---|
| **GPU** | AMD Radeon RX 9070 (`Navi 48 / RDNA 4 gfx1201`, `16,304 MiB` / `~15.92 GiB` usable GDDR6, `56 CUs`, `~576 GB/s` effective BW, Wave32) |
| **Interconnect** | PCIe 5.0 x16 (`32.0 GT/s`, runtime D3cold enabled) |
| **CPU** | AMD Ryzen 7 7800X3D (8c/16t Zen 4, AVX-512-VNNI/VBMI/BF16, 96 MiB 3D V-Cache) |
| **System RAM** | `30 GiB` usable DDR5 (`32 GiB` - `2 GiB` iGPU), `8.0 GiB` swap |
| **Storage** | `WD_BLACK SN850X 2000GB` NVMe (`1.5 TiB` free) |
| **Graphics / Compute Stacks** | Mesa `26.2.4` RADV (Vulkan), ROCm `10.3.0a20261126` (userspace toolchain, read-only reused from `inkling2-baki-starter-kit`) |
| **Serving Layer (Unchanged in Phase 0)** | `llama-swap` on `<BAKI_HOST>:8000` (`ttl: 600` idle unload). Test runs strictly isolated on `127.0.0.1:8092`. |

## Target Model (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`)

| Spec | Value |
|---|---|
| **Parameters** | `29.6B` dense (`26.51B` GPU projections + `2.69 GB` BF16 CPU `token_embd`) |
| **Layer Mix** | `52` dense layers repeating `[SWA, SWA, SWA, Global]` (`39` SWA window `2048` w/ RoPE + `13` Global NoPE) |
| **Attention** | Gated GQA `16:1` (`32` Q heads, `2` KV heads, `head_dim=128`), scaleless QK-Norm |
| **FFN** | Dense SwiGLU (`hidden=6656`, `intermediate=19968`) |
| **Vocabulary / Context** | `202,048` / `1M+` native (`2x64K` target on BAKI) |
| **Draft Model** | `DFlash-2` (`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`, `1.65 GB`, `5` SWA layers, `block_size=16`, `8` KV heads) |
| **Target Serving Regime** | `--ctx-size 131072 --parallel 2` (`2x64K`), `Q8_0/Q8_0` KV (baseline), `>= 1.5-2.0 GiB` free VRAM, `0.0 MiB` swap delta |

## Reference Campaigns

* [`anpao47/BAKI-inkling2-mini`](https://github.com/anpao47/BAKI-inkling2-mini) — RX 9070 `gfx1201` ROCm HIP Graphs, `0 B`-spill Wave32 kernels, reasoning-budget middleware, SWE-bench harness.
* [`anpao47/qwen4-35b-a3b-r9700-opt`](https://github.com/anpao47/qwen4-35b-a3b-r9700-opt) — Vulkan1 RDNA 4 fusions, busy-aware dynamic prefill ITL cap (`0064`), batch-aware draft backoff (`0065`), prompt-lookup (`0051`/`0068`), GPU lossless grammar & sampler.
* [`anpao47/qwen3.8-flash-next-r9700-opt`](https://github.com/anpao47/qwen3.8-flash-next-r9700-opt) — `ggml_hip_neg4_pos` (`IQ3_*`/`IQ2_*`), `src1_q8_1` 4-slot cache, sibling dense `MMVQ`, `dflash` vocab-shortlist `lm_head` (`0062`).
* [`anpao47/URI-bonsai-2.5`](https://github.com/anpao47/URI-bonsai-2.5) — Vulkan RDNA 4 INT8 `q8_0` FA, chunked `gqa_q_batch` `N<=16`, `bonsai_tiers` effort/budget clamping.

## Directory Layout

* `scripts/` — Build, launcher, and helper scripts
* `harness/` — Guarded telemetry (`baki_guard.py`) and benchmark runners (`phase0_bench.py`)
* `patches/` — Rebased `llama.cpp` optimization patch series for `glimmer15` on BAKI
* `profiles/` — Serving profiles and future `DFlash-2` draft vocab shortlists
* `runs/phase0/` — Recorded JSON/text Phase 0 benchmark outputs and profiler summaries
* `handoff/` — Phase handoff notes and [`PHASE0_REPORT.md`](handoff/PHASE0_REPORT.md)

## Phase 0 Baseline (`ggml-org/llama.cpp` `471dec17aa`, `IQ3_XXS + DFlash-2 Q4_K`, `2×64K`)

See [`handoff/PHASE0_REPORT.md`](handoff/PHASE0_REPORT.md) for full details and `rocprofv3` hotspots.

| Metric | Stock **ROCm HIP** (`ROCm0`, **Phase 1 Primary**) | Stock **Vulkan1** (`RADV 26.2.4`) |
|---|---:|---:|
| Raw `pp512` / `pp2048` (`d=0`, `q8_0/q8_0`) | **`1,198.2` / `1,201.9 tok/s`** | `1,056.1` / `1,031.6 tok/s` |
| Raw `tg128` (`d=0` / `d=49K`, no spec) | `35.85` / `33.30 tok/s` | **`41.17` / `39.88 tok/s`** |
| `2×64K` `q8_0/q8_0` Peak / Free VRAM (`DFlash-2`) | `13,762.8` / **`2,541.2 MiB` free** (`2.84 s` load) | `12,960.6` / **`3,343.4 MiB` free** (`6.79 s` load) |
| `DFlash-2` (`n_max=15`) `code_edit` / `reason_low` / `json` | **`98.5` / `73.6` / `173.8 tok/s`** | `49.4` / `71.0` / `155.8 tok/s` |
| `50.1K` 3-Depth Needle Recall (`DFlash-2 n_max=15`) | **`3/3` PASS** (`1,000.1 pp` / **`103.95 tg`**) | — |
| `dual_16k` Concurrent `sum_tg` / Slot-1 ITL Freeze | **`61.48 tok/s`** / **`1,970.9 ms`** | `36.91 tok/s` / `2,226.5 ms` |
