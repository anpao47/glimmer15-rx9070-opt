# Muse-Glimmer-1.5-30B-GSQ-RCO Optimization on BAKI (RX 9070 16 GiB)

Optimization, speculative decoding (`DFlash-2`), and multi-slot serving certification campaign for running **`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`** (`IQ3_XXS`, `3.00 bpw`, `9.26 GiB` GPU weights + `2.69 GB` CPU BF16 embedding) paired with Unsloth INT4-QAT **`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`** (`1.755 GiB` GPU) on **BAKI** (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` GDDR6).

- **GitHub:** [`anpao47/glimmer15-baki-opt`](https://github.com/anpao47/glimmer15-baki-opt) (`main`, tag **`glimmer15-opt1-rc1`**)
- **Live Serving (`llama-swap :8000`):** **`glimmer-1.5-30b`** active alongside `inkling-2-mini` (`ttl: 600`, immutable snapshot `releases/phase1_opt1_rc1/`, launcher `scripts/run-fleet-glimmer`, plugin `~/.hermes/plugins/baki-glimmer-budget/`)
- **Phase 1 Certified Report:** [`handoff/PHASE1_REPORT.md`](handoff/PHASE1_REPORT.md) · [`runs/phase1/MANIFEST.json`](runs/phase1/MANIFEST.json)
- **Phase 2 Handoff:** [`handoff/phase2-hip-opt2-handoff/`](handoff/phase2-hip-opt2-handoff/) ([`PHASE2_HANDOFF.md`](handoff/phase2-hip-opt2-handoff/PHASE2_HANDOFF.md) · [`GOAL_PHASE2_PROMPT.md`](handoff/phase2-hip-opt2-handoff/GOAL_PHASE2_PROMPT.md) · [`state_phase2.json`](handoff/phase2-hip-opt2-handoff/state_phase2.json))
- **Patch Series:** [`patches/0001..0013`](patches/) (`git am` verified byte-identical on `llama.cpp` `471dec17aa`)
- **Budget Middleware:** [`plugins/baki-glimmer-budget/`](plugins/baki-glimmer-budget/) (`7/7` tests PASS)

## Certified Phase 1 Results (`glimmer15-opt1-rc1`, `2×64K`, `q8_0/q8_0`)

All 5 certification gates **PASS** (ELF `476` audited kernels / `0` spills, `test-backend-ops` 100% + `test-chat` PASS, counterbalanced ABBA + `2,711.6 MiB` free VRAM + `0.0 MiB` swap delta, 30-min guarded soak `0` errors / `168/168` passkeys / `-2.19 MiB` VRAM drift, clean patch export).

| Metric | Stock Phase 0 HIP (`build-hip/`) | **`glimmer15-opt1-rc1`** | Delta |
|---|---:|---:|---:|
| Raw `llama-bench` `d=0` `tg128` | `35.41 tok/s` | **`40.34 tok/s`** | **`+13.93%`** |
| Raw `llama-bench` `d=8K` / `49K` `tg128` | `34.59` / `33.16` | **`39.32` / `37.50`** | **`+13.67%` / `+13.10%`** |
| Raw `llama-bench` `d=0` `p16` / `p2048` | `296.67` / `1,179.12` | **`336.09` / `1,206.39`** | **`+13.29%` / `+2.31%`** |
| `DFlash-2` 5-Workload Mean (`n_max=15`) | `92.98 tok/s` | **`111.91 tok/s`** | **`+20.36%`** |
| `2×64K` `q8_0/q8_0` Peak / Free VRAM | `13,762.8` / `2,541.2 MiB` | **`13,592.4` / `2,711.6 MiB`** | **`+170.4 MiB` free** |
| `16K` / `48K` / `56K 3-depth` Needle | `3/3 (103.95 tg)` | **`3/3 (120.55 tg)`** | **`+16.0%` tg, `100%` hit** |
| `dual_16k` Concurrent `sum_tg` | `61.48 tok/s` | **`93.88 tok/s`** | **`+52.7%`** |
| Slot-1 ITL Freeze (16K prefill stall) | `1,919.71 ms` | **`304.37 ms` max (`151.38 ms` p95)** | **`-84.1%` (`6.3×` lower)** |
| Quality Screen (18-item vs `inkling-2-mini V21`) | — | **`16/18`** *(vs `18/18`; `+1.4%` coding & `+8.2%` tool speed, `+1.1 GiB` more free VRAM)* | — |

## Directory Layout

* `patches/` — 13 clean `llama.cpp` patches (`0001..0013`) off `471dec17aa`
* `plugins/baki-glimmer-budget/` — Hermes `llm_request` budget, sampling & coding step-budget middleware
* `harness/` — Guarded telemetry (`baki_guard.py`), `phase0_bench.py`, `quality_screen.py`, `phase1_soak.py`
* `scripts/` — `elf_spill_audit.py`, `test_baki_glimmer_budget.py`
* `runs/phase0/`, `runs/phase1/` — Recorded benchmark JSONs & `MANIFEST.json`
* `handoff/` — [`PHASE0_REPORT.md`](handoff/PHASE0_REPORT.md) and [`PHASE1_REPORT.md`](handoff/PHASE1_REPORT.md)
