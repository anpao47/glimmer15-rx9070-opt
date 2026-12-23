# Muse-Glimmer-1.5-30B-GSQ-RCO Optimization on BAKI (RX 9070 16 GiB)

Optimization, speculative decoding (`DFlash-2`), and multi-slot serving certification campaign for running **`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`** (`IQ3_XXS`, `3.00 bpw`, `9.26 GiB` GPU weights + `2.69 GB` CPU BF16 embedding) paired with Unsloth INT4-QAT **`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`** (`1.755 GiB` GPU) on **BAKI** (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` GDDR6).

- **GitHub:** [`anpao47/glimmer15-baki-opt`](https://github.com/anpao47/glimmer15-baki-opt) (`main`, tags **`glimmer15-opt1-rc1`**, **`glimmer15-opt2-rc1`**, **`glimmer15-opt3-rc1`**)
- **Live Serving (`llama-swap :8000`):** **`glimmer-1.5-30b`** serves immutable **`releases/phase3_opt3_rc1/`** (**`GSQ-RCO IQ3_S`**, **`3×64K`** `-np 3 -c 196608 -ctk q8_0 -ctv q8_0`, `--load-mode mmap+mlock` with **`0` `mlock` warnings live**, `--prefill-itl-target-ms 140 --prefill-itl-min-chunk 64 --prefill-itl-decode-prio 1`, `--reasoning-budget 3072`) alongside `inkling-2-mini` (`ttl: 600`, launcher `scripts/run-fleet-glimmer`, plugin `~/.hermes/plugins/baki-glimmer-budget/`). `releases/phase2_opt2_rc1/` and `releases/phase1_opt1_rc1/` are preserved as rollbacks (`run-fleet-glimmer.bak.phase2` / `.bak.phase1`).
- **Phase 4 Handoff (`Track 4B` `dual_16k` + `Track 4A` `--kv-unified` & 2-Branch Tree):** [`handoff/phase4-hip-opt4-handoff/`](handoff/phase4-hip-opt4-handoff/) ([`PHASE4_HANDOFF.md`](handoff/phase4-hip-opt4-handoff/PHASE4_HANDOFF.md) · [`GOAL_PHASE4_PROMPT.md`](handoff/phase4-hip-opt4-handoff/GOAL_PHASE4_PROMPT.md) · [`state_phase4.json`](handoff/phase4-hip-opt4-handoff/state_phase4.json))
- **Phase 3 Certified Report (`IQ3_S` `2×64K` & `3×64K`):** [`handoff/PHASE3_REPORT.md`](handoff/PHASE3_REPORT.md) · [`runs/phase3/MANIFEST.json`](runs/phase3/MANIFEST.json) · `Magnitude QAD IQ3_XXS` eval: [`runs/phase3/mag_qad_eval/`](runs/phase3/mag_qad_eval/)
- **Phase 2 Certified Report:** [`handoff/PHASE2_REPORT.md`](handoff/PHASE2_REPORT.md) · [`runs/phase2/MANIFEST.json`](runs/phase2/MANIFEST.json)
- **Phase 1 Certified Report:** [`handoff/PHASE1_REPORT.md`](handoff/PHASE1_REPORT.md) · [`runs/phase1/MANIFEST.json`](runs/phase1/MANIFEST.json)
- **Patch Series:** [`patches/0001..0031`](patches/) (`git am` verified exact tree `1f62b9398e8ca9c7479756d41a1c3a2170bd7e0f` on `llama.cpp` `471dec17aa`)
- **Budget Middleware:** [`plugins/baki-glimmer-budget/`](plugins/baki-glimmer-budget/) (`7/7` tests PASS)

## Certified Phase 3 Highlights (`glimmer15-opt3-rc1`, `2×64K`, `q8_0/q8_0`)

All **5 certification gates PASS** (`580/580` audited Glimmer kernels / `0` spills / `0 B` private, `test-backend-ops` 100% + `test-chat` + `7/7` middleware, counterbalanced ABBAs + `dual_48k` `1,892.11 MiB` free min + `3/3` longctx + `3/3` multi-hop QA, 60-min guarded `IQ3_S` soak `163` cycles / `0` errors / `380/380` passkeys / `-3.71 MiB` VRAM drift, `31` patches `git am`-verified exact).

| Metric | `IQ3_S` (`phase2 → phase3`) | `IQ3_XXS` (`phase2 → phase3`) | `inkling-2-mini V21` (ref) |
|---|---:|---:|---:|
| **`quality60` (20/20/20)** | **`59/60 (98.3%) @ 177.48 tok/s`** | `55/60 (91.7%) @ 166.52 tok/s` | `56/60 (93.3%) @ 147.80 tok/s` |
| `quality36 @ 3072` | **`36/36 @ 181.31 tok/s`** | — | — |
| Raw `d=0 tg128` / `p16` | `39.90→40.84` / **`426.51→448.95 (+5.26%)`** | `42.15→42.29` / **`378.39→447.47 (+18.26%)`** | — |
| Raw `d=0 p512` / `p2048` | **`1,249.28→1,284.05 (+2.78%)`** / **`1,230.75→1,267.96 (+3.02%)`** | **`1,229.02→1,281.79 (+4.29%)`** / **`1,237.33→1,265.57 (+2.28%)`** | — |
| `DFlash-2` ABBA Mean | `132.40→131.64` *(self-det. `true`)* | **`133.10→142.00 (+6.69%)`** | — |
| `dual_16k sum_tg` / S1 ITL max | `85.13→85.79` / `153.86 ms` | **`129.20→137.61 (+6.51%)`** / `161.57 ms` | — |
| `dual_48k` (`45.2K + 45.2K`) | **`2/2` passkeys, `1,892.11 MiB` free min** | — | — |
| 60-Min Soak (`mmap+mlock`) | **`163 cyc / 0 err / 380/380 / -3.71 MiB`** | — | — |

## Certified Phase 2 Results (`glimmer15-opt2-rc1`, `2×64K`, `q8_0/q8_0`)

All 5 certification gates **PASS** (ELF `444` audited new/modified kernels / `0` spills / `0` private, `test-backend-ops` 100% + `test-chat` PASS, symmetric 6-way ABBAs + `2,869.2 MiB` loaded free VRAM + `0.0 MiB` swap delta, 60-min guarded soak `0` errors / `401/401` passkeys / `-3.70 MiB` VRAM drift, 20 patches `git am`-verified byte-identical).

| Metric | Stock Phase 0 HIP (`build-hip/`) | Phase 1 (`glimmer15-opt1-rc1`) | **Phase 2 (`glimmer15-opt2-rc1`)** | vs Stock HIP | vs Phase 1 |
|---|---:|---:|---:|---:|---:|
| Raw `llama-bench` `d=0` `tg128` | `35.40 tok/s` | `40.32 tok/s` | **`41.44 tok/s`** *(beats VK1 `41.17`)* | **`+17.06%`** | **`+2.76%`** |
| Raw `llama-bench` `d=8K` / `49K` `tg128` | `34.62` / `33.16` | `39.34` / `37.50` | **`40.42` / `38.48`** | **`+16.76%` / `+16.07%`** | **`+2.74%` / `+2.64%`** |
| Raw `llama-bench` `d=0` `p16` / `p32` | `286.60` / `458.03` | `329.93` / `478.01` | **`425.48` / `570.20`** | **`+48.46%` / `+24.49%`** | **`+28.96%` / `+19.29%`** |
| Raw `llama-bench` `d=0` `p512` / `p2048` | `1,189.20` / `1,178.52` | `1,223.37` / `1,206.87` | **`1,248.75` / `1,232.10`** | **`+5.01%` / `+4.55%`** | **`+2.07%` / `+2.09%`** |
| `DFlash-2` 5-Workload Mean (`n_max=15`) | `93.00 tok/s` | `111.93 tok/s` | **`133.10 tok/s`** | **`+43.13%`** | **`+18.92%`** |
| `2×64K` `q8_0/q8_0` Loaded / Free VRAM | `13,762.8` / `2,541.2 MiB` | `13,592.4` / `2,711.6 MiB` | **`13,434.8` / `2,869.2 MiB`** | **`+328.0 MiB` free** | **`+157.6 MiB` free** |
| `16K` / `48K` / `56K 3-depth` Needle | `3/3 (103.95 tg)` | `3/3 (120.55 tg)` | **`3/3 (143.91 tg)`** | **`+38.4%` tg** | **`+19.4%` tg** |
| `dual_16k` Concurrent `sum_tg` | `61.48 tok/s` | `93.88 tok/s` | **`129.20 tok/s`** | **`+110.1%`** | **`+37.6%`** |
| Slot-1 ITL Freeze (16K prefill stall) | `1,919.71 ms` | `304.37 ms` (`151.4` p95) | **`151.2 ms` max (`139.1` p95)** | **`-92.1%` (`12.7×`)** | **`-50.3%` (`2.0×`)** |
| 36-Item Quality Gate (`12/12/12`) | — | — | **`35/36`** @ **`161.79 tok/s`** *(vs `inkling-2-mini V21` `36/36 @ 148.58`)* | — | **`+8.9%` faster, `+1.1 GiB` free** |

## Directory Layout

* `patches/` — 31 clean `llama.cpp` patches (`0001..0031`) off `471dec17aa`
* `plugins/baki-glimmer-budget/` — Hermes `llm_request` budget, sampling & coding step-budget middleware
* `harness/` — Guarded telemetry (`baki_guard.py`), `phase0_bench.py`, `quality_screen.py`, `quality_screen_v2.py`, `quality_screen_v3.py`, `dual_48k_stress.py`, `track3e_extra.py`, `phase1_soak.py`
* `scripts/` — `elf_spill_audit.py`, `test_baki_glimmer_budget.py`, `quality_screen_v2.py`
* `runs/phase0/`, `runs/phase1/`, `runs/phase2/`, `runs/phase3/` — Recorded benchmark JSONs & `MANIFEST.json`
* `handoff/` — [`PHASE0_REPORT.md`](handoff/PHASE0_REPORT.md), [`PHASE1_REPORT.md`](handoff/PHASE1_REPORT.md), [`PHASE2_REPORT.md`](handoff/PHASE2_REPORT.md), and [`PHASE3_REPORT.md`](handoff/PHASE3_REPORT.md)
