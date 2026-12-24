# Muse-Glimmer-1.5-30B-GSQ-RCO Optimization on BAKI (RX 9070 16 GiB)

Optimization, speculative decoding (`DFlash-2`), and multi-slot serving certification campaign for running **`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`** (`IQ3_XXS`, `3.00 bpw`, `9.26 GiB` GPU weights + `2.69 GB` CPU BF16 embedding) paired with Unsloth INT4-QAT **`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`** (`1.755 GiB` GPU) on **BAKI** (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` GDDR6).

- **GitHub:** [`anpao47/glimmer15-baki-opt`](https://github.com/anpao47/glimmer15-baki-opt) (`main`, tags **`glimmer15-opt1-rc1`**, **`glimmer15-opt2-rc1`**, **`glimmer15-opt3-rc1`**, **`glimmer15-opt4-rc1`**, **`glimmer15-opt5-rc1`**, **`glimmer15-opt6-rc1`**, **`glimmer15-opt7-rc1`**)
- **Live Serving (`llama-swap :8000`):** **`glimmer-1.5-30b`** serves immutable **`releases/phase7_opt7_rc1/`** (**`GSQ-RCO IQ3_S-hyb7a`**, **`3×64K` unified** `-np 3 -c 196608 --kv-unified -ctk q8_0 -ctv q8_0`, packed `<= 10.25 MiB` chunked FP16 prefill staging + in-place `Q8_0/Q8_0` WMMA `kv_rows` + upstream `1d113fe` device DFlash gather, `--spec-dflash-tree-p1 0.75 --spec-dflash-tree-branch-len 4 --spec-dflash-tree-max-depth 4 --spec-dflash-tree-ewma-cap 10.0 --spec-dflash-tree-sampling 1`, `--spec-draft-batch-slots 1 --spec-draft-batch-n 7`, `--load-mode mmap+mlock`, `140/64/decode-prio=1`, `--reasoning-budget 3072`) alongside `inkling-2-mini` (`ttl: 600`). Live smoke (`PID=872582`): **`math 173.8 ('493', 79/142)`**, **`tool_call 154.7 (95/200)`**, **`code_gen 134.3 (301/734)`**, **`1,343.89 MiB` free VRAM**, `37.05 MiB` GTT, `+0.71 MiB` swap Δ, `MLOCK_WARNINGS=0` *(note: `/proc/872582/limits` shows `Max locked memory = 8 MiB` under unprivileged `systemd --user` despite `LimitMEMLOCK=infinity`)*. Rollback **`phase6_opt6_rc1/`** + stock `IQ3_S.gguf` preserved (`.bak.phase6`); superseded `phase1..5`, `IQ3_XXS.gguf`, and old build/run dirs cleaned (`17 GiB` reclaimed).
- **Phase 7 Certified Report (LIVE — `releases/phase7_opt7_rc1/` + `hyb7a.gguf`):** [`handoff/PHASE7_REPORT.md`](handoff/PHASE7_REPORT.md) · [`runs/phase7/MANIFEST.json`](runs/phase7/MANIFEST.json) · [`runs/phase7/track7a/track7a_summary.json`](runs/phase7/track7a/track7a_summary.json) · [`runs/phase7/track7b/track7b_summary.json`](runs/phase7/track7b/track7b_summary.json) · [`runs/phase7/track7c/track7c_summary.json`](runs/phase7/track7c/track7c_summary.json) · [`runs/phase7/track7d/track7d_summary.json`](runs/phase7/track7d/track7d_summary.json)
- **Phase 6 Certified Report (ROLLBACK — `releases/phase6_opt6_rc1/`):** [`handoff/PHASE6_REPORT.md`](handoff/PHASE6_REPORT.md) · [`runs/phase6/MANIFEST.json`](runs/phase6/MANIFEST.json) · [`runs/phase6/track6a/track6a_summary.json`](runs/phase6/track6a/track6a_summary.json) · [`runs/phase6/track6b/track6b_summary.json`](runs/phase6/track6b/track6b_summary.json) · [`runs/phase6/track6c/track6c_summary.json`](runs/phase6/track6c/track6c_summary.json)
- **Phase 5 Certified Report (Adaptive Fork Gate + Sampling Tree Verify):** [`handoff/PHASE5_REPORT.md`](handoff/PHASE5_REPORT.md) · [`runs/phase5/MANIFEST.json`](runs/phase5/MANIFEST.json) · [`runs/phase5/track5c/track5c_summary.json`](runs/phase5/track5c/track5c_summary.json)
- **Phase 4 Certified Report (`--kv-unified` + 2-Branch `DFlash-2` Tree Verify):** [`handoff/PHASE4_REPORT.md`](handoff/PHASE4_REPORT.md) · [`runs/phase4/MANIFEST.json`](runs/phase4/MANIFEST.json) · [`runs/phase4/track4b/track4b_summary.json`](runs/phase4/track4b/track4b_summary.json) · [`runs/phase4/track4a/tree_sweep_summary.json`](runs/phase4/track4a/tree_sweep_summary.json)
- **Phase 3 Certified Report (`IQ3_S` `2×64K` & `3×64K`):** [`handoff/PHASE3_REPORT.md`](handoff/PHASE3_REPORT.md) · [`runs/phase3/MANIFEST.json`](runs/phase3/MANIFEST.json) · `Magnitude QAD IQ3_XXS` eval: [`runs/phase3/mag_qad_eval/`](runs/phase3/mag_qad_eval/)
- **Phase 2 Certified Report:** [`handoff/PHASE2_REPORT.md`](handoff/PHASE2_REPORT.md) · [`runs/phase2/MANIFEST.json`](runs/phase2/MANIFEST.json)
- **Phase 1 Certified Report:** [`handoff/PHASE1_REPORT.md`](handoff/PHASE1_REPORT.md) · [`runs/phase1/MANIFEST.json`](runs/phase1/MANIFEST.json)
- **Patch Series:** [`patches/0001..0037`](patches/) (`git am` verified exact tree `5a89ab4c584f04fa8522254b9a8f890aa3183557` on `llama.cpp` `1d113fe07aaf9ab8cd2348b386df10c6df711374`)
- **Budget Middleware:** [`plugins/baki-glimmer-budget/`](plugins/baki-glimmer-budget/) (`10/10` tests PASS; synced to `~/.hermes/plugins/baki-glimmer-budget/`, `coding_turn_min_effort` default `"off"`)

## Certified Phase 7 Highlights (`glimmer15-opt7-rc1`, LIVE — `hyb7a` `59/60` + `975/946 pp` Prefill Staging + Upstream `1d113fe` Rebase)

All **5 certification gates PASS** (`369` audited kernels / `354` live / `15` `DKQ=64` stubs / `0` real spills / `0 B` private, `test-backend-ops` **`11,112/11,112`** `+523` net vs P6 + `test-chat` + `10/10` middleware, counterbalanced `A-B-B-A` vs immutable `phase6_opt6_rc1`, `96K`+`112K` burst needles `6/6` on both `IQ3_S` and `hyb7a`, `triple_48k_stress` `3/3`, 60-min guarded soak on `hyb7a` **`167` cycles / `0` errors / `389/389` passkeys / `30,760` forks (`22.4%` `b1_wins`) / `dual_sum_tg 205.12` (`+12.8%` vs P6) / `-7.93 MiB` VRAM drift / `+0.45 MiB` swap Δ / `82.0°C` max**, `37` patches `git am`-verified exact).

| Metric (`3×64K` unified unless noted) | Phase 6 (`phase6_opt6_rc1`, rollback, `IQ3_S`) | **Phase 7 (`phase7_opt7_rc1`, LIVE)** | Δ |
|---|---:|---:|---:|
| **`quality60` (20/20/20, `budget=3072`)** | `58/60 @ 180.69` (`18/20/20`) | **`59/60 (98.3%) @ 180.07` (`19/20/20`, `hyb7a`)** | **`+1` pass (`1,372.1 MiB` free)** |
| **`96K` / `112K` Burst Needle `pp` (`IQ3_S`)** | `897.8 / 861.4 pp` (`1,457.4 MiB`) | **`975.2 / 946.2 pp` (`1,495.9 MiB`)** | **`+8.6%/+9.8%` pp, `+38.5 MiB` free** |
| `IQ3_S` / `IQ3_XXS` `A-B-B-A` Free VRAM | `1,450.4` / `2,821.3 MiB` | **`1,485.0` / `2,856.1 MiB`** (`5/5` det) | **`+34.6 / +34.9 MiB` (upstream `1d113fe`)** |
| `hyb7a` `dual_16k` `sum_tg` / ITL max (p95) | `95.39` / `129.58` (`114.17`) | **`142.20` / `144.60 ms` (`114.41`)** | **`+49.1%` sum_tg, `1,351.8 MiB` free** |
| `IQ3_XXS` `2×64K` `dual_16k` `s2_pp` / Free VRAM | `635.13` / `2,820.0 MiB` | **`753.38` / `2,856.8 MiB`** (`107.51` p95) | **`+18.6%` `s2_pp`, `+36.9 MiB` free** |
| **60-Min Soak `dual_sum_tg` / `b1_wins`** | `181.92` / `24,009` (`20.7%`) | **`205.12` / `30,760` (`22.4%`, `hyb7a`)** | **`+12.8%` dual_sum_tg, `82.0°C` max** |
| **60-Min Soak VRAM Min / Drift / Swap Δ** | `1,415.05` / `-10.15` / `+5.88 MiB` | **`1,319.36` / `-7.93` / `+0.45 MiB`** | **`+25.9 MiB` vs P5, flat swap** |

*(Track 7D `3×80K` cleanly deferred: `+331.5 MiB` KV delta drops even stock `IQ3_S` below `1,200 MiB`.)*

## Certified Phase 6 Highlights (`glimmer15-opt6-rc1`, ROLLBACK — In-Place `Q8_0/Q8_0` WMMA `kv_rows` + DFlash Trim)

All **5 certification gates PASS** (`364` audited kernels / `349` live / `15` `NO_DEVICE_CODE` stubs / `0` real spills / `0 B` private, `test-backend-ops` **`10,589/10,589`** `+24` net vs P5 + `test-chat` + `7/7` middleware, counterbalanced `A-B-B-A` vs immutable `phase5_opt5_rc1`, `96K`+`112K` burst needles `6/6`, `triple_48k_stress` `3/3`, 60-min guarded soak **`173` cycles (`+6.8%`) / `0` errors / `403/403` passkeys / `24,009` forks (`20.7%` `b1_wins`) / `-10.15 MiB` VRAM drift / `87.0°C` max**, `36` patches `git am`-verified exact).

| Metric (`IQ3_S`, `3×64K` unified unless noted) | Phase 5 (`phase5_opt5_rc1`, rollback) | **Phase 6 (`phase6_opt6_rc1`, LIVE)** | Δ |
|---|---:|---:|---:|
| **`triple_48k` Free VRAM Min / `pp_tps`** | `1,334.2 MiB` / `349/679/929` | **`1,452.1 MiB` / `808/443/953`** | **`+117.9 MiB` free, `+19..25%` avg pp** |
| **`96K` / `112K` Burst Needle `tg` / Free VRAM** | `128.2 / 145.1 tg` / `1,340.4 MiB` | **`140.9 / 158.0 tg` / `1,457.4 MiB`** | **`+9.9%/+8.9%` tg, `+117.1 MiB` free** |
| `IQ3_S` `dual_16k` ITL Max / Free VRAM | `143.12 ms` / `1,325.8 MiB` | **`129.58 ms` / `1,448.9 MiB`** | **`-13.5 ms` ITL, `+123.0 MiB` free** |
| `IQ3_XXS` `2×64K` `dual_16k` `sum_tg` / Free VRAM | `143.63` / `2,685.6 MiB` | **`145.58` / `2,820.0 MiB`** | **`+1.95` sum_tg, `+134.4 MiB` free** |
| `quality60` (20/20/20, `budget=3072`) | `58/60 @ 181.39` (`1,353.6 MiB`) | **`58/60 @ 180.69` (`1,465.0 MiB`)** | **`+111.5 MiB` free** *(`59/60`-eq w/ `medium`)* |
| **60-Min Soak Cycles / `code_edit` tg** | `162 cyc` / `94.92 → 95.39` | **`173 cyc` / `119.94 → 118.39`** | **`+6.8%` cycles / `+25%` `code_edit`** |
| **60-Min Soak `p95` ITL / Free VRAM Min** | `148.39 ms` / `1,293.48 MiB` | **`96.51 ms` / `1,415.05 MiB`** | **`-35.0%` p95 ITL / `+121.6 MiB` free** |

## Certified Phase 5 Highlights (`glimmer15-opt5-rc1`, `3×64K` `--kv-unified` + `ewma_cap=10.0` + `tree_sampling=1`)

All **5 certification gates PASS** (`268/268` audited kernels / `0` spills / `0 B` private, `test-backend-ops` `10,565/10,565` incl. `FLASH_ATTN_EXT` + `test-chat` + `7/7` middleware, counterbalanced `A-B-B-A` vs immutable `phase4_opt4_rc1`, `96K`+`112K` burst needles `6/6`, `triple_48k_stress` `3/3`, 60-min guarded soak `162` cycles / `0` errors / `378/378` passkeys / `27,592` forks (`24.5%` `b1_wins`) / `-10.41 MiB` VRAM drift / `86.0°C` max, `34` patches `git am`-verified exact).

| Metric (`IQ3_S`, `3×64K` unified) | Phase 4 (`phase4_opt4_rc1`) | **Phase 5 (`phase5_opt5_rc1`)** | Δ |
|---|---:|---:|---:|
| **`DFlash-2` 5-Workload `A-B-B-A` Mean** | `140.48 tok/s` | **`149.26 tok/s`** *(5/5 self-det)* | **`+6.25%`** |
| `reason_low` / `reason_med` (`temp=0.6`) | `138.44` / `86.22 tok/s` | **`146.03` / `114.59 tok/s`** | **`+5.48%` / `+32.90%`** |
| `json_structured` (`ewma_cap=10.0`) | `266.40 tok/s` | **`274.32 tok/s`** | **`+2.97%`** |
| `IQ3_XXS` `2×64K` `A-B-B-A` Mean | `147.01 tok/s` | **`152.58 tok/s`** *(json `+11.95%`)* | **`+3.78%`** |
| `dual_16k sum_tg` / S1 ITL max (p95) | `95.43` / `131.22 ms` | **`111.10 tok/s` / `143.12 ms` (`112.25`)** | **`+16.4%` sum_tg** |
| `quality60` (20/20/20, `budget=3072`) | `58/60 @ 179.26 tok/s` | **`58/60 @ 181.39 tok/s`** *(18/20/20)* | **`+2.13 tok/s`** |
| **60-Min Soak Tree Forks / `dual_itl_max`** | `21,361` (`22.5%`) / `194.95 ms` | **`27,592` (`24.5%`) / `175.63 ms`** | **`+29.2%` forks / `-19.3 ms`** |

## Certified Phase 4 Highlights (`glimmer15-opt4-rc1`, `3×64K` `--kv-unified` + `tree_075`, `q8_0/q8_0`)

All **5 certification gates PASS** (`0` spills / `0 B` private, `test-backend-ops` `5,838/5,838` + `test-chat` + `7/7` middleware, counterbalanced `A-B-B-A` vs immutable `phase3_opt3_rc1`, `96K`+`112K` burst needles `6/6`, `triple_48k_stress` `3/3`, 60-min guarded soak `160` cycles / `0` errors / `373/373` passkeys / `21,361` forks (`22.5%` `b1_wins`) / `-9.52 MiB` VRAM drift, `32` patches `git am`-verified exact).

| Metric (`IQ3_S`, `3×64K`) | Phase 3 (`phase3_opt3_rc1`) | **Phase 4 (`phase4_opt4_rc1`)** | Δ |
|---|---:|---:|---:|
| **`DFlash-2` 5-Workload `A-B-B-A` Mean** | `133.91 tok/s` | **`140.06 tok/s`** *(5/5 self-det)* | **`+4.60%`** |
| `code_gen` / `code_edit` (`A-B-B-A`) | `99.57` / `71.97 tok/s` | **`111.20` / `99.50 tok/s`** | **`+11.69%` / `+38.25%`** |
| `dual_16k sum_tg` / S1 ITL max | `78.83` / `176.43 ms` | **`95.43 tok/s` / `131.22 ms`** (`113.16` p95) | **`+21.1%` / `-45.2 ms`** |
| Single-Request Burst Ceiling | `64K` | **`112K` (`96K` `3/3` + `112K` `3/3`)** | **`1.75×`** |
| `triple_48k_stress` (`45.2+45.2+41.6K`) | `3/3`, `1,347.7 MiB` free | **`3/3`, `1,337.9 MiB` free, `37.1` GTT** | `PASS` |
| `quality60` (20/20/20) | `59/60 @ 177.48 tok/s` | `58/60 @ 179.26 tok/s` *(20/20 reason & tool)* | `+1.78 tok/s` |
| **60-Min Soak `dual_sum_tg`** | `158.98 tok/s` (`2×64K`) | **`182.48 tok/s` (`3×64K` unified)** | **`+14.8%`** |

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

* `patches/` — 37 clean `llama.cpp` patches (`0001..0037`) off `1d113fe07aaf9ab8cd2348b386df10c6df711374`
* `plugins/baki-glimmer-budget/` — Hermes `llm_request` budget, sampling & coding step-budget middleware (`10/10` tests)
* `harness/` — Guarded telemetry (`baki_guard.py`), `phase0_bench.py`, `diag_dual16k.py`, `unified_burst_needle.py`, `quality_screen.py`, `quality_screen_v2.py`, `quality_screen_v3.py`, `dual_48k_stress.py`, `triple_48k_stress.py`, `track3e_extra.py`, `phase1_soak.py`
* `scripts/` — `elf_spill_audit.py`, `test_baki_glimmer_budget.py`, `build_hyb7a_gguf.py`, `quality_screen_v2.py`
* `runs/phase0/` .. `runs/phase7/` — Recorded benchmark JSONs & `MANIFEST.json`
* `handoff/` — [`PHASE0_REPORT.md`](handoff/PHASE0_REPORT.md), [`PHASE1_REPORT.md`](handoff/PHASE1_REPORT.md), [`PHASE2_REPORT.md`](handoff/PHASE2_REPORT.md), [`PHASE3_REPORT.md`](handoff/PHASE3_REPORT.md), [`PHASE4_REPORT.md`](handoff/PHASE4_REPORT.md), [`PHASE5_REPORT.md`](handoff/PHASE5_REPORT.md), [`PHASE6_REPORT.md`](handoff/PHASE6_REPORT.md), and [`PHASE7_REPORT.md`](handoff/PHASE7_REPORT.md)
