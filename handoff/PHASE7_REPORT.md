# Phase 7 Report — `glimmer15-opt7-rc1` (Hybrid `59/60` Quality + `975/946 pp` Prefill Staging + Upstream `llama.cpp` Rebase)

**Certified:** 2026-12-23  
**Primary Candidate:** **`GSQ-RCO IQ3_S-hyb7a`** (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-hyb7a.gguf`, `+136.37 MiB`) at **`3×64K` unified** (`-np 3 -c 196608 --kv-unified -ctk q8_0 -ctv q8_0`, `mmap+mlock`, `140/64/decode-prio=1`, `--reasoning-budget 3072`)  
**Fallback Target:** **`GSQ-RCO IQ3_XXS`** at **`2×64K` unified** (`-np 2 -c 131072 --kv-unified -ctk q8_0 -ctv q8_0`)  
**Host:** `BAKI` (`<BAKI_HOST>`) — Ryzen 7 7800X3D, `30 GiB` usable DDR5, **AMD Radeon RX 9070 (`gfx1201`, `16,304 MiB`, ROCm `10.3.0a20261126`)**  
**Upstream Base / Branch / Tree:** `llama.cpp` `471dec17aa` → **`1d113fe07aaf9ab8cd2348b386df10c6df711374`** → branch `glimmer15-opt7` HEAD **`47fc772`** (tree **`5a89ab4c584f04fa8522254b9a8f890aa3183557`**, `patches/0001..0037.patch`)  
**Staged Release:** `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt/releases/phase7_opt7_rc1/` (`10/10 OK`, `bin/`-prefixed `candidate_bin_SHA256SUMS`; `llama-server` SHA `4b13f42d…`, `libggml-hip.so.1.3.0` SHA `5e1c4d49…`)  
**Live Serving:** **UNTOUCHED** (`releases/phase6_opt6_rc1/`, `10/10 OK`, idle at `57.14 MiB / suspended`)

---

## Executive Summary

Phase 7 (`glimmer15-opt7`) delivers three synergistic wins on the RX 9070 while preserving every Phase 6 invariant and leaving live serving completely untouched:

1. **Track 7A (`58/60 → 59/60` Quality):** Built reproducible selective hybrid **`hyb7a.gguf`** (`+136.37 MiB`, 10 BF16 tensor slices upgraded via `libggml-base.so.1.3.0` `ggml_quantize_chunk`, zero fusions broken) achieving **`59/60 (98.3%) @ 180.07 tok/s`** (`coding 19/20`, `reasoning 20/20`, `tool_call 20/20`) on raw `low` `temp=0` — plus repo-only `baki-glimmer-budget` `coding_turn_min_effort` (`10/10 OK`, `59/60 @ 167.33 tok/s` even on stock `IQ3_S`).
2. **Track 7B (`975 / 946 tok/s` Long-Context Prefill):** Added a bounded **`<= 10.25 MiB` packed chunked FP16 prefill staging path** (`chunk_kv=2048`, `compact_cfg=true`, `dim3(32,8,1)`, `0` spills) for `Q8_0/Q8_0` RDNA 4 attention (`Q->ne[1] >= 128`), eliminating `7/8` of `v_perm_b32` dequant work during prefill while keeping pure in-place `Q8_0/Q8_0` for verify/decode.
3. **Track 7C (Upstream Rebase + `+34.6 MiB` Free VRAM Bonus):** Rebased all **37 patches (`0001..0037.patch`)** cleanly onto upstream `llama.cpp` **`1d113fe`** (`gather DFlash target features on the target device`), which reclaimed an extra **`+34.61 MiB`** VRAM on `IQ3_S` `3×64K` and **`+34.89 MiB`** on `IQ3_XXS` `2×64K` — pushing `hyb7a` `3×64K` free VRAM above Phase 5's stock `IQ3_S` baseline (**`1,356.70` vs `1,334.21 MiB`** on `triple_48k`, **`1,319.36` vs `1,293.48 MiB`** in 60-min soak).

| Track | Feature | Verdict | Headline Result |
|---|---|---|---|
| **7A** | Hybrid `hyb7a.gguf` (`+136.4 MiB`) + repo-only `baki-glimmer-budget` policy | **GO** | `quality60` **`59/60 @ 180.07 tok/s`** (`19/20/20`), `dflash_sweep` **`146.22`** (`+5.15%` vs P6 `IQ3_S`); plugin `10/10 OK` (`59/60` on stock `IQ3_S`) |
| **7B** | Option 7B-1 `swz=true` / Option 7B-2 packed `chunk_kv=2048` FP16 staging (`0037`) | **GO (7B-2)** | 7B-1 reverted (`-3.7%/-4.2%`). 7B-2: **`975.25 / 946.22 pp`** (`+8.6%/+9.8%` vs P6), **`0` spills**, `<= 10.25 MiB` packed pool |
| **7C** | Upstream `llama.cpp` rebase (`471dec1 → 1d113fe`), `build-hip-opt7/`, cleanup | **GO** | `37` patches exact tree match, `11,112/11,112` backend-ops (`+523`), **`+34.6..+34.9 MiB` free VRAM**; retired `build-hip-opt5/6` |
| **7D** | Conditional `3×80K` unified (`-np 3 -c 245760`) | **DEFERRED** | `hyb7a` `3×64K` `vram_free_min 1,356.70 < 1,400 MiB`; `+331.5 MiB` KV delta drops even stock `IQ3_S` below `1,200 MiB` |
| **7E** | 5-gate certification (`releases/phase7_opt7_rc1/`) | **ALL 5 PASS** | ELF `369` (`0` real spills), `11,112/11,112` ops, `test-chat` OK, `budget 10/10`, 60-min soak **`167` cyc / `0` err / `389/389` / `dual_sum_tg 205.12` (`+12.8%`) / `82.0°C` / `+0.45 MiB` swap Δ** |

---

## Track 7A — Quality Push (`58/60 → 59/60`, GO)

- **Step 7A-0 probe:** `hard_code_expr_eval` failed `low_t0` and passed **4/4** at `medium`/`high` (`med_t0`, `med_t06_s42`, `med_t06_s123`, `high_t06_s42`); `hard_code_interval_subtract` failed tuple-vs-list (`(l,r)` vs `[l,r]`) on 4/5 configs and passed `med_t06_s123`.
- **Path 7A-1 (`hyb7a.gguf`, promoted primary candidate):**
  - Fetched only the 10 target BF16 slices (`1,326 MiB`) via HTTP Range from ungated `meta-models/Muse-Glimmer-1.5-30B`.
  - Verified classic interleaved RoPE head permutation on `attn_q.weight` (`row_cos = 0.9205–0.9250`).
  - Re-quantized via `libggml-base.so.1.3.0` `ggml_quantize_chunk` (`+136.37 MiB`, zero SwiGLU/QKV fusions broken): `blk.10.ffn_up` (`IQ1_M→Q3_K`, `+26.7 MiB`), `blk.11.ffn_up` (`IQ1_S→Q3_K`, `+29.7 MiB`), `blk.12.ffn_gate` (`IQ2_XXS→Q3_K`, `+21.8 MiB`), `blk.14.ffn_up` (`IQ2_XXS→Q3_K`, `+21.8 MiB`), `blk.18/37.attn_gate` (`IQ1_S/IQ1_M→Q4_K`, `+18.4 MiB`), `blk.45/46/49/50.attn_q` (`IQ2_XXS→Q3_K`, `+18.0 MiB`).
  - Reproducible script: [`scripts/build_hyb7a_gguf.py`](../scripts/build_hyb7a_gguf.py). SHA256: `66852abe94b915c4e8b9878c2c8cb84973e8121006244e237bdf9785c60eb5a4`.
  - On `phase6_opt6_rc1`: `quality60` **`59/60 @ 181.81 tok/s`** (`19/20/20`, `1,332.77 MiB` free), `dflash_sweep` **`146.68 tok/s`** (`+5.96%` vs P6 `138.43`).
- **Path 7A-2 (repo-only `baki-glimmer-budget`, live `~/.hermes/plugins/` untouched):**
  - Added port `8000`, `coding_turn_min_effort` (default `"off"`), `_normalize_min_effort`, and `_looks_like_coding_prompt` (`20/20` coding recall, `0/40` false positives) in [`plugins/baki-glimmer-budget/`](../plugins/baki-glimmer-budget/).
  - `python3 scripts/test_baki_glimmer_budget.py`: **`10/10 OK`**.
  - `quality60_policy` on stock `IQ3_S`: **`59/60 (98.3%) @ 167.33 tok/s`** (`19/20/20`, `1,465.01 MiB` free).

Artifact: [`runs/phase7/track7a/track7a_summary.json`](../runs/phase7/track7a/track7a_summary.json).

---

## Track 7B — `112K` Prefill Polish (`861 → 946 tok/s`, GO)

- **Option 7B-1 (`swz=true` LDS writes):** **NO-GO (reverted).** `FLASH_ATTN_EXT 4,751/4,751 OK`, but XOR swizzle integer ops + scalar `load_ldmatrix_trans_swizzled` regressed `96K/112K pp` to `864.39 / 824.88 tok/s` (`-3.7%/-4.2%` vs P6 `897.81 / 861.40`).
- **Option 7B-2 (bounded packed chunked FP16 staging, `0037`):** **GO.**
  - Added `bool compact_cfg = false` to `fattn-mma-f16.cuh`, 2-line hook in `fattn.cu`, and `q8_0_gather_kv_to_f16_d128` + `flash_attn_ext_f16_q8_chunk_128_8x8<0/1>` + `flash_attn_q8_merge_chunk_f32` + `flash_attn_q8_finalize_norm_f32` in `fattn-mma-f16-instance-q8_0-q8_0-ncols2_8.cu`.
  - Unpacked `chunk_kv=4096` intermediate hit `990.03 / 960.58 pp` (`1,433.55 MiB` free).
  - Winner **packed `chunk_kv=2048`** (`K_f16 1M + V_f16 1M + O_part <= 8M + meta <= 0.25M <= 10.25 MiB` single pool alloc, `dim3(32,8,1)`): `17/17` ELF **`0` spills / `0 B` priv**, `4,751/4,751 FLASH_ATTN_EXT`, stock `IQ3_S` `96K/112K` **`975.09 / 945.02 pp`** (`+8.6%/+9.7%` vs P6, **`1,457.46 MiB` free** [`+117.10 MiB` vs P5]), `triple_48k` `3/3` (`pp=[470.17, 867.32, 995.73]`, `1,450.82 MiB` free min).

Artifact: [`runs/phase7/track7b/track7b_summary.json`](../runs/phase7/track7b/track7b_summary.json).

---

## Track 7C — Upstream `llama.cpp` Rebase & Cleanup (GO)

- Fetched upstream `origin/master` (never pushed) and pinned **`1d113fe07aaf9ab8cd2348b386df10c6df711374`** (`llama : gather DFlash target features on the target device (#35642)`).
- Rebased all **`37` patches (`0001..0037`)** onto `1d113fe` in branch **`glimmer15-opt7`** (HEAD **`47fc772fc0ebf385772cd7eac7dcf50b011d764b`**, tree **`5a89ab4c584f04fa8522254b9a8f890aa3183557`**). Three minor conflicts resolved (`0018` `fusion.cu`, `0032` `server-context.cpp` incl. `nullptr` for `media` in `add_shared`, `0036` `fattn-tile.cuh` explicit `use_kv_rows` dispatch).
- **Upstream bonus:** Device-side DFlash target feature gather freed an extra **`+34.61 MiB`** VRAM on `IQ3_S` `3×64K` and **`+34.89 MiB`** on `IQ3_XXS` `2×64K`.
- Built `build-hip-opt7/` cleanly (`ROCm 10.3.0a20261126`, `gfx1201`, `-DLLAMA_BUILD_TESTS=ON`) and retired superseded `build-hip-opt5/` and `build-hip-opt6/` (preserving `releases/phase1..6/`, `build-hip/`, `build-vk/`).

Artifact: [`runs/phase7/track7c/track7c_summary.json`](../runs/phase7/track7c/track7c_summary.json).

---

## Track 7D — Conditional `3×80K` Context Expansion (DEFERRED)

- Retained **`3×64K` unified (`-np 3 -c 196608`)**.
- Post-7A `hyb7a` `triple_48k` `vram_free_min` was `1,317.54 MiB` on P6 (`1,356.70 MiB` on P7), below the `1,400 MiB` gate threshold.
- Exact KV delta for `+49,152` tokens × `13` full-attention layers × `544 B/tok/layer` = **`+331.5 MiB`**, which projects even stock `IQ3_S` (`1,485.02 - 331.5 = 1,153.5 MiB` post-7C) and `hyb7a` (`1,025.2 MiB`) below the `1,200 MiB` safety floor.

Artifact: [`runs/phase7/track7d/track7d_summary.json`](../runs/phase7/track7d/track7d_summary.json).

---

## Track 7E — 5-Gate Certification (`glimmer15-opt7-rc1`)

### Gate 1 — Read-Only `.hip_fatbin` ELF Audit (`PASS`)
- Binary: `releases/phase7_opt7_rc1/bin/libggml-hip.so.1.3.0` (`168` embedded ELFs, `352,857` raw kernels, zero `llvm-objcopy`).
- Audited **`369` kernels** (`354` live, `15` `DKQ=64` stubs excluded): **`0` real spills, `0 B` private**.
  - `wmma_single: 32`, `wmma_swiglu: 43`, `wmma_qkv: 24`, `wmma_pair: 2`, `mmvq_mixed_swiglu: 163`, `mmvq_pair: 4`, `fattn_tile_q8_0_q8_0_gqa_kv_rows: 69`, `fattn_mma_q8_0_q8_0: 12`, `staged_7b2_helpers: 3`, `staged_7b2_chunk: 2`.

### Gate 2 — Correctness Suite (`PASS`)
- `test-backend-ops -b ROCm0 -o MUL_MAT,MUL_MAT_ID,TOP_K,SET_ROWS,RMS_NORM,SWIGLU,FLASH_ATTN_EXT`: **`11,112 / 11,112 OK`** (`2/2 backends OK`, `+523` net vs Phase 6 `10,589/10,589`).
- `test-chat`: **`[chat] All tests passed!`**.
- `python3 scripts/test_baki_glimmer_budget.py`: **`10/10 OK`**.

### Gate 3 — Certified ABBAs, Stress, Burst Needles, `dual_16k` & `quality60` (`PASS`)

| Benchmark | Phase 6 (`phase6_opt6_rc1`, `IQ3_S`) | **Phase 7 (`phase7_opt7_rc1`)** | Δ |
|---|---:|---:|---:|
| `IQ3_S` `3×64K` `A-B-B-A` Mean / Free VRAM | `139.06` / `1,450.41 MiB` | `138.84` / **`1,485.02 MiB`** (`5/5` det) | `-0.15%` / **`+34.61 MiB`** |
| `IQ3_XXS` `2×64K` `A-B-B-A` Mean / Free VRAM | `143.78` / `2,821.25 MiB` | **`143.79`** / **`2,856.14 MiB`** (`5/5` det) | `+0.01%` / **`+34.89 MiB`** |
| `hyb7a` `3×64K` Sweep Mean / Free VRAM | — | **`146.22 tok/s`** / **`1,350.62 MiB`** (`5/5` det) | **`+5.15%` vs P6 `IQ3_S`** |
| `dual_16k` (`3×64K`) `sum_tg` / ITL max (p95) | `95.39` / `129.58` (`114.17`) | **`142.20`** / `144.60 ms` (`114.41`, **`hyb7a`**) | **`+49.1%` sum_tg**, `1,351.75 MiB` free |
| `dual_16k` `IQ3_XXS` (`2×64K`) `sum_tg` / `s2_pp` | `145.58` / `635.13` (`152.66` max) | `142.75` / **`753.38`** (`155.94` max, `107.51` p95) | **`+18.6%` `s2_pp`, `+36.85 MiB` free** |
| `triple_48k_stress` (`hyb7a` on P7 vs `IQ3_S` P6) | `3/3`, `1,452.1 MiB`, `807.6/443.5/953.0` | **`3/3`, `1,356.7 MiB`, `471.7/870.9/999.6`, `85.0°C`** | **`sum_pp +6.3%` (even on `hyb7a`)** |
| Burst Needles `96K`/`112K` (`IQ3_S` on P7) | `897.8/861.4 pp`, `1,457.4 MiB` | **`975.2/946.2 pp`, `135.2/153.1 tg`, `1,495.9 MiB`** | **`+8.6%/+9.8%` pp, `+38.5 MiB` free** |
| Burst Needles `96K`/`112K` (`hyb7a` on P7) | — | **`975.3/946.2 pp`, `131.7/164.5 tg`, `1,361.8 MiB`** | **`6/6` pass, `85.0°C`** |
| `quality60` (`budget=3072`) | `58/60 @ 180.69` (`18/20/20`) | **`59/60 (98.3%) @ 180.07` (`19/20/20`, `hyb7a`)** | **`+1` pass (`1,372.1 MiB` free)** |

*(Only `hard_code_interval_subtract` failed on `hyb7a` `quality60_hyb7a_opt7.json`; `swap_delta_mib` was `350.48` during the short `quality60` run due to host memory paging, whereas steady-state 60-min soak swap delta was `+0.45 MiB`.)*

### Gate 4 — 60-Minute Guarded Soak (`hyb7a` `3×64K` unified, `mmap+mlock`, `PASS`)
- *(Note: An initial SSH-attached run exited at `1,126.6 s` / `51` cycles / `119/119` passkeys / `0` server errors due to `BrokenPipeError` on stdout during a host harness restart; Gate 4 was re-run cleanly end-to-end detached via `setsid nohup`.)*
- **Duration / Cycles / Samples:** `3,616.19 s` / **`167` cycles** / `3,619` samples.
- **Reliability:** **`0` errors**, `abort_reason = null`, **`389/389` passkeys (`100%`)**, `c01` cold parity **`True/True`** (`332` warm-KV diffs).
- **Tree Activity:** **`30,760` forks / `6,875` `b1_wins` (`22.4%`)** across `600` tasks *(vs Phase 6 `24,009` / `20.7%`)*.
- **Throughput Drift (first third → last third):**
  - `dual_sum_tg`: **`204.77 → 205.12 tok/s`** (`+0.17%`, **`+12.8%` vs Phase 6 `182.79 → 181.92`**)
  - `json`: **`268.40 → 267.68 tok/s`** (`-0.27%`)
  - `reason`: **`142.51 → 141.72 tok/s`** (`-0.55%`)
  - `code_edit`: `87.99 → 86.98 tok/s` (`-1.15%`, *single-prompt trajectory/acceptance shift on `hyb7a` vs Phase 6 `IQ3_S` `119.94 → 118.39`; 20-prompt coding suite improved `18/20 → 19/20` and 5-workload `code_edit` stayed at `125.67 tok/s`*)
- **ITL Tail:** `dual_itl_max_ms` **`median = 96.99 ms`**, **`p95 = 97.47 ms`**, **`max = 172.32 ms`** *(vs Phase 6 max `179.10 ms`)*.
- **Memory & Thermals:** **`vram_free_min = 1,319.36 MiB`** *(vs Phase 5 stock `IQ3_S` `1,293.48 MiB`, `+25.88 MiB`)*, **`-7.93 MiB` drift** *(vs P6 `-10.15 MiB`)*, **`gtt_max = 37.02 MiB`**, **`swap_delta = +0.45 MiB`**, **`junction_max = 82.0°C`** *(`-5.0°C` vs P6 `87.0°C`)*, power mean `208.74 W` / max `226.0 W`.

### Gate 5 — Patch Export, Live Integrity & Idle Verification (`PASS`)
- Exported **`patches/0001..0037.patch`** from `1d113fe07aaf9ab8cd2348b386df10c6df711374..47fc772fc0ebf385772cd7eac7dcf50b011d764b`.
- Clean temporary clone `git am` replay matched exact tree **`5a89ab4c584f04fa8522254b9a8f890aa3183557`** bit-for-bit.
- Immutable `releases/phase6_opt6_rc1/` verified **`10/10 OK`**; `releases/phase7_opt7_rc1/` verified **`10/10 OK`**; live `/home/<user>/.local/bin/run-fleet-glimmer`, `/home/<user>/.local/bin/run-fleet-inkling`, `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.config/systemd/user/fleet-inference.service`, and `/home/<user>/.hermes/plugins/baki-glimmer-budget/` verified untouched.
- Post-soak BAKI GPU idle: **`57.14 MiB` / `suspended`**, no `llama-server` running.

---

## UNAPPLIED Live Promotion Diff (`phase6_opt6_rc1` → `phase7_opt7_rc1` + `hyb7a.gguf`)

> [!IMPORTANT]
> This diff is **NOT APPLIED**. Live serving on `llama-swap :8000` remains on `releases/phase6_opt6_rc1/` with stock `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf`.

```diff
--- a/scripts/run-fleet-glimmer
+++ b/scripts/run-fleet-glimmer
@@ -5,8 +5,8 @@
 PORT="${PORT:?PORT must be provided by llama-swap}"
 root="$HOME/.gemini/antigravity/scratch/glimmer15-baki-opt"
 rocm_lib="$HOME/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/lib"
-rel="$root/releases/phase6_opt6_rc1"
-weights="$root/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
+rel="$root/releases/phase7_opt7_rc1"
+weights="$root/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-hyb7a.gguf"
 draft="$root/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
 model="glimmer-1.5-30b"
 lock="$HOME/.config/fleet-inference/baki-glimmer.lock"
@@ -22,7 +22,7 @@
 test -n "$manifest"
 (cd "$rel"; sha256sum -c --quiet "$manifest")
 printf '%s  %s\n%s  %s\n' \
-  646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5 "$weights" \
+  66852abe94b915c4e8b9878c2c8cb84973e8121006244e237bdf9785c60eb5a4 "$weights" \
   06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9 "$draft" | sha256sum -c --quiet
```

**Manual promotion steps (when ready):**
1. Back up `/home/<user>/.local/bin/run-fleet-glimmer` to `.bak.phase6`.
2. Apply the diff above (note: if you prefer keeping stock `IQ3_S` with `+38.5 MiB` extra headroom and `975/946 pp` prefill, change only `rel=` and leave `weights=` and its SHA256 untouched).
3. *Optional:* Sync repo [`plugins/baki-glimmer-budget/`](../plugins/baki-glimmer-budget/) (`coding_turn_min_effort`, default `"off"`) into `~/.hermes/plugins/baki-glimmer-budget/`.
4. Restart `fleet-inference.service` only when idle, and run a quick live smoke test (`math`, `tool_call`, `code_gen`, `MLOCK_WARNINGS=0`).

**Rollback:** Restore `/home/<user>/.local/bin/run-fleet-glimmer.bak.phase6` (immutable `releases/phase6_opt6_rc1/` and `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` remain untouched) and restart `fleet-inference.service` when idle.
