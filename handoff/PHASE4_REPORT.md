# Phase 4 Certification Report — `glimmer15-opt4-rc1` (`--kv-unified` + 2-Branch `DFlash-2` Tree Verification on BAKI RX 9070 HIP)

**Date:** 2026-12-23  
**Campaign Repo:** `anpao47/glimmer15-baki-opt` (`main`, tag **`glimmer15-opt4-rc1`**)  
**Target Host (`BAKI`):** `AMD Radeon RX 9070` (`gfx1201`, `16,304 MiB` GDDR6, `ROCm 10.3.0a20261126`), Ryzen 7 7800X3D  
**`llama.cpp` Base / HEAD:** `471dec17aa` → `6c979d7` (Phase 3) → **`333fa56`** (branch `glimmer15-opt4`, **32 patches** `0001..0032`, `git am`-verified exact tree `b9877e7d55a421c1692a4e2bbf62f2a90b1525f0`)  
**Staged Release:** `releases/phase4_opt4_rc1/` (`llama-server` SHA `7d39d46b...`, `libggml-hip.so.1.3.0` SHA `7dc2b194...`, `10/10 OK`)  
**Live Serving Status:** Immutable `releases/phase3_opt3_rc1/` (`IQ3_S` `3×64K` non-unified) remains live on `llama-swap :8000` until operator approves the **unapplied** promotion diff in §6.

---

## 1. Executive Summary (`GSQ-RCO IQ3_S`, `3×64K` Unified KV Pool `-np 3 -c 196608 --kv-unified`, `q8_0/q8_0`)

All **5 certification gates PASS**. Phase 4 unlocks two major capabilities on top of Phase 3's `gfx1201` kernel stack with **zero new kernel regressions**:
1. **`--kv-unified` dynamic KV pool (`192K` shared across `3` slots):** Single requests now burst cleanly to **`96K`–`112K` tokens** (`6/6` needles recalled, `1,340.35 MiB` free min, `37.09 MiB` GTT) while worst-case concurrent `triple_48k_stress` (`45.2K + 45.2K + 41.6K`) still passes `3/3` with `1,337.91 MiB` free min.
2. **2-branch speculative tree verification (`0032`, `<= 15` total draft nodes, opt-in default `0.0`):** Forks a rank-2 branch (`L1=4`) from `DFlash-2`'s top-`k=16` selector lattice whenever `p1 < 0.75` at early draft positions `m ∈ {0..3}` under greedy decoding — fitting in the exact same `p=16` WMMA wave with **zero extra SWA allocation**.

### Headline Results (`releases/phase4_opt4_rc1/` vs immutable `releases/phase3_opt3_rc1/`)
| Metric (`GSQ-RCO IQ3_S`, `3×64K`) | Phase 3 (`phase3_opt3_rc1`, non-unified) | **Phase 4 (`phase4_opt4_rc1`, unified + `tree_075`)** | Δ |
|---|---:|---:|---:|
| **`DFlash-2` 5-Workload `A-B-B-A` Mean** | `133.91 tok/s` *(131.64 P3 2×64K ref)* | **`140.06 tok/s`** *(5/5 self-det)* | **`+4.60%`** *(+6.4% vs P3 ref)* |
| `code_gen` / `code_edit` (`A-B-B-A`) | `99.57` / `71.97 tok/s` | **`111.20` / `99.50 tok/s`** | **`+11.69%` / `+38.25%`** |
| `reason_low` / `reason_med` (`A-B-B-A`) | `137.89` / `86.24 tok/s` | `138.20` / `86.11 tok/s` | `+0.23%` / `-0.15%` |
| `json_structured` (`A-B-B-A`) | `273.86 tok/s` *(260.11 P3 ref)* | `265.30 tok/s` *(bit-exact)* | `-3.13%` *(+2.0% vs P3 ref)* |
| `dual_16k` Concurrent `sum_tg` (`3×64K`) | `78.83 tok/s` | **`95.43 tok/s`** | **`+21.1%`** |
| `dual_16k` Slot-1 ITL Max / p95 (`3×64K`) | `176.43` / `139.89 ms` | **`131.22` / `113.16 ms`** | **`-45.2 ms` (`-25.6%`)** |
| `dual_16k` Slot-2 Prefill (`s2_pp`) | `518.66 tok/s` | **`561.52 tok/s`** | **`+8.3%`** |
| Single-Request Burst Ceiling | `64K` (fixed slot cap) | **`112K` (`96K` `3/3` + `112K` `3/3`)** | **`1.75×` max context** |
| `triple_48k_stress` (`45.2+45.2+41.6K`) | `3/3`, `1,347.73 MiB` free | **`3/3`, `1,337.91 MiB` free, `37.09` GTT** | `PASS` |
| `quality60` (20/20/20, `budget=3072`) | `59/60 @ 177.48 tok/s` | `58/60 @ 179.26 tok/s` *(coding 18, reason 20, tool 20)* | `+1.78 tok/s`, note in §2 |
| **60-Min Guarded Soak `dual_sum_tg`** | `158.98 tok/s` (`2×64K`) | **`182.48 tok/s` (`3×64K` unified!)** | **`+14.8%`** |
| **60-Min Guarded Soak Health** | `163 cyc / 0 err / 380/380` | **`160 cyc / 0 err / 373/373 / 21,361 forks (22.5% b1_wins)`** | `84.0°C` max, `-9.52 MiB` drift |

### `IQ3_XXS` Fallback Regression ABBA (`2×64K`, `phase4_opt4_rc1` unified+`tree_075` vs `phase3_opt3_rc1` non-unified)
| Metric | Phase 3 (`phase3_opt3_rc1`) | **Phase 4 (`phase4_opt4_rc1`)** | Δ |
|---|---:|---:|---:|
| `DFlash-2` 5-Workload `A-B-B-A` Mean | `150.64 tok/s` | `148.44 tok/s` *(5/5 self-det)* | `-1.46%` *(json `-7.12%`, opt-in `tree_p1=0.0`)* |
| `code_gen` / `code_edit` | `80.88` / `117.41` | **`86.05` / `119.83`** | **`+6.40%` / `+2.06%`** |
| `dual_16k sum_tg` / S1 ITL max | `137.61` / `161.57 ms` | **`149.26 tok/s` / `148.79 ms`** (`109.37` p95) | **`+8.5%`, `-12.8 ms`**, `3/3` passkeys |

---

## 2. Track-by-Track Summary

### Track 4B — `IQ3_S` Concurrent `dual_16k` Gap Diagnosed (`runs/phase4/track4b/`)
- **Finding:** **Zero kernel or `DFlash-2` co-batching bug.** (`log warnings = 0`, `rocprofv3` confirms clean fused `mul_mat_q_few_wmma` execution at `n=16` with no `MMVQ` fallback.)
- **True 2-slot active decode (`soak_8k_sync`, `n_draft=7`):** `IQ3_S` hits **`168.23 tok/s` (`2×64K`)** and **`167.49 tok/s` (`3×64K`)** — virtually matching `IQ3_XXS` (`171.97 tok/s`), with zero `3×64K` penalty.
- **Why standard `dual_16k` showed `86.7` vs `129.3`:**
  1. `decode_overlap_s = 0.0s`: `slot_a` decodes during `slot_b`'s prefill (`~27 tok/s`), then `slot_b` decodes solo (`~60 tok/s`).
  2. Active step latency is nearly identical (`IQ3_S 50.6 ms/step` vs `IQ3_XXS 48.1 ms/step`). The entire gap is prompt-specific `DFlash-2` acceptance variance (`~1.5/7` on terse prose `rch=316–452` vs `~3.5/7` on longer `<think>` reasoning `rch=2373–2520`). Even solo `slot_b` hits `56.0 tok/s` on both `IQ3_S` (`0.1059` accept) and `IQ3_XXS` (`0.1116` accept).
- **`p=1..32` `llama-bench` (`d=8192`) & `3×64K` Flag Sweep (`sweep_3x64k.json`):**
  - Wave quantization: `p=16 = 39.74 ms`, `p=24 = 57.95 ms (+46%)`, `p=32 = 66.89 ms`.
  - **`--spec-draft-batch-slots 1 --spec-draft-batch-n 7`** is the exact global optimum (`167.09 tok/s` `soak_8k_sync` vs `123.78/143.25` at `n=3,5` and `133.10–136.05` at `n=11,15`).
  - `140 ms` ITL target keeps `s1_itl_max = 152.89 ms` (`160 ms` lifts `s2_pp +6.0%` at `171.48 ms`). Retained `140/64/decode-prio=1`.

### Track 4A-1 — `--kv-unified` Dynamic KV Pool (`runs/phase4/track4a/kv_unified_*.json`)
- On AMD `gfx1201`, `fattn.cu:1045-1048` auto-disables `fused_kv_rows` and uses standard dense KQ masks over the unified single-stream KV cache (`n_stream = 1`, `size_swa = 6,656` cells for `np=3`). `common_base_params_to_speculative` automatically inherits `kv_unified = true` on `ctx_dft`.
- **Burst needles:** `96K` (`87,479` tok) `3/3 @ 923.26 pp / 130.89 tg`, `112K` (`102,045` tok) `3/3 @ 894.91 pp / 159.17 tg`, `vram_free_min = 1,340.4 MiB`, `gtt_max = 37.09 MiB`.
- **`triple_48k_stress`:** `pass=True` (`3/3`, `loaded_free = 1,584.1 MiB`, `+38 MiB` vs non-unified).
- **`dflash_sweep` × 2:** `134.53 / 134.41 tok/s` (`+2.2%` vs Phase 3 `131.64`), `5/5` bit-exact self-determinism.
- **`quality60`:** `58/60 @ 178.32 tok/s` (`coding 19/20`, `reasoning 20/20`, `tool_call 19/20` — sole extra miss `hard_tool_parallel_mixed_types` emitted semantically correct flat JSON keys matching `inkling2_v21`, caused by a greedy FA reduction tie-break rather than a KV bug).

### Track 4A-2 — 2-Branch Speculative Tree Verification (`0032`, `333fa56`)
- Implemented cleanly across 6 files (`common/common.h`, `common/arg.cpp`, `common/speculative.h`, `common/speculative.cpp`, `src/llama-batch.cpp`, `tools/server/server-context.cpp`, `+404/-27` lines, opt-in default `--spec-dflash-tree-p1 0.0`):
  - Uses `llama_batch_ext` `n_seq_max = LLAMA_MAX_SEQ` under `kv_unified` (`src/llama-batch.cpp:1344`), allocating zero extra SWA cells.
  - Forks Branch 1 (`L1 = 4`) from the distinct rank-2 token at the first `m ∈ {0..3}` with `p1[m] < 0.75`, capping `L0 + L1 <= 15` so target verification stays in one `p=16` WMMA wave.
  - Shares root + prefix `[0..m-1]` via `{slot.id, scratch_seq}`, commits winning Branch 1 KV with half-open `[p0, p1)` `seq_cp` followed immediately by `seq_rm(scratch_seq, -1, -1)`, and injects the exact `n_accepted + 1` winning `dev_features` rows into `ctx_dft` while target device buffers remain live.
- **12-point sweep (`tree_sweep_summary.json`):** `tree_075_b4_d4` won cleanly at **`140.42 / 140.39 tok/s` (`+4.21%` vs linear `134.75`, `5/5` bit-exact `full_sha16` self-determinism)**, `189` forks / `43` `b1_wins` (`22.8%`).
- **`quality60` (`tree_075_quality60.json`):** **`58/60 @ 179.26 tok/s`** (`reasoning 20/20`, `tool_call 20/20` passing `hard_tool_parallel_mixed_types @ 209.1 tok/s`, `coding 18/20` missing `hard_code_interval_subtract` + `hard_code_json_flatten` with sharply higher coding throughput: `dijkstra 82.6 → 95.4`, `bsearch 65.4 → 92.9`, `json_flatten 88.1 → 99.5`).

---

## 3. 5-Gate Certification Summary (`releases/phase4_opt4_rc1/`)

1. **Gate 1 — AMDHSA ELF Audit (`runs/phase4/cert/gate1_elf_audit.json`):** **PASS** — `164` embedded ELFs, **`268/268`** audited kernels (`wmma_single 32`, `wmma_swiglu 43`, `wmma_qkv 24`, `wmma_pair 2`, `mmvq_mixed_swiglu 163`, `mmvq_pair 4`), **`0` spills / `0 B` private** (`libggml-hip.so.1.3.0` unchanged from Phase 3's `580/580` `0`-spill audit).
2. **Gate 2 — Correctness (`runs/phase4/cert/gate2_correctness.json`):** **PASS** — `test-backend-ops -b ROCm0` **`5,838/5,838`** (`2/2` backends OK), `test-chat` **`All tests passed!`**, `test_baki_glimmer_budget.py` **`7/7 OK`**.
3. **Gate 3 — Counterbalanced ABBAs & Stress (`runs/phase4/cert/gate3_summary.json`):** **PASS** — `IQ3_S` `A-B-B-A` **`133.91 → 140.06 (+4.60%, 5/5 self-det)`**, `dual_16k` **`95.43 sum_tg / 131.22 ms max ITL`**, `triple_48k_stress` `3/3` (`1,337.91 MiB` free), `96K`+`112K` burst needles `6/6` (`1,340.35 MiB` free), `IQ3_XXS` `dual_16k` **`149.26 sum_tg / 148.79 ms max ITL`** (`-1.46%` `A-B-B-A`, `tree_p1=0.0` available). Raw `llama-bench` depth matched Phase 3 exactly (`d8K = 39.17 vs 39.16`, `d49K = 37.37 vs 37.37`).
4. **Gate 4 — 60-Minute Guarded Soak (`runs/phase4/cert/gate4_soak_60m.json`):** **PASS** — `3,608.97 s` (`160` cycles, `3,615` samples, `3×64K` unified + `tree_075`), **`0` errors**, **`abort_reason = None`**, **`373/373` passkeys (`100%`)**, **`21,361` tree forks / `4,809` `b1_wins` (`22.5%`)**, VRAM drift **`-9.52 MiB`** (`1,304.48 → 1,294.96 MiB` free), `gtt_max = 37.12 MiB`, `junction_max = 84.0°C`, `dual_itl_max_ms` median `99.87` / p95 `148.17` / max `194.95 ms`, throughput drift `dual_sum_tg -0.15%` (`182.76 → 182.48`), `code_edit +2.47%` (`91.88 → 94.15`), `json -0.31%`, `reason -1.86%`.
   - *Parity & swap notes:* `c01` matched cold reference (`True/True`, `eef445e1b3abfdb3` / `d934aa42ec30f1b2`); `c02..c160` shifted greedy tie-breaks once under warm KV reuse (`parity_mismatches=318`, identical to Phase 1–3 soaks). Swap rose `+241.09 MiB` solely during model load (`1,068.1 → 1,309.2 MiB`) because interactive SSH shells inherit `RLIMIT_MEMLOCK=8 MiB` (`failed to mlock 3417255936-byte buffer`); across `c01 → c160` swap was **dead flat (`-2.92 MiB`)**. Live `fleet-inference.service` already enforces `LimitMEMLOCK=infinity` (`MLOCK_WARNINGS=0`).
5. **Gate 5 — Patch Export & Hygiene:** **PASS** — `patches/0001..0032.patch` verified via clean `git am` replay onto `471dec17aa` with **exact tree hash match `b9877e7d55a421c1692a4e2bbf62f2a90b1525f0`**.

---

## 4. Immutable Live Assets & BAKI Idle Check

- `/home/<user>/.config/llama-swap/config.yaml`: untouched (`2026-12-22 13:51:16`)
- `/home/<user>/.config/systemd/user/fleet-inference.service`: untouched (`2026-12-22 17:57:11`)
- `/home/<user>/.local/bin/run-fleet-glimmer`: untouched (`2026-12-22 23:16:26`)
- `/home/<user>/.local/bin/run-fleet-inkling`: untouched (`2026-12-14 12:30:11`)
- `releases/phase1_opt1_rc1/`: **OK (12 files)**
- `releases/phase2_opt2_rc1/`: **OK (12 files)**
- `releases/phase3_opt3_rc1/`: **OK (11 files)**
- `releases/phase4_opt4_rc1/`: **OK (10 files)**
- BAKI GPU post-certification: **`suspended`, `57.14 MiB` used / `16,246.86 MiB` free**, `14.78 MiB` GTT.

---

## 5. Proposed Promotion Diff (UNAPPLIED — Awaiting Operator Approval)

Switches live `glimmer-1.5-30b` from `phase3_opt3_rc1` (`3×64K` non-unified) → **`phase4_opt4_rc1`** (`3×64K` `--kv-unified` + 2-branch `DFlash-2` tree verify `p1=0.75, branch_len=4, max_depth=4`), retaining `LimitMEMLOCK=infinity` + `--load-mode mmap+mlock` + `140/64/decode-prio=1` + `--reasoning-budget 3072`:

```diff
--- a/home/<user>/.local/bin/run-fleet-glimmer
+++ b/home/<user>/.local/bin/run-fleet-glimmer
@@ -5,7 +5,7 @@ umask 077
 PORT="${PORT:?PORT must be provided by llama-swap}"
 root="$HOME/.gemini/antigravity/scratch/glimmer15-baki-opt"
 rocm_lib="$HOME/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/lib"
-rel="$root/releases/phase3_opt3_rc1"
+rel="$root/releases/phase4_opt4_rc1"
 weights="$root/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
 draft="$root/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
 model="glimmer-1.5-30b"
@@ -44,13 +44,15 @@ trap 'exit 0' TERM INT
 "$bin" -m "$weights" --alias "$model" \
   --host 127.0.0.1 --port "$PORT" \
   --no-webui --no-webui-mcp-proxy \
-  -np 3 -c 196608 -ngl 99 -fa on \
+  -np 3 -c 196608 --kv-unified -ngl 99 -fa on \
   --device ROCm0 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 --jinja \
   --reasoning-format auto --reasoning-budget 3072 \
   --reasoning-budget-message $'\nOkay, I have thought enough. Let me give my final answer clearly now.' \
   --model-draft "$draft" -ngld 99 --spec-type draft-dflash \
   --spec-draft-device ROCm0 --spec-draft-n-max 15 \
   --spec-draft-batch-slots 1 --spec-draft-batch-n 7 \
+  --spec-dflash-tree-p1 0.75 --spec-dflash-tree-branch-len 4 \
+  --spec-dflash-tree-max-depth 4 \
   --load-mode mmap+mlock \
   --prefill-itl-target-ms 140 --prefill-itl-min-chunk 64 \
   --prefill-itl-decode-prio 1 9>&- &
```

**Instant Rollback:** Reverse the 3 hunks above back to `phase3_opt3_rc1` (non-unified). Or keep `phase4_opt4_rc1` with `--kv-unified` and set `--spec-dflash-tree-p1 0.0` to disable tree verification instantly.
