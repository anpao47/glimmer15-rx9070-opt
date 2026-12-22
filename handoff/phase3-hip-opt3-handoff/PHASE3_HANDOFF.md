# Phase 3 Handoff — `glimmer15-opt3` (`IQ3_S` `2×64K` Primary Target & RDNA 4 `WMMA` Occupancy/Prefill)

**Created:** 2026-12-22  
**Campaign Repo:** `https://github.com/anpao47/glimmer15-baki-opt` (`main`, Phase 2 tag **`glimmer15-opt2-rc1`**)  
**Previous Phase:** [`handoff/PHASE2_REPORT.md`](../PHASE2_REPORT.md) (`runs/phase2/MANIFEST.json`)  
**Machine-Readable State:** [`state_phase3.json`](state_phase3.json)  
**Starting Prompt:** [`GOAL_PHASE3_PROMPT.md`](GOAL_PHASE3_PROMPT.md)

---

## 1. Provenance, Live Cutover & Immutable References

| Item | Value |
|---|---|
| **Local Workspace (`GYLF`)** | `/home/<user>/Projects/glimmer15-baki-opt` (`origin`: `https://github.com/anpao47/glimmer15-baki-opt.git`, branch `main` HEAD `b94305a`, Phase 2 tag `glimmer15-opt2-rc1` at `5879673`) |
| **Target Host (`BAKI`)** | `ssh baki` (`<BAKI_HOST>`) — Ryzen 7 7800X3D (8c/16t Zen 4, AVX-512), `30 GiB` usable DDR5, SN850X 2 TB (`1.5 TiB` free), **RX 9070 (`gfx1201`, `16,304 MiB`, PCIe 5.0 ×16)** |
| **BAKI Isolated Scratch** | `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt` |
| **Upstream `llama.cpp` Base** | `.../glimmer15-baki-opt/llama.cpp` pinned at **`471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5`**; Phase 2 branch **`glimmer15-opt2`** HEAD **`0743da2851d7b70384ed571607c129ef0b64acc2`** (`patches/0001..0020`) |
| **Phase 3 Branch & Build Dir** | Create branch **`glimmer15-opt3`** off **`0743da2`**; build in **`build-hip-opt3/`** (`-DLLAMA_BUILD_TESTS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`) |
| **Immutable References (DO NOT TOUCH)** | • **Live Phase 2 release:** `.../releases/phase2_opt2_rc1/` (`llama-server` SHA `2bb4fd6f...`, `libggml-hip.so.1.3.0` SHA `f6896717...`)<br>• **Rollback Phase 1 release:** `.../releases/phase1_opt1_rc1/` (`llama-server` SHA `5fe4ba70...`, `libggml-hip.so` SHA `a5055c1d...`)<br>• **Stock Phase 0 HIP:** `.../build-hip/` (`471dec17aa`)<br>• **Stock Phase 0 VK1:** `.../build-vk/` (`471dec17aa`) |
| **Live `llama-swap` (`:8000`)** | `~/.config/llama-swap/config.yaml` (`fleet-inference.service`, `LimitMEMLOCK=infinity`) serves **`glimmer-1.5-30b`** (`/home/<user>/.local/bin/run-fleet-glimmer` → `phase2_opt2_rc1`, `IQ3_XXS`, `--load-mode mmap+mlock --prefill-itl-target-ms 140 --prefill-itl-min-chunk 64 --prefill-itl-decode-prio 1`) alongside **`inkling-2-mini`** (`run-fleet-inkling`, `ttl: 600`) |
| **Host Swap Hygiene (Already Applied)** | `vm.swappiness=10` (`/etc/sysctl.d/99-baki-inference.conf`), `LimitMEMLOCK=infinity` (`/etc/systemd/system/user@.service.d/memlock.conf` + `fleet-inference.service` + live `prlimit` on `llama-swap`) |
| **Primary Phase 3 Target (`IQ3_S`)** | `.../models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (already on BAKI, `13,442,362,880 B`, SHA `646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5`) |
| **Live Phase 2 Fallback (`IQ3_XXS`)** | `.../models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`11.75 GiB`, SHA `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762`) |
| **Promoted Draft (`Q4_K_M`)** | `.../models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (Unsloth INT4-QAT, `1.755 GiB`, SHA `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9`) |

---

## 2. Hard Safety & Engineering Invariants

1. **Zero changes to live serving during Phase 3 dev:** NEVER modify `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.local/bin/run-fleet-glimmer`, `/home/<user>/.local/bin/run-fleet-inkling`, `/home/<user>/.config/systemd/user/fleet-inference.service`, `.../releases/phase2_opt2_rc1/`, `.../releases/phase1_opt1_rc1/`, `inkling2-baki-starter-kit/`, `~/.local/share/baki-inkling2/`, `build-hip/`, or `build-vk/`. Only read-only reuse `toolchain/cmake` and `toolchain/rocm-10.3.0a20261126`.
2. **Test isolation & GPU guards:** Bind test servers strictly to `127.0.0.1:8092`. Run `python3 scripts/baki_guard.py preflight` before every GPU run (`pgrep -x llama-server` empty, `card1 < 200 MiB` — confirm `llama-swap` is idle before benchmarking!). Abort at junction `>= 98°C` or free VRAM `< 512 MiB`. Verify clean idle recovery (`~57 MiB` `suspended`).
3. **Compiler & parity discipline:**
   - Every new/modified `gfx1201` kernel MUST pass AMDHSA `.hip_fatbin` ELF audit (**`0` real spills / `0 B` private**; filter `NO_DEVICE_CODE` stubs `vgpr==37 && vspill==0 && priv==16`).
   - `100%` `test-backend-ops -b ROCm0` (`MUL_MAT`, `MUL_MAT_ID`, `TOP_K`, `SET_ROWS`, `RMS_NORM`, `SWIGLU`) + `test-chat` (cwd=`llama.cpp`) PASS.
   - Counterbalanced ABBA vs immutable `releases/phase2_opt2_rc1/` (and regression-check `IQ3_XXS` alongside `IQ3_S`). Revert regressions.
4. **Git discipline:** Never push to external upstream `llama.cpp` remotes. Export clean patch series (`patches/0001..*.patch`, verified byte-identical via `git am` on `471dec17aa`) and commit/push only to `origin/main` (`anpao47/glimmer15-baki-opt`). Never track raw `.csv`, `.log`, `.db`, binaries, or API keys.

---

## 3. Verified Phase 2 Baselines, `IQ3_S` Audit & Remaining `rocprofv3` Profile

### Certified Phase 2 `IQ3_XXS` Baselines (`2×64K`, `q8_0/q8_0`, `140/64/decode-prio=1`)
- **Raw `llama-bench` (`-fa 1`):** `d0 tg128 = 41.44` *(beats stock VK1 `41.17`)*, `d8K tg128 = 40.42`, `d49K tg128 = 38.48`, `d0 p16 = 425.48`, `d0 p32 = 570.20`, `d0 p512 = 1,248.75`, `d0 p2048 = 1,232.10`.
- **`DFlash-2` 5-Workload Mean:** **`133.10 tok/s`** (`code_gen 66.91`, `code_edit 128.42`, `reason_low 123.10`, `reason_med 91.03`, `json_structured 256.06`).
- **`2×64K` Footprint:** `load = 2.77 s`, `13,434.8 MiB` used / **`2,869.2 MiB` free** (`2,708.9` min), `37.1 MiB` GTT, `0.0 MiB` swap delta.
- **Long-Context:** `16K` `1,123.4 pp / 100.1 tg`, `48K` `1,058.2 pp / 94.3 tg`, `56K 3-depth` **`3/3` PASS (`1,040.8 pp / 143.9 tg`)**.
- **`dual_16k`:** **`sum_tg = 129.20 tok/s`**, `3/3` passkeys, Slot-1 **`itl_max = 151.2 ms` / `p95 = 139.1 ms`**.
- **60-Min Soak (`172` cycles):** `0` errors, `401/401` passkeys, `-3.70 MiB` VRAM drift, `0.0 MiB` swap delta, `86.0°C` max.

### Track 2D Pre-Fusion `IQ3_S` Baseline (`2×64K`, `q8_0/q8_0`, `140/64/decode-prio=1`, `33/52` fused FFN layers)
- **`DFlash-2` 5-Workload Mean:** **`133.78 tok/s`** (`code_gen 101.64` **+51% vs `IQ3_XXS`!**, `code_edit 94.02`, `reason_low 119.75`, `reason_med 97.89`, `json_structured 255.58`).
- **`2×64K` Footprint:** `load = 3.88 s`, **`2,089.7 MiB` loaded free / `1,885.0 MiB` min free**, `37.1 MiB` GTT, `0.0 MiB` swap delta *(still `+310 MiB` more headroom than live `inkling-2-mini` `1,576 MiB`!)*.
- **`dual_16k`:** `sum_tg = 85.13 tok/s`, `3/3` passkeys, Slot-1 **`itl_max = 150.3 ms` / `p95 = 139.3 ms`**.
- **Quality Gate (`budget=2048`):** `17/18` (`172.40 tok/s`), **`35/36` (`170.30 tok/s`)** — **`12/12` coding**, **`12/12` tool-calling**, `11/12` reasoning (only miss: `math_tiling_2x8` truncated at `2,048` thinking budget with `tail=''`, whereas live serves `3,072`). Compare vs `IQ3_XXS` `35/36 @ 161.79` (real bug on `code_rpn_eval`) and `inkling-2-mini V21` `36/36 @ 148.58` (`+68.3 MiB` swap).

### Post-Phase-2 `rocprofv3` Profile (`IQ3_XXS`, `DFlash-2 n=96`: **`887.65 ms`**, `32,131` calls)
| Kernel Family | Duration | Share | Calls | Roofline / Headroom |
|---|---:|---:|---:|---|
| **`mul_mat_q_few_wmma` + `wmma_swiglu`** (`p=5..16`) | **`533.17 ms`** | **`60.1%`** | `6,120` | `p=16` = `37.6 ms/step` (`264 GB/s`) vs `n=1` `24.1 ms` (`412 GB/s`) — **compute/occupancy bound (~13.5 ms/step gap!)** |
| **`mul_mat_q` `J=32/80`** (prefill) | **`190.29 ms`** | **`21.4%`** | `844` | Scalar-unpacked `dp4a` `MMQ`, NOT RDNA 4 `4×`-faster INT8 `WMMA` |
| `mul_mat_vec_q` (`n=1..4`) | `76.36 ms` | `8.6%` | `1,178` | Already ~`412 GB/s` (~75–80% of RX 9070 GDDR6 ceiling) |
| `flash_attn` / `rms_norm` / `q8_1` / `fwht` / `top_k` | `61.31 ms` | `6.9%` | — | Individually `< 3%` — skip |

### Missing `IQ3_S` `(ffn_up, ffn_gate)` SwiGLU Pairs (`15` pairs / `19` layers of `52`)
All non-float tensor types in `IQ3_S.gguf` are already supported by `mul_mat_q_few_wmma`.
- **14 compatible `D4` pairs (`18` layers — add in Track 3A):**
  `IQ1_M+IQ2_S (1)`, `IQ1_S+Q3_K (1)`, `IQ2_XXS+IQ2_XS (1)`, `IQ2_XXS+IQ3_S (1)`, `IQ3_XXS+IQ4_XS (1)`, `IQ3_XXS+Q2_K (1)`, `IQ3_XXS+Q3_K (2)`, `Q2_K+IQ2_XXS (1)`, `Q2_K+IQ3_XXS (2)`, `Q3_K+IQ2_S (1)`, `Q3_K+IQ3_S (2)`, `Q3_K+IQ3_XXS (1)`, `Q3_K+Q2_K (2)`, `Q3_K+Q3_K (1)`.
- **1 incompatible mismatched `ds_layout` pair (`1` layer — leave unfused):**
  `IQ3_XXS+Q4_K (1)` (`D4` vs `DS4`).

---

## 4. Phase 3 Execution Order (`Tracks 3A → 3B → 3C → 3D → 3E → 3F`)

### Track 3A — `IQ3_S` Full FFN SwiGLU Fusion & Baseline Profiling
1. Branch `glimmer15-opt3` off `0743da2`; configure `build-hip-opt3/` (`-DLLAMA_BUILD_TESTS=ON`). Keep `releases/phase2_opt2_rc1/` untouched.
2. Add the **14 compatible missing `IQ3_S` `(up, gate)` pairs** (`18` layers → **`51/52` fused**) to `MMQ_FEW_WMMA_SWIGLU_PAIRS` (`mmq-few.cu`) and `MMVQ_MIXED_SWIGLU_PAIRS` (`mmvq.cu`). Enforce **`0` spills / `0 B` private** on every new pair, `MUL_MAT` + `SWIGLU` 100% PASS.
3. Capture `IQ3_S` baselines: raw `llama-bench` (`d=0, 8K, 49K`, `p=16,32,64,512,2048`, `tg128`), `rocprofv3` (`DFlash-2 n=96`, `--output-format rocpd`), `dflash_sweep`, and `dual_16k` (measure recovery from `85.13 tok/s`).

### Track 3B — Close the `p=16` `WMMA` Occupancy & Throughput Gap (`60.1%` of GPU time)
1. Reduce VGPR pressure in `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `Q2_K`, `Q3_K` `mul_mat_q_few_wmma` / `wmma_swiglu` decoders (currently `183–256` VGPRs, 1 block/CU) to unlock **2+ waves/SIMD** occupancy.
2. Sweep **`MMQ_FEW_NROWS=32`** (halves `src1_q` reads across 2× output rows) and **`NWARPS` (`4` vs `8`)** per quant type.
3. Fuse sibling `attn_q + attn_k + attn_v` projections (`Q8_0` alone fires `1,456` calls / `11.1 ms`).
4. Target: `p=16: 425 → 500–560 tok/s`, `DFlash-2` 5-workload mean `133 → 150–165+ tok/s`. Verify on **both** `IQ3_S` and `IQ3_XXS`.

### Track 3C — RDNA 4 `WMMA` Prefill (`J=32/64/128`, `21.4%` of GPU time + Long-Context TTFT)
1. Extend RDNA 4 `v_wmma_i32_16x16x16_iu8` tiles to `J=32/64/128` for `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `Q2_K`, `Q3_K` (replacing scalar `dp4a` `MMQ` on prefill).
2. Enforce `0` real spills / `0 B` private, `MUL_MAT` 100% PASS.
3. Target: `p512 / p2048` prefill `1,248 → 1,600–2,000+ tok/s` (`-25–40%` `16K/48K` TTFT and tighter concurrent `dual_16k` chunk stalls).

### Track 3D — Speculative 2-Branch Tree Verification for Coding & Reasoning
1. Exploit `DFlash-2`'s top-`k` selector lattice to verify a **small 2-branch tree** (total draft nodes `<= 15` → same `~37 ms` target verify cost) when selector confidence drops at early draft positions.
2. Target: lift `code_gen` (`14–25%` acceptance) and `reason_med` (`22–24%`) without regressing `json_structured` (`75%`). Revert if net neutral or non-deterministic.

### Track 3E — Dedicated `IQ3_S` Quality, Memory-Margin & Stress Suite
1. **Live-budget `quality36` (`--reasoning-budget 3072`):** Re-run `quality_screen_v2.py` at live `3,072` budget to verify whether `IQ3_S` reaches **`36/36`** (clearing `math_tiling_2x8`).
2. **Harder Discriminative 60-Item Quality Suite (`quality_screen_v3.py`):** Extend `quality_screen_v2.py` with **24 harder tasks** (`8` multi-step bug-fix/edge-case coding, `8` competition-style math & logic, `8` multi-turn/parallel BFCL tool calls & strict JSON schema) and run side-by-side on **`IQ3_S` vs `IQ3_XXS` vs read-only `inkling-2-mini V21`**.
3. **`IQ3_S` Long-Context (`16K / 48K / 56K 3-depth` Needle + Multi-Hop QA):** Verify `3/3` needles PASS, `56K` pp/tg speed, and peak VRAM headroom.
4. **Worst-Case Dual-Slot VRAM Margin Stress (`dual_48k` / near-full `2×64K`):** Concurrently fill **both** slots to `48K–56K` tokens with active `DFlash-2` checkpoints on `IQ3_S`. Require zero OOM, GTT `< 100 MiB`, and free VRAM safely `>= 1,200 MiB` (well above the `512 MiB` abort guard).
5. **True `--load-mode mmap+mlock` Verification:** Confirm zero `mlock` warnings under `LimitMEMLOCK=infinity` + `vm.swappiness=10` and `0.0 MiB` swap delta across load + inference.

### Track 3F — 5-Gate Certification (`IQ3_S` Primary + `IQ3_XXS` Regression) & Promotion Prep
1. **Gate 1 (ELF):** `0` real spills / `0 B` private across every new/modified `gfx1201` kernel (incl. all 14 new `IQ3_S` SwiGLU pairs).
2. **Gate 2 (Correctness):** `test-chat` + `test-backend-ops -b ROCm0` (`MUL_MAT`, `MUL_MAT_ID`, `TOP_K`, `SET_ROWS`, `RMS_NORM`, `SWIGLU`) + `7/7` `baki-glimmer-budget` tests 100% PASS.
3. **Gate 3 (ABBAs):** Counterbalanced ABBAs of `opt3` (`IQ3_S` AND `IQ3_XXS`) vs immutable `releases/phase2_opt2_rc1/`, `5/5` bit-exact self-parity, `dual_16k <= 180 ms` ITL, `dual_48k` stress PASS, `quality_screen_v3.py` table.
4. **Gate 4 (60-Min Guarded Soak on `IQ3_S` at `2×64K` w/ `mmap+mlock`):** `0` errors, `0` thermal aborts, `100%` passkeys, flat VRAM/throughput drift, `0.0 MiB` swap delta, clean idle return (`~57 MiB / suspended`).
5. **Gate 5 (Export & Promotion Diff):** Stage `releases/phase3_opt3_rc1/`, export `patches/0001..*.patch` (`git am`-verified byte-identical on `471dec17aa`), write `runs/phase3/MANIFEST.json` + `handoff/PHASE3_REPORT.md`, update `README.md` & `CAMPAIGN_PLAN.md`, commit/push/tag `glimmer15-opt3-rc1`, and present an **unapplied** promotion diff (`phase2_opt2_rc1` `IQ3_XXS` → `phase3_opt3_rc1` `IQ3_S`) if `IQ3_S` wins on quality and clears all memory/latency gates.

---

## 5. Explicit Skip / Already-Disproven List
- `LLAMA_DFLASH_VOCAB_MAP` freq/BPE-prefix shortlist (`48K=114.49`, `64K=121.45`, `96K=127.22` vs `off=134.04` — disproven in Phase 2C)
- `--spec-dflash-adaptive` linear `{7,11,15}` EWMA (`131.99` vs `134.04` — disproven in Phase 2C; use Track 3D tree verification instead)
- `DFlash-2` FFN `Q4_K → IQ4_NL` (`122.71` vs `134.04`, identical byte size `71.30 MiB/tensor` — disproven in Phase 2C)
- Further `top_k` (`0.2%`), `fwht` (`0.8%`), `rms_norm` (`2.2%`), `flash_attn` (`2.9%`), or `n=1` `MMVQ` micro-tweaks (already at `~412 GB/s`)
