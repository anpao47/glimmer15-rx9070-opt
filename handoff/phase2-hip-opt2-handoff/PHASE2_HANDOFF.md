# Phase 2 Handoff — `glimmer15-opt2` (`Muse-Glimmer-1.5-30B-GSQ-RCO` on BAKI RX 9070 HIP)

**Created:** 2026-12-22  
**Campaign Repo:** `https://github.com/anpao47/glimmer15-baki-opt` (`main`, Phase 1 tag **`glimmer15-opt1-rc1`**)  
**Previous Phase:** [`handoff/PHASE1_REPORT.md`](../PHASE1_REPORT.md) (`runs/phase1/MANIFEST.json`)  
**Machine-Readable State:** [`state_phase2.json`](state_phase2.json)  
**Starting Prompt:** [`GOAL_PHASE2_PROMPT.md`](GOAL_PHASE2_PROMPT.md)

---

## 1. Provenance, Live Cutover & Immutable References

| Item | Value |
|---|---|
| **Local Workspace (`GYLF`)** | `/home/<user>/Projects/glimmer15-baki-opt` (`origin`: `https://github.com/anpao47/glimmer15-baki-opt.git`, branch `main`) |
| **Target Host (`BAKI`)** | `ssh baki` (`<BAKI_HOST>`) — Ryzen 7 7800X3D (8c/16t Zen 4, AVX-512), `30 GiB` usable DDR5, SN850X 2 TB (`1.5 TiB` free), **RX 9070 (`gfx1201`, `16,304 MiB`, PCIe 5.0 ×16)** |
| **BAKI Isolated Scratch** | `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt` |
| **Upstream `llama.cpp` Base** | `.../glimmer15-baki-opt/llama.cpp` pinned at **`471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5`**; Phase 1 branch **`glimmer15-opt1`** HEAD **`f7e85635399995beff7433d0f917c786f48b2ac7`** (`patches/0001..0013`) |
| **Phase 2 Branch & Build Dir** | Create branch **`glimmer15-opt2`** off **`f7e8563`**; build in **`build-hip-opt2/`** (`-DLLAMA_BUILD_TESTS=ON`, `-DAMDGPU_TARGETS=gfx1201 -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_NATIVE=ON`) |
| **Immutable References (DO NOT TOUCH)** | • **Live Phase 1 release:** `.../releases/phase1_opt1_rc1/` (`llama-server` SHA `5fe4ba70...`, `libggml-hip.so` SHA `a5055c1d...`)<br>• **Stock Phase 0 HIP:** `.../build-hip/` (`471dec17aa`)<br>• **Stock Phase 0 VK1:** `.../build-vk/` (`471dec17aa`) |
| **Live `llama-swap` (`:8000`)** | `~/.config/llama-swap/config.yaml` serves **both** `inkling-2-mini` (`/home/<user>/.local/bin/run-fleet-inkling`) and `glimmer-1.5-30b` (`/home/<user>/.local/bin/run-fleet-glimmer`, `ttl: 600`), plus `~/.hermes/plugins/baki-glimmer-budget/` |
| **Primary Model (`IQ3_XXS`)** | `.../models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`11.75 GiB`, SHA `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762`) |
| **Promoted Draft (`Q4_K_M`)** | `.../models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (Unsloth INT4-QAT, `1.755 GiB`, SHA `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9`) |
| **Optional Phase 2 Quality Backbone** | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` → `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (`10.01 GiB` GPU, `~1.7–1.8 GiB` free at `2×64K q8_0/q8_0`) |

---

## 2. Hard Safety & Engineering Invariants

1. **Zero changes to live serving during Phase 2 dev:** NEVER modify `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.local/bin/run-fleet-glimmer`, `/home/<user>/.local/bin/run-fleet-inkling`, `.../releases/phase1_opt1_rc1/`, `inkling2-baki-starter-kit/`, `~/.local/share/baki-inkling2/`, `build-hip/`, or `build-vk/`. Only read-only reuse `toolchain/cmake` and `toolchain/rocm-10.3.0a20261126`.
2. **Test isolation & GPU guards:** Bind test servers strictly to `127.0.0.1:8092`. Run `python3 scripts/baki_guard.py preflight` before every GPU run (`pgrep -x llama-server` empty, `card1 < 200 MiB` — confirm `llama-swap` is idle before benchmarking!). Abort at junction `>= 98°C` or free VRAM `< 512 MiB`. Verify clean idle recovery (`~57 MiB` `suspended`).
3. **Compiler & parity discipline:**
   - Every new/modified `gfx1201` kernel MUST pass AMDHSA `.hip_fatbin` ELF audit (**`0` real spills / `0 B` private**; filter `NO_DEVICE_CODE` stubs `vgpr==37 && vspill==0 && priv==16`).
   - `100%` `test-backend-ops -b ROCm0` on all modified ops + `test-chat` (cwd=`llama.cpp`) PASS.
   - Counterbalanced ABBA vs immutable `releases/phase1_opt1_rc1/` (and final ABBA vs stock `build-hip/`). Revert any experiment that regresses speed, parity, or memory ceilings (`>= 1,500–2,000 MiB` free VRAM at `2×64K`, `0.0 MiB` swap delta).
4. **Git discipline:** Never push to external upstream `llama.cpp` remotes. Export clean patch series (`patches/0001..*.patch`, verified byte-identical via `git am` on `471dec17aa`) and commit/push only to `origin/main` (`anpao47/glimmer15-baki-opt`). Never track raw `.csv`, `.log`, binaries, or API keys.

---

## 3. Verified Phase 1 Baselines & Remaining `rocprofv3` Profile (`glimmer15-opt1-rc1`)

### Certified Phase 1 Numbers (`2×64K`, `q8_0/q8_0`, Unsloth `Q4_K_M`, `n_max=15`, `batch-slots=1/batch-n=7`, `itl=110/64`)
- **Raw `llama-bench` (`-fa 1`):** `d0 tg128 = 40.34` (`+13.93%` vs stock `35.41`), `d8K tg128 = 39.32`, `d49K tg128 = 37.50`, `d0 p16 = 336.09` (`+13.29%`), `d0 p512 = 1,218.03`, `d0 p2048 = 1,206.39`. *(Target: beat stock Vulkan1 raw `tg128 = 41.17`!)*
- **`DFlash-2` 5-Workload Mean (`n_max=15`):** **`111.91 tok/s`** (`+20.36%` vs stock `92.98`; `code_gen 64.47`, `code_edit 95.34`, `reason_low 105.73`, `reason_med 82.24`, `json_structured 211.77`).
- **`2×64K` Footprint:** `load = 2.83 s`, `13,592.4 MiB` used / **`2,711.6 MiB` free** (`+170.4 MiB` vs stock), `37.1 MiB` GTT, `0.0 MiB` swap delta.
- **Long-Context:** `16K 1,100.0 pp / 80.9 tg`, `48K 1,038.4 pp / 85.2 tg`, `56K 3-depth` **`3/3` PASS (`120.55 tg`)**.
- **`dual_16k` & ITL (`110/64`):** `sum_tg = 93.88 tok/s`, `3/3` passkeys PASS, Slot-1 **`itl_max = 304.37 ms` / `p95 = 151.38 ms`** (`-84.1%` vs `1,919.71 ms`).
- **18-Item Paired Quality Screen (corrected `math_divisibility=0`):** `glimmer15-opt1` **`16/18`** (`coding 5/6 @ 143.9`, `reasoning 5/6 @ 83.9`, `tool 6/6 @ 178.5`, `2,702.9 MiB` free) vs `inkling-2-mini V21` **`18/18`** (`141.9 / 141.1 / 165.0`, `1,579.5 MiB` free).
- **30-Min Soak (72 cycles):** `0` errors, `168/168` passkeys, `-2.19 MiB` VRAM drift, `85°C` max, `+81.15 MiB` cold host swap (`swappiness=60`).

### Remaining `rocprofv3` Hotspot Budget (`1,051.35 ms`, `34,440` calls, `DFlash-2 n=96`)
| Kernel Family | Duration | Share | Calls | Phase 2 Track |
|---|---:|---:|---:|---|
| `mul_mat_q<*, J=16>` (target 16-tok verify) | **`~595 ms`** | **`~56.6%`** | `~5,000` | **2A** (`WMMA J=16`) + **2B** (`ffn_gate+up`) |
| `mul_mat_vec_q` (`MMVQ`, `n=1..8`) | **`115.55 ms`** | **`10.99%`** | `1,697` | **2B** (sibling dense `MMVQ`) |
| `mul_mat_q<*, J=32/80>` (prefill) | **`~120 ms`** | **`~11.4%`** | `~400` | **2A** (`J=32` spills + `J=32/80` tiles) |
| `mul_mat_q_few` (`DFlash-2` `Q4_K_M`) | **`54.88 ms`** | **`5.22%`** | `765` | **2C** (FFN quant + `mmq_few` cache) |
| `output.weight` (`IQ4_XS` `202K×6656`) | **`36.80 ms`** | **`3.50%`** | `28` | **2C** (freq-sorted shortlist `lm_head`) |
| `flash_attn` / `rms_norm` / `q8_1` / `fwht` / `top_k` | `~60 ms` | `< 6%` | — | **Skip (low ROI)** |

---

## 4. Phase 2 Execution Order (Tracks 2A → 2B → 2C → 2D → 2E)

### Track 2A — RDNA 4 `WMMA` `J=16` Dense `MMQ` + `J=32/80` Spill/Tile Audit (`~68%` of GPU time!)
1. **Branch & build setup:** Branch `glimmer15-opt2` off `f7e8563`; configure `build-hip-opt2/` (`-DLLAMA_BUILD_TESTS=ON`). Keep `releases/phase1_opt1_rc1/` untouched.
2. **RDNA 4 `WMMA` (`v_wmma_i32_16x16x16_iu8`) for `J=16` dense `MMQ`:** Extend `mul_mat_q_few_wmma` (already used by `DFlash-2` `Q4_K`!) or add a Wave32 `WMMA` `J=16` `MMQ` dot path covering the top 5 Glimmer backbone types:
   - `IQ3_S` (`10.85%`), `IQ3_XXS` (`9.87%`), `IQ2_S` (`8.59%`), `Q2_K` (`5.40%`), `Q3_K` (`5.10%`) — **`~40%` of total live runtime**.
   - Enforce `0 B` spill, `test-backend-ops -b ROCm0 -o MUL_MAT` (`3,174/3,174`), and target `p16: 336 → 380–420+ tok/s`.
3. **Fix pre-existing `J=32` `IQ2/IQ3` VGPR spills & tune `J=32/80` prefill tiles (`11.4%`):** Audit `IQ2*/IQ3* J=32` (`1–7` pre-existing stock spills) and sweep RDNA 4 `J=80` tile params for `16K`/`48K` prefill (`1,100 → 1,200+ tok/s`).
4. **Gate check:** ELF `0` real spills on all new/modified kernels + `MUL_MAT` 100% PASS + counterbalanced ABBA vs `releases/phase1_opt1_rc1/`.

### Track 2B — Fused Dense `ffn_gate + ffn_up + SwiGLU` & Sibling Dense `MMVQ`
1. **Fused `ffn_gate + ffn_up + SwiGLU` in `MMQ J=16`:** Lift the type/IQ restrictions in `ggml_cuda_should_fuse_mul_mat_q` for same-type IQ layers (and optionally mixed-type `D4` pairs sharing the exact same `src1_q8_1` tile in LDS). Eliminates `~133 MB/step` of intermediate `19,968 × 16 × 4 B` write+read traffic + `unary_gated<silu>`.
2. **Sibling dense `MMVQ` pair/triple (`STRATA 0059`, `11.0%`):** Fuse `Q/K/V/wqkv_gate` and `ffn_gate + ffn_up` at `n=1..8` to share `src1_q8_1` in registers and reduce dispatch overhead — targeting raw `tg128: 40.34 → 42–44+ tok/s` (surpassing stock Vulkan1 `41.17`!).
3. **Gate check:** ELF `0` real spills, `MUL_MAT` / `MUL_MAT_ID` / `GLU` 100% PASS, ABBA vs `releases/phase1_opt1_rc1/`.

### Track 2C — `DFlash-2` Adaptive `n_max`, Frequency-Indexed `lm_head` & Drafter Quant
1. **Adaptive per-slot `n_draft ∈ {7, 11, 15}`:** Track EWMA accepted length (or selector confidence) per slot — step down to `n_draft = 7` (`MMVQ J=8` fast verify!) when EWMA `< 4.0`, `11` for `4–7`, `15` for `> 7`. Target: lift `code_gen` (`64.5 tok/s`) and `reason_med` (`82.2 tok/s`) without hurting `json_structured` (`212+ tok/s`).
2. **Frequency-sorted vocab-remap `lm_head` for `DFlash-2` (`3.50%` / `1.31 ms/call`):** Build an offline frequency-ordered gather index of the top `32K–48K` tokens + all `2,048` control tokens (`[200000..202047]`). Apply ONLY to the draft model (`output.weight` stays full `202K` for target verify → 100% lossless parity!). Target: `-65..75%` draft `lm_head` latency.
3. **Unsloth `DFlash-2` FFN quant ablation & `mmq_few` `src1_q8_1` cache:** Test re-quantizing Unsloth `dflash-Q4_K_M`'s 5 FFN layers to `IQ4_NL` / `Q4_0` (keep attention/selector `Q4_K_M`/`Q8_0`) and caching `quantize_mmq_few_q8_1` (`1.43 ms` / `765` calls). Keep only ABBA-verified wins.

### Track 2D — Strict `< 200 ms` ITL, Swap Hygiene & `IQ3_S` Quality A/B
1. **Decode-priority prefill interleaving (`qwen4-opt19a 0035`) + draft-time-aware ITL budget:** Subtract measured `DFlash-2` draft+verify time from `prefill_itl_target_ms`, cap `n_draft` to `3–5` on steps that co-batch a prompt chunk, and interleave `K` pure decode steps between prefill chunks. Target: strict **`itl_max <= 180 ms`** (from `304.4 ms`) with larger/faster concurrent chunks.
2. **Host swap hygiene (`--mlock` vs `vm.swappiness=10`):** Test `--mlock` on the `2.69 GB` CPU `token_embd` (without touching system-wide settings unless approved) to achieve **`0.0 MiB` swap delta across a full 60-min soak**.
3. **Backbone Quality A/B (`IQ3_S` vs `IQ3_XXS`):** Download `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` `IQ3_S` (`10.01 GiB` GPU, `~1.7–1.8 GiB` free at `2×64K q8_0/q8_0`) and run an expanded quality gate (e.g. 30–50 Coding/Math/BFCL items + `quality_screen.py`) vs `IQ3_XXS` and `inkling-2-mini V21` to check if `IQ3_S` closes `16/18 → 18/18` cleanly within VRAM margins.

### Track 2E — 5-Gate Certification, Patch Export & Promotion Prep
1. **Gate 1 (ELF):** `0` real spills / `0 B` private across every new/modified `gfx1201` kernel.
2. **Gate 2 (Correctness):** `test-chat` + `test-backend-ops -b ROCm0` (`MUL_MAT`, `MUL_MAT_ID`, `TOP_K`, `SET_ROWS`, `RMS_NORM`, `GLU`) 100% PASS.
3. **Gate 3 (ABBA & Parity):** Counterbalanced ABBA vs immutable `releases/phase1_opt1_rc1/` AND stock `build-hip/` (`llama-bench`, `DFlash-2` 5-workload sweep, `16K/48K/56K 3/3`, `dual_16k` strict `<= 200 ms` ITL, expanded quality gate), VRAM headroom verified, `0.0 MiB` swap delta.
4. **Gate 4 (Soak):** 60-minute guarded mixed-concurrency soak (`0` errors, `0` thermal aborts, flat drift, zero VRAM leak, `0.0 MiB` swap delta, clean idle return `~57 MiB / suspended`).
5. **Gate 5 (Export & Promotion Diff):** Export `patches/0001..*.patch` (`git am`-verified byte-identical on `471dec17aa`), write `runs/phase2/MANIFEST.json` + `handoff/PHASE2_REPORT.md`, update `README.md` & `CAMPAIGN_PLAN.md`, commit/push/tag `glimmer15-opt2-rc1`, and present an **unapplied** promotion diff (`releases/phase1_opt1_rc1` → `releases/phase2_opt2_rc1`) for operator approval.

---

## 5. Explicit Skip / Low-ROI List (Already Optimized in Phase 1)
- `build_dflash2_conv` fusion (`1.83 ms` / `0.16%`)
- Further `top_k` micro-tuning (`1.75 ms` / `0.17%`)
- Further `rms_norm` micro-tuning (`14.01 ms` / `1.33%`)
- Contiguous prefix vocab-slicing of `output.weight` (`0006`, already disproven — use frequency-indexed table in Track 2C instead)
