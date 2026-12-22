# Phase 1 Handoff — `glimmer15-opt1` (`Muse-Glimmer-1.5-30B-GSQ-RCO` + `DFlash-2` on BAKI RX 9070 HIP)

**Created:** 2026-12-22  
**Campaign Repo:** `https://github.com/anpao47/glimmer15-baki-opt` (`main`, local `/home/<user>/Projects/glimmer15-baki-opt`)  
**Previous Phase:** [`handoff/PHASE0_REPORT.md`](../PHASE0_REPORT.md) (baseline committed at `e5d0bd5`)  
**Machine-Readable State:** [`state_phase1.json`](state_phase1.json)  
**Starting Prompt:** [`GOAL_PHASE1_PROMPT.md`](GOAL_PHASE1_PROMPT.md)

---

## 1. Provenance & Environment

| Item | Value |
|---|---|
| **Local Workspace (`GYLF`)** | `/home/<user>/Projects/glimmer15-baki-opt` (`origin`: `https://github.com/anpao47/glimmer15-baki-opt.git`, branch `main`) |
| **Target Host (`BAKI`)** | `ssh baki` (`<BAKI_HOST>`) — Ryzen 7 7800X3D (8c/16t Zen 4, AVX-512), `30 GiB` usable DDR5, `WD_BLACK SN850X 2 TB` (`1.5 TiB` free), **RX 9070 (`gfx1201`, `16,304 MiB`, PCIe 5.0 ×16)**, kernel `7.0.0-48-generic`, Mesa `26.2.4` RADV |
| **BAKI Isolated Scratch** | `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt` |
| **Upstream `llama.cpp` Checkout** | `/home/<user>/.gemini/antigravity/scratch/glimmer15-baki-opt/llama.cpp` pinned at **`471dec17aa82b05bf1e5d553cf85e8d2ff6bcab5`** (create branch `glimmer15-opt1` off `471dec17aa`; keep stock `build-hip/` & `build-vk/` untouched as immutable ABBA references!) |
| **Read-Only Reused Toolchains** | `cmake 4.5.1`: `/home/<user>/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/cmake/bin/cmake`<br>`ROCm 10.3.0a20261126`: `/home/<user>/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126` (Clang 24.0.0 direct, `-DAMDGPU_TARGETS=gfx1201 -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_NATIVE=ON`)<br>`Vulkan SDK 1.4.370.0`: `.../glimmer15-baki-opt/toolchain/vulkan/extracted/x86_64` |
| **Primary Model (`IQ3_XXS`)** | `.../models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`11.75 GiB`, SHA-256 `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762`, exact HF LFS OID match) |
| **Draft Model (`DFlash-2 Q4_K`)** | `.../models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`1.53 GiB`, SHA-256 `c3e5501f312c505bd77debe4094e45a192aa7b06ec0d7e3a7a3ce0492b15d076`, exact HF LFS OID match) |
| **Device Selection** | HIP: `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 --device ROCm0` (`gfx1201`). Vulkan fallback: `--device Vulkan1` (`Vulkan0` is the Ryzen iGPU!). |
| **Guard & Harness** | `harness/baki_guard.py`, `harness/phase0_bench.py`, `scripts/run_phase0_ab.sh`, `scripts/run_phase0_cd.sh` (synced to BAKI `.../scripts/`). |

### Read-Only Reference Campaigns
- **`anpao47/BAKI-inkling2-mini`** — RX 9070 `gfx1201` ROCm HIP Graphs, `0 B`-spill Wave32 kernels, 2-stage block-radix `top_k` (`V15`), `fwht_set_rows_f32` (`V20`), `rms_norm -> q8_1` (`V11`), `baki-inkling-budget` middleware.
- **`anpao47/qwen3.8-flash-next-r9700-opt`** (`STRATA-DISIRI`) — `ggml_hip_neg4_pos` (`7a675d9` / `3552eae`), `src1_q8_1` 4-slot HIP-Graph-safe cache (`f5307e6`), sibling dense `MMVQ` (`0059`), `dflash-U2.1` vocab-shortlist `lm_head` (`0062`).
- **`anpao47/qwen4-35b-a3b-r9700-opt`** — busy-aware dynamic prefill ITL chunk cap (`0064`), batch-aware draft backoff (`0065`), prompt-lookup fast path (`0051`/`0054`/`0068`), `DVM3` draft vocab shortlist (`0012`), GPU lossless grammar & fused probabilistic sampler.
- **`anpao47/URI-bonsai-2.5`** — `bonsai_tiers` effort/budget clamping, Vulkan 16:1 `gqa_q_batch` reference (fallback track only).

---

## 2. Hard Safety & Engineering Invariants

1. **Zero changes to live `inkling-2-mini`:** NEVER modify `/home/<user>/.config/llama-swap/config.yaml`, `/home/<user>/.local/bin/run-fleet-inkling`, `/home/<user>/.gemini/antigravity/scratch/inkling2-baki-starter-kit/`, or `/home/<user>/.local/share/baki-inkling2/`. Only read-only reuse `toolchain/cmake` and `toolchain/rocm-10.3.0a20261126`.
2. **Test isolation & GPU guards:** Bind test servers strictly to `127.0.0.1:8092` (never `:8000` or `:9119`). Run `baki_guard.py preflight` before every GPU run (`pgrep -x llama-server` empty, `card1` VRAM `< 200 MiB`). Abort at junction `>= 98°C` (hard kill `>= 101°C`) or free VRAM `< 512 MiB`. Verify idle recovery (`~57 MiB` VRAM, `0.0 MiB` swap delta) after every run.
3. **Immutable stock ABBA reference:** Keep Phase 0 `build-hip/` (`471dec17aa`) intact (or copy its binaries to `releases/phase0_stock_hip/`) and build Phase 1 in a separate `build-hip-opt1/` directory so every kept change is ABBA-benchmarked against the untouched baseline.
4. **Compiler & parity discipline:**
   - Every new or modified `gfx1201` HIP kernel MUST pass an ELF register/spill audit (**`0 B` private/VGPR/SGPR spill**).
   - Enable tests in `build-hip-opt1/` (or build `test-backend-ops` & `test-chat`) and require **100% pass** on all modified ops.
   - Maintain `0` NaNs / `0` garbled outputs and verify greedy output parity (or `0.00000000` KLD for lossless fusions).
5. **Git discipline:** Never push to external upstream `llama.cpp` remotes. Export clean `git format-patch` series into `patches/0001..*.patch`, commit/push campaign results to `origin/main` (`anpao47/glimmer15-baki-opt`), and keep large binaries/CSVs/logs out of git (`.gitignore`).

---

## 3. Verified Phase 0 Baselines to Beat (`471dec17aa`, `IQ3_XXS + DFlash-2 Q4_K`, `2×64K`)

- **Primary backend:** **ROCm HIP (`ROCm0`, `gfx1201`, `GGML_HIP_GRAPHS=ON`)**
  - **Raw `llama-bench` (`q8_0/q8_0`, no spec):** `pp512 = 1,198.2`, `pp2048 = 1,201.9`, `tg128 d=0 = 35.85 tok/s` (`~356 GB/s`, 62% of `576 GB/s`!), `d=8K = 1,119.7 / 35.04`, `d=32K = 984.7 / 34.00`, `d=49K = 909.3 / 33.30` (`92.9%` retention). *(Stock VK1 reference: `pp512 = 1,056.1`, `pp2048 = 1,031.6`, `tg128 d=0 = 41.17`, `d=49K = 39.88`.)*
  - **`#35129` check:** Clean — zero corruption across `ub ∈ {64, 512, 1024}`, `fa ∈ {0, 1}`. `fa=1` wins clearly.
  - **`2×64K` Footprint & Load (`q8_0/q8_0` + `DFlash-2 n_max=15`):** `load = 2.844 s`, peak `13,762.8 MiB` (**`2,541.2 MiB` free**), GTT `37.1 MiB`, RSS `3,477.4 MiB`, `ram_avail_min 26.5 GiB`, `wake_ttft 163.3 ms`. *(`f16/f16` KV also fits: `14,625.8 MiB` used / `1,678.2 MiB` free.)*
  - **Server `DFlash-2` (`n_max=15` vs `n_max=0` raw `35.1 tok/s`):**
    - `code_gen`: `48.2 tok/s` (`13.6%` acc; `n_max=11`: `48.4`)
    - `code_edit`: **`98.5 tok/s`** (`35.2%` acc; vs VK1 `49.4`)
    - `reason_low`: **`73.6 tok/s`** (`24.2%` acc; `n_max=11`: `75.0`)
    - `reason_med`: **`70.0 tok/s`** (`22.9%` acc)
    - `json_structured`: **`173.8 tok/s`** (`67.7%` acc; vs VK1 `155.8`)
  - **Long-context (`n_max=15`, `min_free 2,519.8 MiB`, `0.0 MiB` swap):** `16K` `1,057.5 pp / 75.2 tg` (`hit=True`), `48K` `1,015.1 pp / 61.5 tg` (`hit=True`), **`50.1K` 3-depth needle: `3/3` PASS (`1,000.1 pp / 103.95 tg`)**.
  - **Dual-slot `dual_16k` & ITL freeze (`n_max=15`):** `sum_tg = 61.48 tok/s` (`A=43.27, B=18.21`, `wall 38.03 s`), `itl_p95 63.3 ms`, **`itl_max = 1,970.9 ms`**, `37.1 MiB` GTT, `0.0 MiB` swap. *(All 4 concurrent slots hit `finish=length` at `max_tokens=384` inside `reasoning_content` — explicit `reasoning_budget` required!)*
  - **Live `DFlash-2` `rocprofv3` hotspots (`1,464.1 ms` GPU, `50,547` calls for `n=96` tok):**
    - `73.76%` `mul_mat_q` (`MMQ`, mostly tile `16`): `IQ3_S 10.55%` (+`2.01%` t80), `IQ3_XXS 10.42%` (+`1.89%` t80), `IQ2_S 8.73%` (+`1.78%` t80), `Q2_K 5.36%`, `Q3_K 4.79%` (+`0.98%` t80), `Q4_K` `mul_mat_q_few_wmma` (`DFlash-2`!) `4.67%`, `Q8_0 3.59%`, `IQ4_XS` (`output.weight` `202K×6656`!) `3.40%` (`1.31 ms/call`), `IQ2_XS 2.75%`, `IQ2_XXS 1.94%`, `IQ1_S 1.37%`, `Q2_0 1.10%`.
    - `12.87%` `mul_mat_vec_q` (`MMVQ`), `2.73%` hipBLAS `Cijk`, `2.52%` `dequantize` (`IQ1_M` FP16 fallback **`2.30%`**!), `2.09%` `flash_attn`, `1.68%` `rms_norm` (`8,421` calls), `1.15%` `quantize_*_q8_1` (`8,595` calls), `0.76%` `unary_gated_op`, `0.45%` `fwht_cuda` (`5,200` calls), `0.32%` `k_set_rows_quant` (`2,600` calls), `0.26%` `top_k/argsort`.
- **Optional Vulkan1 fallback:** PR `#34121` (`IQ2/IQ3 MMVQ`) confirmed `PR34121_CLEAN_APPLY` on `471dec17aa`.

---

## 4. Phase 1 Execution Order (Tracks 1A → 1B → 1C → 1D → 1E)

### Track 1A — Dense IQ `MMQ`/`MMVQ` & `IQ1_M` Direct Path (`~45%` live `DFlash-2`, `~56–60%` raw)
1. **Branch & build setup:** On BAKI, create branch `glimmer15-opt1` off `471dec17aa`, configure `build-hip-opt1/` with `-DLLAMA_BUILD_TESTS=ON` (keep `build-hip/` immutable!).
2. **Port `STRATA` `ggml_hip_neg4_pos` (`7a675d9` / `3552eae`):** Replace emulated 16-op `__vcmpne4`/`__vsub4` sign negation with 5-op two's-complement `ggml_hip_neg4_pos` for strictly-positive `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, and `IQ2_XXS` grids across BOTH `MMQ` (tiles `16`, `80`, `128`) and `MMVQ`.
3. **Eliminate `IQ1_M` FP16 dequant fallback (`2.30%` live):** Audit why `dequantize_block_iq1_m<__half>` runs for `IQ1_M` in `MMQ` (and verify `IQ1_S`/`IQ1_M` fast paths). Implement or enable direct `MMQ`/`MMVQ` if `0 B`-spill and profitable.
4. **RDNA 4 `n=16` `MMQ` tile tuning:** Profile `IQ3_S`/`IQ3_XXS`/`IQ2_S`/`Q2_K`/`Q3_K` at `n=16` (the dominant `DFlash-2` verify batch size!). Test `0 B`-spill `nwarps` / `rows_per_block` / tile adjustments and keep ONLY ABBA-verified wins.
5. **Gate check:** ELF `0 B` spill audit on all modified kernels, `test-backend-ops -b ROCm0` 100% pass for `MUL_MAT` / `MUL_MAT_ID`, and counterbalanced ABBA (`llama-bench` `pp512/pp2048/tg128` + `DFlash-2` sweep) vs immutable `build-hip/`.

### Track 1B — `DFlash-2` & `lm_head` Acceleration (`~11%+` live + `code_edit` lookup leap)
0. **Unsloth INT4-QAT `DFlash-2` Drafter A/B (Run First — 5-minute check!):** Download `unsloth/Muse-Glimmer-1.5-30B-GGUF` → `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.75 GiB`, `+227 MiB` vs ISTA's `1.53 GiB` `Q4_K`; converted directly from Meta's INT4 QAT assistant at **`99.92%`** vs **`77.57%`** weight match). Record SHA-256 and A/B benchmark acceptance rate + `tok/s` + VRAM (`~2.3 GiB` free at `2×64K`) paired with ISTA `GSQ-RCO-IQ3_XXS` against ISTA's `dflash-Q4_K.gguf` across the 5-workload sweep. Promote whichever drafter wins net `tok/s` before further `DFlash-2` tuning.
   - *Backbone quant note (Unsloth audit):* Keep **ISTA `GSQ-RCO-IQ3_XXS`** (`9.26 GiB` GPU, `2.54 GiB` free, `99.7%` BF16 recovery) as primary and **ISTA `GSQ-RCO-IQ3_S`** (`10.01 GiB` GPU, `~1.8 GiB` free) as higher-bit fallback. Unsloth's main builds quantize `token_embd` (shifting ~1.5–2.0 GiB from CPU RAM into VRAM at equal file size), so `UD-Q4_K_XL` (`~13.5–13.9 GiB` GPU) and `UD-Q3_K_XL` (`~11.8–12.1 GiB` GPU) do NOT fit `2×64K q8_0 + DFlash-2` on 16 GiB; `UD-IQ3_M`/`UD-IQ3_XXS` (`~11.0–11.4 GiB` GPU) drop below the 1 GiB guardrail; `UD-Q2_K_XL` (`11.59 GiB` file, `KLD 0.0711`) fits only as an optional pure-K speed reference.
1. **Vocab-shortlist draft `lm_head` (`STRATA 0062` `dflash-U2.1` / `qwen4 DVM3`):** Build a Glimmer `202,048`-vocab frequency shortlist (`32K` / `64K` / `98K` + special tokens) and slice `output.weight` via zero-VRAM `ggml_view_2d` (or shortlist buffer) for `DFlash-2` drafting AND `build_dflash2_selector` (`ggml_top_k(..., 16)` in `src/models/dflash2.cpp`). Verify zero target-model quality loss and quantify speedup on `output.weight` (`1.31 ms/call`) + `top_k`.
2. **2-stage block-radix `top_k` (`BAKI V15` `15b`):** Port `0 B`-spill block-radix `top_k` for `DFlash-2`'s selector (`top_k=16` over `n_tokens=16`).
3. **Fuse `build_dflash2_conv` (`src/models/dflash2.cpp`):** Collapse the ~10 elementwise/pad/repeat/add/mul ops per layer × 5 layers × 2 sides into one fused Wave32 HIP kernel (`0 B` spill).
4. **Prompt-lookup fast path ahead of `DFlash-2` (`qwen4-opt14d`/`19b` Patches `0051`/`0054`/`0068`):** Trigger strict `>= 12`-token exact prompt-span lookup before invoking the 5-layer `DFlash-2` draft (target: `code_edit` `98.5 -> 300–500+ tok/s`, `0%` non-edit regression, bit-exact greedy SHAs).
5. **`DFlash-2` FFN quant & batch backoff ablations:**
   - Test re-quantizing `DFlash-2`'s 5 FFN layers (`Q4_K` `4.67%` -> `IQ4_NL` / `Q3_K`) for speed vs acceptance trade-off.
   - Port batch-aware `n_max` backoff (`qwen4-opt19a 0065`: `n_max=15` at `B=1` -> `7` or `11` at `B=2`).
   - Diagnose `dual_16k` slot asymmetry (`A=43.27 vs B=18.21` at `n_max=15`, flipped `A=18.37 vs B=34.12` at `n_max=7`).

### Track 1C — Dense Activation Reuse & Dispatch Compression (`50,547` calls / 96 tok)
1. **4-slot HIP-Graph-safe `src1_q8_1` activation cache (`STRATA f5307e6`):** Reuse quantized `Q8_1` activations across sibling `Q/K/V/wqkv_gate` (4×) and `ffn_gate/ffn_up` (2×) projections inside each of Glimmer's 52 dense layers — cutting `quantize_mmq_q8_1` (`7,794` calls) by `~60–70%` with zero extra VRAM bloat.
2. **Fused `fwht_set_rows_f32` (`BAKI V20` `20c-4`):** Collapse `fwht_cuda` (`5,200` calls) + `k_set_rows_quant` (`2,600` calls) across KV writes (`0 B` spill).
3. **Fused Glimmer `post_norm` (`muse-glimmer.cpp`):** Fuse `attn_post_norm` / `ffn_post_norm` (`ggml_rms_norm(eps=1e-8) + ggml_mul + ggml_add` residual) into one kernel (`-104` to `-208` dispatches/pass).
4. **Optional ablations (keep only if ABBA `>= +1%`):** Fused `rms_norm -> q8_1` (`BAKI V11` `11a2`), `attn_gate` `sigmoid+mul`, and `STRATA 0059` sibling dense `MMVQ` pair/triple (raw `n=1` decode headroom).

### Track 1D — Concurrency ITL Cap, Budget Middleware & Quality Gate
1. **Busy-aware dynamic prefill ITL chunk cap (`qwen4-opt19a 0064`):** Cap prompt-admission chunks (`--prefill-itl-target-ms 120-150 --prefill-itl-min-chunk 128`) ONLY while another slot is actively decoding. Target: **`1,970.9 ms -> <= 200 ms` Slot-1 ITL freeze** with `<= ±1%` idle `16K/48K` prefill regression.
2. **Fix `dual_16k` harness check:** Pass explicit `--reasoning-budget` / `max_tokens` (e.g., `budget=512, max_tokens=1024`) so both concurrent slots verify exact passkeys (`LUMEN-1102`, `PRISM-2204`) alongside throughput & ITL telemetry.
3. **Effort & reasoning-budget middleware:** Adapt `baki-inkling-budget` / `bonsai_tiers` into `plugins/baki-glimmer-budget/` supporting Glimmer's `low` / `medium` / `high` / `xhigh` tiers with prefix-cache-safe caps and `temp=0 -> 0.6/0.95` loop guard.
4. **Quality gate vs live `inkling-2-mini V21`:** Run a paired coding + math/reasoning + BFCL tool-call screen comparing promoted `glimmer15-opt1` (`IQ3_XXS`) against `inkling-2-mini V21` (and optionally spot-check `IQ3_S` `10.01 GiB` if `IQ3_XXS` lags on coding/reasoning — remember `IQ3_S` still leaves `~1.8 GiB` free VRAM at `2×64K` `q8_0/q8_0`!).

### Track 1E — 5-Gate Certification, Patch Export & Promotion Prep
1. **Gate 1 (ELF Spill):** `0 B` private/VGPR/SGPR spill across every new/modified `gfx1201` kernel.
2. **Gate 2 (Op & Chat Tests):** `test-chat` 100% PASS + `test-backend-ops -b ROCm0` 100% PASS on all modified ops.
3. **Gate 3 (ABBA & Parity):** Counterbalanced ABBA vs immutable Phase 0 `build-hip/` (`llama-bench` `pp512/pp2048/tg128`, `DFlash-2` 5-workload sweep, `dual_16k` + ITL freeze, `50.1K` `3/3` needles), greedy parity / `0.00000000` KLD on lossless fusions, `min_free >= 2,000 MiB` at `2×64K`, `0.0 MiB` swap delta.
4. **Gate 4 (Soak):** 30–60 minute guarded mixed-concurrency soak (`0` errors, `0` thermal trips, flat throughput drift, zero VRAM leak, clean return to `~57 MiB` `suspended` after exit).
5. **Gate 5 (Export & Handoff):**
   - Export clean patch series to `patches/0001..*.patch`.
   - Record `runs/phase1/MANIFEST.json` + SHA-256s and write `handoff/PHASE1_REPORT.md` (+ update `README.md` & `CAMPAIGN_PLAN.md`).
   - Commit & push to `origin/main`, tag `glimmer15-opt1-rc1`.
   - Present a **proposed (unapplied)** `llama-swap` / `run-fleet-glimmer` cutover diff for operator approval — DO NOT modify live `:8000` without explicit approval.
