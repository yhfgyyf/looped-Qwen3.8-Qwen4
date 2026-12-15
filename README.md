# looped-Qwen3.8-Qwen4

**Recurrent-Depth Latent Reasoning (LoopUS) Post-Training & Native SGLang Serving for `Qwen3.8-27B-FP8` (64L Dense Hybrid) and `Qwen4-35B-A3B-FP8` (40L MoE + 4-Stream mHC + CPU N-gram)**

[English](README.md) | [中文说明](README_zh.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF Qwen3.8](https://img.shields.io/badge/HuggingFace-loop--Qwen3.8--27B--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/loop-Qwen3.8-27B-FP8)
[![HF Qwen4](https://img.shields.io/badge/HuggingFace-loop--Qwen4--35B--A3B--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8)
[![MS Qwen3.8](https://img.shields.io/badge/ModelScope-loop--Qwen3.8--27B--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/loop-Qwen3.8-27B-FP8)
[![MS Qwen4](https://img.shields.io/badge/ModelScope-loop--Qwen4--35B--A3B--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/loop-Qwen4-35B-A3B-FP8)
[![HF Dataset v3](https://img.shields.io/badge/HF_Dataset-LatentCoT--v3-blue.svg)](https://huggingface.co/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3)
[![MS Dataset v3](https://img.shields.io/badge/ModelScope_Dataset-LatentCoT--v3-purple.svg)](https://modelscope.cn/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3)
[![SGLang](https://img.shields.io/badge/SGLang-Native_FP8_LoopUS-orange.svg)](sglang_loopus/)

`looped-Qwen3.8-Qwen4` converts frozen pretrained FP8 Qwen models into **Recurrent-Depth Latent Reasoning Models (LoopUS)** on a **single 96 GB GPU**, and serves them natively in **SGLang** with FP8 kernels, per-pass KV/GatedDeltaNet state slots, Radix Prefix Caching, and CUDA Graphs:

- **`Qwen3.8-27B-FP8`** (64-layer dense hybrid: 3× GatedDeltaNet + 1× Full Attention per group): recurrent core `L24..39` (`42.98M` trainable params, ~164 MB adapter), SGLang `K=3` **~390 tok/s**.
- **`Qwen4-35B-A3B-FP8`** (40-layer MoE 256-choose-8 + 4-stream mHC + Qwen Sparse Attention / GatedDeltaNet + Layer-1 PLE N-gram): keeps the **20.48 GB PLE N-gram table 100% in host CPU RAM (0 MB GPU VRAM)** during both training (`64–67 GB` peak VRAM with fused lossless Triton W8A16 Grouped MoE + Tiered Flash/Flex QSA + 1-pass LMHead) and SGLang serving (`36.80 GB` GPU weights, decoupled virtual loop `+1.14 GB`, zero-quant `K=3` + native lossless MTP `NEXTN(3/4)` up to **`1,668 tok/s`** at `G=8×8` / peak **`2,198 tok/s`** / **`200 tok/s`** `bs=1`).

### Pretrained LoopUS Adapter Weights & Training Dataset

| Artifact | Details | Size | HuggingFace | ModelScope |
|---|---|---:|---|---|
| `loop-Qwen3.8-27B-FP8` | 64L Dense Hybrid Adapter (Core `L24..39`) | 164 MB | [yhfgyyf/loop-Qwen3.8-27B-FP8](https://huggingface.co/yhfgyyf/loop-Qwen3.8-27B-FP8) | [yhfgyyf/loop-Qwen3.8-27B-FP8](https://modelscope.cn/models/yhfgyyf/loop-Qwen3.8-27B-FP8) |
| `loop-Qwen4-35B-A3B-FP8` | 40L MoE + mHC + CPU N-gram Adapter (Core `L12..27`) | 126 MB | [yhfgyyf/loop-Qwen4-35B-A3B-FP8](https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8) | [yhfgyyf/loop-Qwen4-35B-A3B-FP8](https://modelscope.cn/models/yhfgyyf/loop-Qwen4-35B-A3B-FP8) |
| **`loop-Qwen4-35B-A3B-LatentCoT-v3`** | **1,608 execution-verified Compact-CoT samples + 1,005 Cross-Length Distill pairs** | 13.1 MB | [yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3](https://huggingface.co/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3) | [yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3](https://modelscope.cn/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3) |

---

## LoopUS-v3 Update: Zero-Forgetting Decoupled Architecture & Latent-CoT Dataset

To eliminate the off-policy SFT tax observed in v1/v2 and explicitly fold verbose reasoning steps into recurrent depth (**fewer thinking tokens + higher accuracy**), LoopUS-v3 introduces three coupled upgrades for `Qwen4-35B-A3B-FP8`:

1. **Decoupled Zero-Forgetting Architecture (`share_lora_k1=False`)**:
   - Pass `K=1` executes on **100% untouched frozen Base weights** (`max|K1 - Base| = 0.000000`, zero catastrophic forgetting, ~10 GB lower training peak VRAM).
   - Loop-Only BF16 Core LoRA (`r=32, alpha=64`, `15.34M`) + MoE Router LoRA (`r=16, alpha=16`, `0.59M`) + awakened Selective Gates (`in_gate=-0.5`, `out_gate=-1.0`) activate **exclusively for `k >= 2`**.
   - Native SGLang runtime (`sglang_loopus/qwen4_exp_loopus.py`) clones only the 16 core layers' BF16 weights once for virtual loop layers (**`+1.144 GB` VRAM**), sharing 32 GB FP8 routed experts by pointer with 100% Top-1 parity and full CUDA Graph capture.
2. **100% Execution-Verified High-Density Dataset (`loop-Qwen4-35B-A3B-LatentCoT-v3`)**:
   - Built via **Adaptive Best-of-N (`N=4..8`) shortest verified CoT** (`1,564` rows, mean `0.762x` compression) + **Density-Aware Projection MCMC (`arXiv:2610.02140`)** on hard tasks (`44` zero-echo rows, cutting Base NLL `1.0924 → 0.2645`).
   - **100.0% real execution verified** (`0` `ast_ok`, `0` held-out leakage across all 6 benchmarks, `0` loops, `0` meta-echoes, mean Base NLL **`0.1859`**), containing **`1,005` Cross-Length Latent-CoT Self-Distillation pairs** (`compact_think` avg `868` tok vs `long_think` avg `2,607` tok, median `0.339x`).
   - Hosted publicly on [HuggingFace (English Card)](https://huggingface.co/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3) and [ModelScope (Chinese Card)](https://modelscope.cn/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3).
3. **Stage 2A Stratified Latent SFT + Stage 2B Length-Aware RLTT-GRPO v2 Results**:
   - **Stage 2A** (`loopus_qwen4/train_v3_latent.py`, `step140`): Trained purely on the `1,608`-sample v3 dataset with decoupled `share_lora_k1=False` + Cross-Length Self-Distillation.
   - **Stage 2B RLTT-GRPO v2 (100-Prompt Online Pilot)** (`loopus_qwen4/rltt_rollout.py` + `loopus_qwen4/train_v3_rltt_grpo.py`): 2 online iterations × 50 unseen verifiable prompts (`G=8`) using **Balanced Dr.GRPO** (exact `1.000x` Pos/Neg gradient mass balance), **Stage 2A trust-region KL + easy-only Base KL**, hard-token depth-increment guidance, and lightweight Cross-Length Self-Distillation replay.
   - Evaluated in SGLang on the exact same 60-item stratified hard probe (`20` BigCodeBench-Hard + `20` LiveCodeBench v6 Med/Hard + `20` BeyondAIME) + 160-item Zero-Think MC Probe C (`Base 33 → Stage 2A K3 33 → RL100 v2 K3 35/160 [21.88%]`):

| Thinking Budget | `Base_K1` (`avg_think`) | `Stage 2A K=2 / K=3` (`avg_think`) | **`Stage 2B RL100 v2 K=2 / K=3`** (`avg_think`, shared tok) | `Stage 2B RL500 ep=1 K=2 / K=3` (`avg_think`, shared tok) |
|---|---|---|---|---|
| `2,048` | `17/60 (28.3%)` (`1,632`) | `14` / **`21/60 (35.0%)`** (`1,542` / `1,631`) | `20/60 (33.3%)` / `17/60` (**`1,496`** / `1,501`, `K3 0.863x`, 0 loops) | **`21/60 (35.0%)`** / `18/60` (`1,574` / `1,533`, `K2 0.929x`, 0 loops) |
| **`8,192`** | `22/60 (36.7%)` (`5,106`) | `26` / `29/60 (48.3%)` (`4,823` / `4,497`) | **`30/60 (50.0%, +13.3%!)`** / `26/60` (**`4,493`**, `K2 0.765x`, `LCB 13/20`) | `27` / **`28/60 (46.7%)`** (`4,623` / `4,608`, **`K3 0.553x [-44.7% tok]`**, `LCB 11/20`) |
| **`32,768` (Natural)** | `30/60 (50.0%)` (`11,712`) | `31` / `29/60 (48.3%)` (`10,970` / `11,311`) | `27` / **`31/60 (51.7%!)`** (**`11,059`**, **`K3 0.838x`**, **`BCB 10/20`**) | `26` / `30/60 (50.0%)` (`12,895` / `11,941`, **`LCB 12/20`**, `BA 10/20`*) |

   *\*Scaling diagnostic: in the 500-prompt run (162 steps), `RL500` further boosted competitive coding (`LCB 12/20` at 32k, `11/20` at 8k) and 8k compression (`shared 0.553x`), while Iter 3–5 drifted past the `kl_s2a=0.03` sweet spot (`kl_s2a 0.0008 → 0.0110`, `BeyondAIME 12 → 10/20`, Probe C K3 `35 → 32/160`). For long-horizon RL (`>200` prompts), tighten `kl_s2a_coef`, lower LR, and gate length compression on high-pass groups.*

4. **Lossless P0–P6 Training & SGLang MTP Inference Acceleration (`3.1×–3.7×` End-to-End Speedup)**:
   - **`loopus_qwen4/fast_kernels.py` (auto-enabled unless `QWEN4_FAST_KERNELS=0`)**:
     - **P0**: Zero-sync fused Triton W8A16 Block128 Grouped MoE (`21.9×` faster `FP8MoE`, 0 host-device syncs, 0 BF16 expert DRAM materialization, 0-atomic bit-exact determinism).
     - **P2–P4**: Tiered lossless QSA (`T<=2048` Flash/CuDNN causal SDPA `7.54×` + `T>2048` GPU `BlockMask` SM120-safe `FlexAttention`), `fla` Triton `causal_conv1d` + exact-sigmoid Triton `RMSNormGated` + 1-pass Triton `RMSNorm`, and 1-pass fused chunked `lm_head` RLTT-PG loss (`3.94×`, zero FP32 `[C, 248320]` DRAM alloc).
     - **P1 & P5**: Merged `RefLogP-cur/S2A` (`<0.5 ms` GPU adapter swap) + pinned CPU RAM `(h0, h1)` cache with async CUDA copy-stream H2D prefetch (skips 28 frozen layers/traj) + QSA-first VRAM-bounded selective checkpointing (`~64–67 GB` peak on 96 GB GPU).
   - **P6 Zero-Quant Lossless SGLang `K=3` + Native MTP `NEXTN(3/4)`**: Updated `sglang_loopus/qwen4_exp_loopus.patch` for official upstream SGLang (`4852556f65`) including MTP draft `loop_config=None` compatibility (`1,668 tok/s` `G=8×8`, peak `2,198 tok/s`, `200 tok/s` `bs=1`) + LPT longest-first scheduling & decoupled async CPU verification.
   - **Verified `nsys` & Lossless Parity (1× RTX PRO 6000 Blackwell 96 GB)**:

| Workload | Before | After (P0–P6) | Speedup | GPU Busy (Before → After) | Numerical Parity |
|---|---:|---:|---:|---|---|
| RLTT Train Microbatch (`T=1,845`, p50) | `4,409.9 ms` | **`369.5 ms`** | **`11.94×`** | `45.1% → 76.0%` (`90.2%` peak) | `VAL4 K3 NLL`: `0.20415` vs `0.20415` |
| RLTT Train Microbatch (`T=3,413`, mean) | `5,158.4 ms` | **`841.7 ms`** | **`6.13×`** | `58.2% → 95.2%` (`97.9%` peak) | `max\|ΔNLL\| = 0.00018` (`0.00e+00` det.) |
| RLTT Train Microbatch (`T=8,077`, long) | `8,609.1 ms` | **`2,687.9 ms`** | **`3.20×`** | `70.2% → 98.1%` (`99.1%` peak) | `VAL16 max\|ΔNLL\| = 0.00069` |
| SGLang `K=3` Sampling (Zero-Quant) | `~625 tok/s` | **`1,668 tok/s`** | **`2.67×`** | Native BF16 KV + FP32 SSM + MTP `NEXTN(3/4)` | 100% lossless speculative verification |
| 100-Prompt RLTT Iter (`G=8, ep=1`) | `~150–175 min` | **`~46.8 min`** (`13–22m` upd) | **`3.1×–3.7×`** | `cudaStreamSynchronize` `5,181 → 181 ms` | Merged `RefLogP` bit-exact (`0.00e+00`) |

---

## Core Architecture & Training Recipe

```text
Input Tokens
     │
     ▼
┌───────────────────────────────────────────────────────────┐
│  Frozen Encoder                                           │
│  • Qwen3.8-27B : Layers 0..23  (FP8)                      │
│  • Qwen4-35B   : Layers 0..11  (FP8 MoE + L1 CPU N-gram)  │
└────────────┬──────────────────────────────────────────────┘
             │ anchor h0
             ▼
┌───────────────────────────────────────────────────────────┐
│  Recurrent Core (16 Layers, Shared LoRA r=16, alpha=32)   │
│  • Qwen3.8-27B : Layers 24..39  (hidden = 5120)           │
│  • Qwen4-35B   : Layers 12..27  (4-stream mHC = 8192)     │
│                                                           │
│  k = 1 :  h1 = Core(h0 + step_embed[0])                   │
│  k >= 2:  g_in  = in_gate(h0, h_{k-1})                    │
│           h_in  = h0 + g_in * (h_{k-1} - h0) + step[k-1]  │
│           u_k   = Core(h_in)                              │
│           g_out = out_gate(h_{k-1}, u_k)                  │
│           h_k   = h_{k-1} + g_out * (u_k - h_{k-1})       │
└────────────┬──────────────────────────────────────────────┘
             │ h_K  (dynamic inference depth K = 1, 2, 3, 4)
             ▼
┌───────────────────────────────────────────────────────────┐
│  Frozen Decoder -> LM Head                                │
│  • Qwen3.8-27B : Layers 40..63                            │
│  • Qwen4-35B   : Layers 28..39 -> hyper_connection_mixer  │
└───────────────────────────────────────────────────────────┘
```

- **Shared Core LoRA (`share_lora_k1=True`)**: Identical LoRA weights are active across all passes `K=1..4`, cleanly isolating pure recurrent-depth gains (`K=3` vs `K=1`) from SFT/LoRA adaptation (`K=1` vs `Base`).
- **Hard-Token Focusing + Progressive Depth Margin**: Applies `4×` weight to the top-25% hardest tokens at `K=1`, plus monotonic per-token depth margin $\text{ReLU}(\ell_k - \text{sg}(\ell_{k-1}) + m)$.
- **Uniform Base-Anchor KL**: Keeps $\text{KL}(p_{\text{ref}} \| p_{k=1})$ controlled (`kl_coef=0.08`) to preserve base fluency and prevent template drift.
- **CPU-Resident N-gram + Vectorized QSA (Qwen4)**: Keeps the 20.48 GB PLE N-gram table in host CPU RAM as `uint8` (`float8_e4m3fn` view) with ~8 MB per-step PCIe transfers, deterministic FP32-accumulated FP8 MoE experts, and a vectorized QSA indexer (`13.7×` training speedup).

---

## Side-by-Side Benchmark Comparison: `Qwen3.8-27B-FP8` vs `Qwen4-35B-A3B-FP8`

Both models were trained with the exact same LoopUS SFT recipe (`4k → 8k`, 80 steps / 2.62M tokens) and evaluated under identical paired 3-way ablations:
- **`Base`**: Untouched frozen FP8 base model (`K=1`, no adapter).
- **`K1` (SFT Only)**: Trained LoopUS adapter with looping disabled (`K=1`) — measures **pure SFT/LoRA effect (`K1 - Base`)**.
- **`Loop K3`**: Same trained adapter with 3 recurrent passes (`K=3`) — measures **pure Loop effect (`K3 - K1`)**.

### 1. Six-Benchmark Accuracy Comparison (Counts & Percentages)

| Benchmark (`n`) | Qwen3.8-27B `Base` | Qwen3.8-27B `K1` (SFT Only) | Qwen3.8-27B `Loop K3` | Qwen4-35B-A3B `Base` | Qwen4-35B-A3B `K1` (SFT Only) | Qwen4-35B-A3B `Loop K3` |
|---|---:|---:|---:|---:|---:|---:|
| **BigCodeBench-Hard** (148) | 38 (`25.68%`) | 39 (`26.35%`) | **40 (`27.03%`)** | 36 (`24.32%`) | 33 (`22.30%`) | **39 (`26.35%`)** |
| **LiveCodeBench v6 All** (175, non-think) | **77 (`44.00%`)** | 69 (`39.43%`) | 73 (`41.71%`) | **69 (`39.43%`)** | 64 (`36.57%`) | 63 (`36.00%`) |
| └ LCB-v6 Hard (80, non-think) | 10 (`12.50%`) | 9 (`11.25%`) | **12 (`15.00%`)** | **5 (`6.25%`)** | 4 (`5.00%`) | **5 (`6.25%`)** |
| **LCB-v6 Medium** (52, `think=T`, 4k) | **22 (`42.31%`)** | 21 (`40.38%`) | **22 (`42.31%`)** | 22 (`42.31%`) | 22 (`42.31%`) | **23 (`44.23%`)** |
| **BeyondAIME** (100, `think=T`, 4k) | 12 (`12.00%`) | 15 (`15.00%`) | **16 (`16.00%`)** | **23 (`23.00%`)** | 14 (`14.00%`) | 15 (`15.00%`) |
| **Generative Subtotal** (475) | 149 (`31.37%`) | 144 (`30.32%`) | **151 (`31.79%`)** | **150 (`31.58%`)** | 133 (`28.00%`) | 140 (`29.47%`) |
| **HLE-Text-MC** (513, 100% OOD) | **64 (`12.48%`)** | 63 (`12.28%`) | 63 (`12.28%`) | **70 (`13.65%`)** | 58 (`11.31%`) | 60 (`11.70%`) *(K4: 66 / 12.87%)* |
| **SuperGPQA-Hard** (1,000, Held-Out) | 231 (`23.10%`) | **237 (`23.70%`)** | 236 (`23.60%`) | 236 (`23.60%`) | **260 (`26.00%`)** | 259 (`25.90%`) *(K2: 265 / 26.50%)* |
| **Science MC Subtotal** (1,513) | 295 (`19.50%`) | **300 (`19.83%`)** | 299 (`19.76%`) | 306 (`20.22%`) | 318 (`21.02%`) | **319 (`21.08%`)** *(K4: 323 / 21.35%)* |
| **Grand Total (All 6 Benchmarks)** (1,988) | 444 (`22.33%`) | 444 (`22.33%`) | **450 (`22.64%`)** | 456 (`22.94%`) | 451 (`22.69%`) | **459 (`23.09%`)** |

### 2. SFT vs Loop Decomposition & Key Takeaways

| Summary Dimension | Effect | `Qwen3.8-27B-FP8` | `Qwen4-35B-A3B-FP8` |
|---|---|---:|---:|
| **Generative (475 items)** | Pure SFT (`K1 - Base`) | `-1.05%` (`-5`) | `-3.58%` (`-17`) |
| | **Pure Loop (`K3 - K1`)** | **`+1.47%` (`+7`, 4/4 positive)** | **`+1.47%` (`+7`, BCB `+4.05%`)** |
| **Science MC (1,513 items)** | Pure SFT (`K1 - Base`) | `+0.33%` (`Δlp +0.29`) | **`+0.79%` (`SuperGPQA +2.40%, Δlp +0.98`)** |
| | **Pure Loop (`K3 / K4 - K1`)** | `-0.07%` (`K2 +0.26%`, `Δlp +0.024`) | **`+0.07% / +0.33%` (`Δlp +0.49`)** |
| **Grand Total (1,988 items)** | **Net (`Loop K3 - Base`)** | **`+0.30%` (`+6`)** | **`+0.15%` (`+3`)** |

- **Loop is the consistent positive driver on generative reasoning across both architectures**: On the 475 generative coding/math items, pure SFT (`K1 - Base`) was negative on both models (`-1.05%` and `-3.58%`), whereas **pure Loop (`K3 - K1`) delivered the exact same `+1.47%` (+7 items) boost on both dense 27B and sparse 35B-A3B MoE** (including **`+4.05%` on BigCodeBench-Hard** for Qwen4 and **`+3.75%` on LCB-v6 Hard** for Qwen3.8).
- **Why Qwen4's SFT tax was larger on BeyondAIME**: `Qwen4-35B-A3B` Base is already a strong RL-tuned math model (`23%` vs Qwen3.8's `12%`). Off-policy SFT lengthened its chain-of-thought (raising 4k-token truncation from `76% → 84%`), costing `-9.00%` under the 4k budget, while Loop (`K1 → K3`) still added `+1.00%`.
- **Stronger depth calibration on Qwen4 Science MC**: On 1,513 direct science MC items, pure Loop improved gold-option log-probability by **`Δlp = +0.49`** (~20× larger than Qwen3.8's `+0.024`), with zero-shot depth extrapolation `K4` lifting OOD HLE-513 by **`+1.56%`** over `K1` and pushing combined accuracy to **`21.35%` (`+1.12%` vs Base)**.

### 3. SGLang Native Serving Performance (1× RTX PRO 6000 Blackwell 96 GB)

| Metric | `Qwen3.8-27B-FP8` (`Base` / `Loop K=3`) | `Qwen4-35B-A3B-FP8` (`Base` / `SFT K=1` / `Loop K=3`) |
|---|---:|---:|
| GPU Weight VRAM | `28.47 GB` / `39.97 GB` | **`36.64 GB` / `36.80 GB` / `36.80 GB`** |
| Host CPU RAM (PLE N-gram) | `0 GB` | **`20.48 GB` (pinned host RAM)** |
| KV Cache Capacity (BF16) | `443,934` / `230,600` tok | `1,157,184` / `1,151,936` / `640,512` tok |
| High-Concurrency Throughput | `~560` / **`~390 tok/s`** | `1,073` / `1,117` / `636 tok/s` (**`1,668 tok/s` K=3 w/ MTP `NEXTN(3/4)`**) |

---

## Repository Layout

```text
looped-Qwen3.8-Qwen4/
├── loopus/                                # Qwen3.5 / Qwen3.8-27B-FP8 training & eval package
│   ├── fp8_linear.py                      # Online blockwise FP8 dequant + LoRA wrapper
│   ├── loopus_model.py                    # LoopUSQwen35 (SelectiveGate, SFT, Analytic RLVR)
│   ├── prepare_data.py                    # Template-hygienic 4k/8k JSONL packer
│   ├── train_sft.py                       # 4k->8k curriculum LoopUS SFT trainer
│   ├── train_rlvr.py                      # Optional analytic STEM GRPO (RLVR) trainer
│   └── eval_loopus.py                     # PyTorch K=1..4 & LoopCD evaluator
├── loopus_qwen4/                          # Qwen4-35B-A3B-FP8 (CPU N-gram + FP8 MoE) package
│   ├── fast_kernels.py                    # Lossless P0-P4 GPU kernels (Triton W8A16 Grouped MoE, Tiered QSA, GDN/RMSNorm, 1-Pass LMHead)
│   ├── fp8_cpu_ngram.py                   # CPU-resident 20 GB FP8 N-gram + FP8 MoE loader (auto-applies fast_kernels)
│   ├── loopus_model.py                    # LoopUSQwen4 (v1/v3 decoupled, Merged RefLogP, Pinned (h0,h1) Cache, SelCkpt, RLTT-GRPO)
│   ├── prepare_data.py                    # Qwen4 native template 4k/8k JSONL packer (v1)
│   ├── prepare_v3_data.py                 # LoopUS-v3 HF/ModelScope dataset loader & 4k/8k/16k + distill-pair packer
│   ├── train_sft.py                       # 4k->8k LoopUS v1 SFT trainer (64 GB peak VRAM)
│   ├── train_v3_latent.py                 # LoopUS-v3 Stage 2A decoupled latent SFT + cross-length self-distill trainer
│   ├── rltt_rollout.py                    # Stage 2B zero-quant SGLang K=3 (MTP NEXTN) + LPT + decoupled async sandbox verifier
│   ├── train_v3_rltt_grpo.py              # Stage 2B lossless P0-P5 balanced Dr.GRPO + Stage 2A ref KL RLTT trainer
│   └── eval_loopus.py                     # PyTorch Base & K=1..4 evaluator
├── sglang_loopus/                         # Native SGLang LoopUS inference plugins
│   ├── SGLANG_BASE_COMMIT.txt             # Tested official SGLang base commits (Qwen4: 4852556f65, Qwen3.8: d5101d1719)
│   ├── qwen3_5_loopus.py                  # Qwen3.5/3.8 SGLang runtime (BF16 LoRA hooks + gates)
│   ├── qwen3_5_loopus.patch               # Minimal surgical patch for sglang qwen3_5.py
│   ├── qwen4_exp_loopus.py                # Qwen4-Exp SGLang runtime (v1 shared merge & v3 decoupled 1.14 GB virtual loop)
│   ├── qwen4_exp_loopus.patch             # Full upstream SGLang (4852556f65) patch: loop_config + v1/v3 LoopUS + MTP NEXTN + </think>
│   ├── apply_qwen4_sglang_patch.py        # Idempotent Qwen4-Exp installer (upstream SGLang & pre-looped forks)
│   └── verify_sglang_parity.py            # PyTorch vs SGLang parity verification tool
└── scripts/                               # One-click training & serving scripts
    ├── apply_sglang_patch.sh              # One-click SGLang installer (Qwen3.8 + Qwen4)
    ├── prepare_virtual_model.py           # 0-MB virtual K-loop model dir (Qwen3.8)
    ├── prepare_qwen4_virtual_model.py     # 0-MB virtual K-loop + CPU N-gram dir (Qwen4)
    ├── train_sft.sh                       # One-click Qwen3.8-27B SFT training
    ├── train_rlvr.sh                      # One-click Qwen3.8-27B STEM RLVR training
    ├── train_qwen4_sft.sh                 # One-click Qwen4-35B-A3B v1 SFT training
    ├── train_qwen4_v3.sh                  # One-click Qwen4-35B-A3B LoopUS-v3 Stage 2A training (auto-downloads dataset)
    ├── train_qwen4_v3_rltt.sh             # One-click Qwen4-35B-A3B LoopUS-v3 Stage 2B online RLTT-GRPO training
    ├── serve_sglang.sh                    # One-click SGLang K-loop server (Qwen3.8-27B)
    ├── serve_sglang_qwen4.sh              # One-click SGLang K-loop server (Qwen4-35B-A3B)
    └── chat_demo.py                       # OpenAI-compatible test client
```

---

## Quickstart

### 1. Installation & One-Click SGLang Patch

```bash
git clone https://github.com/yhfgyyf/looped-Qwen3.8-Qwen4.git
cd looped-Qwen3.8-Qwen4
pip install -r requirements.txt

# Installs native LoopUS support for BOTH Qwen3.8-27B and Qwen4-35B-A3B in your local SGLang
SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh
```

### 2. One-Click SGLang Serving (Auto-Download Adapter)

#### Option A: Serve `Qwen4-35B-A3B-FP8` (`K=3`, CPU N-gram + Lossless Native MTP `NEXTN(3/4)`)

```bash
# Auto-download adapter from HuggingFace (add ADAPTER_HUB=modelscope for ModelScope; set ENABLE_MTP=0 to disable MTP)
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
ADAPTER_REPO=yhfgyyf/loop-Qwen4-35B-A3B-FP8 \
LOOP_K=3 ENABLE_MTP=1 PORT=30029 \
bash scripts/serve_sglang_qwen4.sh
```

#### Option B: Serve `Qwen3.8-27B-FP8` (`K=3`)

```bash
# Auto-download adapter from HuggingFace (add ADAPTER_HUB=modelscope for ModelScope)
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
ADAPTER_REPO=yhfgyyf/loop-Qwen3.8-27B-FP8 \
LOOP_K=3 PORT=30028 \
bash scripts/serve_sglang.sh
```

#### Test the OpenAI-Compatible Endpoint

```bash
python3 scripts/chat_demo.py --url http://127.0.0.1:30029 --thinking \
  --prompt "Prove that there are infinitely many primes congruent to 3 mod 4."
```

### 3. One-Click Training on a Single 96 GB GPU

#### Train `Qwen4-35B-A3B-FP8` LoopUS-v3 Stage 2A (Decoupled `share_lora_k1=False` + Cross-Length Self-Distillation, ~77.6 GB Peak VRAM)

```bash
# Auto-downloads & packs yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3 (add DATASET_HUB=modelscope for ModelScope)
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
bash scripts/train_qwen4_v3.sh
```

#### Train `Qwen4-35B-A3B-FP8` LoopUS-v3 Stage 2B (Lossless P0–P6 Online RLTT-GRPO v2, ~67 GB Peak VRAM, ~47 min / 100 prompts)

```bash
# Fast Triton/Flash/Flex kernels enabled automatically (set QWEN4_FAST_KERNELS=0 to compare baseline)
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
S2A_CKPT=./outputs/qwen4_35b_loopus_v3_stage2a/loopus_adapter.pt \
PROMPTS_JSONL=/path/to/verifiable_prompts.jsonl \
NUM_ITERS=2 EPOCHS=1 \
bash scripts/train_qwen4_v3_rltt.sh
```

#### Train `Qwen4-35B-A3B-FP8` LoopUS v1 (Shared Core LoRA, ~64 GB Peak VRAM, ~745 tok/s)

```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
INPUT_JSONL="/path/to/your_sft_data.jsonl" \
bash scripts/train_qwen4_sft.sh
```

#### Train `Qwen3.8-27B-FP8` (~70 GB Peak VRAM, ~580 tok/s)

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
INPUT_JSONL="/path/to/your_sft_data.jsonl" \
bash scripts/train_sft.sh
```

---

## License

Apache-2.0. See [LICENSE](LICENSE).
