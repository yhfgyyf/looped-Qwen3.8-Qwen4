# loop-Qwen

**Looped Latent Reasoning (LoopUS) Post-Training & Native SGLang FP8 Serving for Qwen3.5 / Qwen3.8 Hybrid GatedDeltaNet-Attention Models**

[English](README.md) | [中文说明](README_zh.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](requirements.txt)
[![SGLang](https://img.shields.io/badge/SGLang-Native_FP8_LoopUS-orange.svg)](sglang_loopus/)

`loop-Qwen` turns a pretrained **Qwen3.5 / Qwen3.8-27B-FP8** hybrid model (3 GatedDeltaNet + 1 Full Attention per group, 64 layers) into a **recurrent-depth reasoning model (LoopUS)** on a **single 96 GB GPU** and serves it natively in **SGLang** with FP8 kernels, Radix Prefix Caching, independent per-pass KV/GDN caches, and CUDA Graphs (**~390 tok/s at K=3**, bit-level parity with PyTorch).

---

## Highlights

- **Single-GPU 27B FP8 Training**: On-the-fly blockwise FP8 dequantization (`loopus/fp8_linear.py`) + FP32 master weights for Selective Gates (`in_gate`, `out_gate`, `step_embed`) and Shared Core LoRA (`r=16`, 43M trainable params) — trains at **`4k: B=4 (~69.7 GB VRAM, 580 tok/s)`** and **`8k: B=2 (~68.7 GB VRAM, 580 tok/s)`** on 1× 96 GB GPU.
- **V2.5-SFT Golden Recipe**:
  - **Shared Core LoRA across $K=1 \dots K$** (`share_lora_k1=True`), isolating pure recurrent depth scaling ($K=1 \to 2 \to 3 \to 4$) without LoRA-toggle confounds.
  - **Hard-Token Focusing** (Top-25% hardest $K=1$ tokens receive $4\times$ weight on $k \ge 2$) + **Progressive Depth Margin** $\text{ReLU}(\ell_k - \text{sg}(\ell_{k-1}) + m)$.
  - **Uniform Base-Anchor KL** ($\text{KL}(p_{\text{ref}} \| p_{k=1})$) keeping drift cleanly in `0.05–0.08` with zero style collapse.
  - **Strict Thinking-Template Hygiene**: Zero `<think>` stripping / bare-answer pollution (`bad_nonthink = 0`).
- **Stage 2 Analytical RLVR (`V2-RLVR`)**: Exact Rao-Blackwellized GRPO + pairwise rank margin + cross-loop depth margin + interleaved 4k SFT replay (`HLE-513 OOD +7.41 pp`, `SuperGPQA-Hard +11.30 pp`).
- **Native SGLang LoopUS Runtime**:
  - Zero overhead when `SGLANG_LOOPUS_CKPT` is unset.
  - 0-MB extra-disk virtual $K$-loop model directory (`scripts/prepare_virtual_model.py`) giving every loop pass $k=1 \dots K$ its own RadixAttention KV cache & GatedDeltaNet recurrent/conv1d state slots.
  - Verified **5/5 argmax + 32-token exact greedy parity** against PyTorch `LoopUSQwen35`.

---

## Architecture

```
Input Tokens
     │
     ▼
┌────────────────────────────┐
│  Encoder (Layers 0 .. 23)  │  (Frozen FP8, runs once -> anchor h0)
└────────────┬───────────────┘
             │ h0
             ▼
┌───────────────────────────────────────────────────────────┐
│  Recurrent Core (Layers 24 .. 39, Shared LoRA r=16)       │
│                                                           │
│  k = 1 :  h1 = Core(h0 + step_embed[0])                   │
│  k >= 2:  g_in  = in_gate(h0, h_{k-1})                    │
│           h_in  = h0 + g_in * (h_{k-1} - h0) + step[k-1]  │
│           u_k   = Core(h_in)                              │
│           g_out = out_gate(h_{k-1}, u_k)                  │
│           h_k   = h_{k-1} + g_out * (u_k - h_{k-1})       │
└────────────┬──────────────────────────────────────────────┘
             │ h_K  (K = 1, 2, 3, or 4)
             ▼
┌────────────────────────────┐
│  Decoder (Layers 40 .. 63) │  (Frozen FP8, runs once -> logits)
└────────────────────────────┘
```

---

## Benchmark Results (`Qwen3.8-27B-FP8`, Single 96 GB GPU)

### 1. Multi-Domain Evaluation (All Paired vs Frozen `Base_K1`)

| Model Variant | `BeyondAIME` (100, Math `think=T`) | `LCB-v6 Hard` (80, `think=F`) | `LCB-v6 All` (175, `think=F`) | `BigCodeBench-Hard` (Env-Valid) | `LCB-v6 Med` (52, `think=T`) | `HLE-Text-MC` (513, 100% OOD) | `SuperGPQA-Hard` (1,000, Held-Out) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Base_K1`** *(Frozen)* | 12.00% | 12.50% | **44.57%** | 30.89% | 42.31% | 12.48% | 23.10% |
| **`V2-SFT K=3`** *(Opus-4.6 + 30% direct)* | — | 10.00% | 38.29% | **36.59% (+5.69%)** | **50.00% (+7.69%)** | 12.67% / **LoopCD 13.84%** | 24.20% |
| **`V2-RLVR K=3`** *(Analytical STEM GRPO)* | — | 11.25% | 39.43% | 30.65% | — | **18.71% / LoopCD 19.69% (+7.41%)** | **34.70% (+11.30%)** |
| **`V2.5-SFT K=3`** *(Detoxed + 2026 Multi-Teacher)* | **16.00% (+4.00%)** | **15.00% (+2.50%)** | 41.71% *(+3.42 vs V2)* | 32.52% (+1.63%) | 42.31% | K2 **13.06%** (`Δlp +0.66`) | **LoopCD_K2 24.20% (+1.10%)** |

### 2. SGLang Native FP8 Serving Performance (1× RTX PRO 6000 Blackwell 96 GB)

| Metric | Base `Qwen3.8-27B-FP8` (64L) | **`V2.5-SFT K=3` (96 Virtual L)** |
|---|---:|---:|
| Weight VRAM / Load Time | 28.47 GB / 2.97 s | 39.97 GB / 4.03 s |
| KV Cache Capacity (BF16) | 443,934 tokens | 230,600 tokens |
| Mamba/GDN State Slots | 168 | 86 |
| High-Concurrency Decode Throughput | ~560 tok/s (bs=12) | **~390 tok/s (bs=16)** |
| PyTorch vs SGLang Parity | — | **5/5 argmax + 32/32 tok exact** |

Full experimental analysis (Chinese): [docs/BENCHMARK_REPORT_zh.md](docs/BENCHMARK_REPORT_zh.md).

---

## Repository Structure

```text
loop-Qwen/
├── loopus/                        # Core PyTorch training & evaluation package
│   ├── fp8_linear.py              # On-the-fly blockwise FP8 dequantization + LoRA wrapper
│   ├── loopus_model.py            # LoopUSQwen35 (SelectiveGate, V2-SFT, V2-RLVR, Seq-GRPO)
│   ├── prepare_data.py            # Zero-contamination 4k/8k JSONL dataset packer
│   ├── train_v25_sft.py           # V2.5-SFT 4k->8k curriculum trainer (scaled micro-batch)
│   ├── train_v2_rlvr.py           # Stage 2 Analytical Rao-Blackwellized GRPO trainer
│   └── eval_loopus.py             # PyTorch K=1..4 + LoopCD multiple-choice evaluator
├── sglang_loopus/                 # Native SGLang LoopUS runtime
│   ├── qwen3_5_loopus.py          # LoopUSRuntime, virtual layer mapper, BF16 LoRA hooks
│   ├── qwen3_5_loopus.patch       # Surgical patch for sglang/srt/models/qwen3_5.py
│   └── verify_sglang_parity.py    # PyTorch vs SGLang parity verification tool
├── scripts/                       # One-click scripts
│   ├── train_v25_sft.sh           # One-click V2.5-SFT data packing + training
│   ├── train_v2_rlvr.sh           # One-click Stage 2 Analytical RLVR training
│   ├── apply_sglang_patch.sh      # One-click SGLang patch installer
│   ├── prepare_virtual_model.py   # 0-MB extra-disk virtual K-loop model dir generator
│   ├── serve_sglang.sh            # One-click SGLang K-loop OpenAI API server
│   └── chat_demo.py               # Zero-dependency OpenAI client demo
└── docs/
    └── BENCHMARK_REPORT_zh.md     # Complete experimental report
```

---

## Quickstart

### 0. Install Dependencies

```bash
pip install -r requirements.txt
```

### 1. One-Click Training (`V2.5-SFT`, 4k → 8k Curriculum)

Prepare one or more standard OpenAI-format JSONL files (`{"messages": [...]}` with optional `<think>...</think>` or `reasoning_content` / `tool_calls`), then run:

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
INPUT_JSONL="/path/to/train_coding.jsonl /path/to/train_math.jsonl" \
OUTPUT_DIR=./outputs/loopus_v25_sft \
bash scripts/train_v25_sft.sh
```

> **VRAM Tuning**: Default uses `BS_4K=4 ACCUM_4K=2` (~69.7 GB VRAM) and `BS_8K=2 ACCUM_8K=2` (~68.7 GB VRAM). On 48–80 GB GPUs, override with `BS_4K=2 ACCUM_4K=4 BS_8K=1 ACCUM_8K=4`.

*(Optional)* **Stage 2 Analytical STEM RLVR (`V2-RLVR`)**:
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
INIT_CKPT=./outputs/loopus_v25_sft/v25_sft_best.pt \
RLVR_JSONL=/path/to/mc_stem_train.jsonl \
REPLAY_4K_PT=./work/packed_data/train_4k.pt \
bash scripts/train_v2_rlvr.sh
```

### 2. Patch SGLang (One-Time Setup)

```bash
SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh
```

### 3. One-Click SGLang Native `K=3` Inference Server

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
CKPT_PATH=./outputs/loopus_v25_sft/v25_sft_best.pt \
LOOP_K=3 PORT=30028 \
bash scripts/serve_sglang.sh
```

Test with the built-in OpenAI chat client:
```bash
python3 scripts/chat_demo.py --url http://127.0.0.1:30028 --thinking \
  --prompt "Prove that there are infinitely many primes congruent to 3 mod 4."
```

---

## License

Apache-2.0. See [LICENSE](LICENSE).
