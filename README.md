# looped-Qwen3.8-27B

**Recurrent-Depth Latent Reasoning (LoopUS) Post-Training & Native SGLang FP8 Serving for Qwen3.5 / Qwen3.8 Hybrid Models**

[English](README.md) | [中文说明](README_zh.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HuggingFace Adapter](https://img.shields.io/badge/HuggingFace-loop--Qwen3.8--27B--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/loop-Qwen3.8-27B-FP8)
[![ModelScope Adapter](https://img.shields.io/badge/ModelScope-loop--Qwen3.8--27B--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/loop-Qwen3.8-27B-FP8)
[![SGLang](https://img.shields.io/badge/SGLang-Native_FP8_LoopUS-orange.svg)](sglang_loopus/)

`looped-Qwen3.8-27B` equips a pretrained **Qwen3.5 / Qwen3.8-27B-FP8** hybrid model (3 GatedDeltaNet + 1 Full Attention per group, 64 layers) with **recurrent-depth latent reasoning (LoopUS)** on a **single 96 GB GPU**, and serves it natively in **SGLang** with FP8 kernels, Radix Prefix Caching, independent per-pass KV/GDN caches, and CUDA Graphs (**~390 tok/s at `K=3`**, bit-level parity with PyTorch).

### Pretrained Adapter Weights

| Hub | Model ID | Link |
|---|---|---|
| **HuggingFace** | `yhfgyyf/loop-Qwen3.8-27B-FP8` | https://huggingface.co/yhfgyyf/loop-Qwen3.8-27B-FP8 |
| **ModelScope** | `yhfgyyf/loop-Qwen3.8-27B-FP8` | https://modelscope.cn/models/yhfgyyf/loop-Qwen3.8-27B-FP8 |

---

## Highlights

- **Single-GPU 27B FP8 Training**: On-the-fly blockwise FP8 dequantization (`loopus/fp8_linear.py`) + FP32 master weights for Selective Gates (`in_gate`, `out_gate`, `step_embed`) and Shared Core LoRA (`r=16`, `42.98M` trainable params, ~164 MB adapter) — trains at **`4k: B=4 (~69.7 GB VRAM, 580 tok/s)`** and **`8k: B=2 (~68.7 GB VRAM, 580 tok/s)`** on 1× 96 GB GPU.
- **LoopUS SFT Recipe**:
  - **Shared Core LoRA across $K=1 \dots K$** (`share_lora_k1=True`), enabling clean recurrent depth scaling ($K=1 \to 2 \to 3 \to 4$).
  - **Hard-Token Focusing** (Top-25% hardest $K=1$ tokens receive $4\times$ weight on $k \ge 2$) + **Progressive Depth Margin** $\text{ReLU}(\ell_k - \text{sg}(\ell_{k-1}) + m)$.
  - **Uniform Base-Anchor KL** ($\text{KL}(p_{\text{ref}} \| p_{k=1})$) keeping drift cleanly in `0.05–0.08` with zero style collapse.
  - **Strict Thinking-Template Hygiene**: Zero `<think>` stripping / bare-answer contamination (`bad_nonthink = 0`).
- **Optional Analytical STEM RLVR**: Exact Rao-Blackwellized GRPO + pairwise rank margin + cross-loop depth margin + interleaved 4k SFT replay (`loopus/train_rlvr.py`).
- **Native SGLang LoopUS Runtime**:
  - Zero overhead when `SGLANG_LOOPUS_CKPT` is unset.
  - 0-MB extra-disk virtual $K$-loop model directory (`scripts/prepare_virtual_model.py`) giving every loop pass $k=1 \dots K$ its own RadixAttention KV cache & GatedDeltaNet recurrent/conv1d state slots.
  - Verified **5/5 argmax + 32-token exact greedy parity** against PyTorch `LoopUSQwen35`.

---

## Architecture

```text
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
             │ h_K  (dynamic K = 1, 2, 3, or 4 at inference)
             ▼
┌────────────────────────────┐
│  Decoder (Layers 40 .. 63) │  (Frozen FP8, runs once -> logits)
└────────────────────────────┘
```

---

## Benchmark Results (`Qwen3.8-27B-FP8`, Single 96 GB GPU)

### 1. Released Adapter Evaluation & Ablation (`yhfgyyf/loop-Qwen3.8-27B-FP8`)

To disentangle **SFT/LoRA gains** (`K=1` vs Base) from **pure recurrent-loop gains** (`K=3` vs `K=1` using identical weights), all benchmarks are evaluated under strictly paired settings:

#### A. Code & Olympiad Math Generation (475 items total, Native SGLang FP8)

| Benchmark | Base `Qwen3.8-27B-FP8` | `LoopUS (K=1, No Loop)` | **`LoopUS (K=3, Looped)`** | Pure SFT (`K1 - Base`) | **Pure Loop (`K3 - K1`)** |
|---|---:|---:|---:|---:|---:|
| **BeyondAIME** (100, Olympiad Math, `think=T, 4k`) | 12.00% (12) | 15.00% (15) | **16.00% (16)** | +3.00% | **+1.00%** |
| **LiveCodeBench v6 Hard** (80, `think=F`) | 12.50% (10) | 11.25% (9) | **15.00% (12)** | -1.25% | **+3.75%** |
| **LiveCodeBench v6 All** (175, `think=F`) | **44.00% (77)** | 39.43% (69) | 41.71% (73) | -4.57% | **+2.29%** |
| **LiveCodeBench v6 Medium** (52, `think=T, 4k`) | 42.31% (22) | 40.38% (21) | **42.31% (22)** | -1.92% | **+1.92%** |
| **BigCodeBench-Hard** (Env-Valid 124 / All 148) | 30.65% (38) | 31.45% (39) | **32.26% (40)** | +0.81% | **+0.81%** |
| **Combined Generative Suite (`n=475`)** | 31.37% (149) | 30.32% (144) | **31.79% (151)** | -1.05% | **+1.47% (4/4 positive)** |

#### B. Direct Science Multiple-Choice (1,513 items total, PyTorch Paired)

| Benchmark | Base `Qwen3.8-27B-FP8` | `LoopUS (K=1, No Loop)` | `LoopUS (K=2)` | `LoopUS (K=3)` | Pure SFT (`K1 - Base`) | Pure Loop (`K2/K3 - K1`) |
|---|---:|---:|---:|---:|---:|---:|
| **HLE-Text-MC** (513, 100% OOD) | 12.48% (`lp=-3.24`) | 12.28% (`lp=-2.61`) | **13.06%** | 12.28% (`lp=-2.58`) | -0.19% (`Δlp +0.630`) | `K2 +0.78%`, `Δlp +0.028` |
| **SuperGPQA-Hard** (1,000, Held-Out) | 23.10% (`lp=-2.27`) | 23.70% (`lp=-2.15`) | 23.70% | 23.60% *(LoopCD_K2 **24.20%**)* | +0.60% (`Δlp +0.120`) | `LoopCD_K2 +0.50%`, `Δlp +0.022` |
| **Combined Science (`n=1,513`)** | 19.50% (295) | 19.83% (300) | **20.09% (304)** *(LoopCD **20.22%**)* | 19.76% (299) | +0.33% (`Δlp +0.293`) | `K2 +0.26%` / `LoopCD +0.40%`, `Δlp +0.024` |

> **Takeaway**: **SFT (`K=1`)** drives most of the distribution/calibration gain on Olympiad Math (`BeyondAIME +3.00%`) and Science gold log-probability (`Δlp +0.293`), while **Recurrent Looping (`K=1 → K=3`)** delivers **4/4 strictly positive gains** across all code and math generation benchmarks (`+1.47%` combined, `+3.75%` on `LCB-v6 Hard`), turning the combined generative suite from `-1.05%` (`K=1`) into a net gain over the base model (`31.37% → 31.79%`).

### 2. SGLang Native FP8 Serving Performance (1× RTX PRO 6000 Blackwell 96 GB)

| Metric | Base `Qwen3.8-27B-FP8` (64L) | **`loop-Qwen3.8-27B-FP8` (`K=3`, 96 Virtual L)** |
|---|---:|---:|
| Weight VRAM / Load Time | 28.47 GB / 2.97 s | 39.97 GB / 4.03 s |
| KV Cache Capacity (BF16) | 443,934 tokens | 230,600 tokens |
| Mamba/GDN State Slots | 168 | 86 |
| High-Concurrency Decode Throughput | ~560 tok/s (bs=12) | **~390 tok/s (bs=16)** |
| PyTorch vs SGLang Parity | — | **5/5 argmax + 32/32 tok exact** |

---

## Repository Structure

```text
looped-Qwen3.8-27B/
├── loopus/                        # Core PyTorch training & evaluation package
│   ├── fp8_linear.py              # On-the-fly blockwise FP8 dequantization + LoRA wrapper
│   ├── loopus_model.py            # LoopUSQwen35 (SelectiveGate, SFT, Analytical RLVR, Seq-GRPO)
│   ├── prepare_data.py            # Zero-contamination 4k/8k JSONL dataset packer
│   ├── train_sft.py               # LoopUS 4k->8k curriculum SFT trainer (scaled micro-batch)
│   ├── train_rlvr.py              # Analytical Rao-Blackwellized GRPO (RLVR) trainer
│   └── eval_loopus.py             # PyTorch K=1..4 + LoopCD multiple-choice evaluator
├── sglang_loopus/                 # Native SGLang LoopUS runtime
│   ├── qwen3_5_loopus.py          # LoopUSRuntime, virtual layer mapper, BF16 LoRA hooks
│   ├── qwen3_5_loopus.patch       # Surgical patch for sglang/srt/models/qwen3_5.py
│   └── verify_sglang_parity.py    # PyTorch vs SGLang parity verification tool
└── scripts/                       # One-click scripts
    ├── train_sft.sh               # One-click data packing + SFT training
    ├── train_rlvr.sh              # One-click Analytical STEM RLVR training
    ├── apply_sglang_patch.sh      # One-click SGLang patch installer
    ├── prepare_virtual_model.py   # 0-MB extra-disk virtual K-loop model dir generator
    ├── serve_sglang.sh            # One-click SGLang K-loop server (supports HF/ModelScope auto-download)
    └── chat_demo.py               # Zero-dependency OpenAI client demo
```

---

## Quickstart

### 1. One-Click SGLang Inference with Pretrained Adapter

First apply the one-time SGLang LoopUS patch:
```bash
SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh
```

Launch the SGLang `K=3` server directly using the official HuggingFace adapter (`yhfgyyf/loop-Qwen3.8-27B-FP8`, auto-downloaded on first run):
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
ADAPTER_REPO=yhfgyyf/loop-Qwen3.8-27B-FP8 \
LOOP_K=3 PORT=30028 \
bash scripts/serve_sglang.sh
```

Or auto-download from ModelScope (`https://modelscope.cn/models/yhfgyyf/loop-Qwen3.8-27B-FP8`):
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
ADAPTER_REPO=yhfgyyf/loop-Qwen3.8-27B-FP8 ADAPTER_HUB=modelscope \
LOOP_K=3 PORT=30028 \
bash scripts/serve_sglang.sh
```

Or point to a local checkpoint via `CKPT_PATH`:
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
CKPT_PATH=./outputs/loopus_sft/loopus_adapter.pt \
LOOP_K=3 PORT=30028 \
bash scripts/serve_sglang.sh
```

Test the running OpenAI-compatible server:
```bash
python3 scripts/chat_demo.py --url http://127.0.0.1:30028 --thinking \
  --prompt "Prove that there are infinitely many primes congruent to 3 mod 4."
```

---

### 2. One-Click Training (`4k → 8k` Curriculum)

Install training dependencies:
```bash
pip install -r requirements.txt
```

Prepare one or more standard OpenAI-format JSONL files (`{"messages": [...]}` with optional `<think>...</think>`, `reasoning_content`, or `tool_calls`), then launch:
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
INPUT_JSONL="/path/to/train_coding.jsonl /path/to/train_math.jsonl" \
OUTPUT_DIR=./outputs/loopus_sft \
bash scripts/train_sft.sh
```

> **VRAM Tuning**: Default uses `BS_4K=4 ACCUM_4K=2` (~69.7 GB VRAM) and `BS_8K=2 ACCUM_8K=2` (~68.7 GB VRAM). On 48–80 GB GPUs, override with `BS_4K=2 ACCUM_4K=4 BS_8K=1 ACCUM_8K=4`.

*(Optional)* **Analytical STEM RLVR Training**:
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
INIT_CKPT=./outputs/loopus_sft/loopus_adapter.pt \
RLVR_JSONL=/path/to/mc_stem_train.jsonl \
REPLAY_4K_PT=./work/packed_data/train_4k.pt \
bash scripts/train_rlvr.sh
```

---

## License

Apache-2.0. See [LICENSE](LICENSE).
