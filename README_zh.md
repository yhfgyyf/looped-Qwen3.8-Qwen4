# loop-Qwen

**面向 Qwen3.5 / Qwen3.8 FP8 混合架构（GatedDeltaNet + Attention）的 LoopUS 循环潜空间推理后训练与 SGLang 原生推理加速框架**

[English](README.md) | [中文说明](README_zh.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](requirements.txt)
[![SGLang](https://img.shields.io/badge/SGLang-Native_FP8_LoopUS-orange.svg)](sglang_loopus/)

`loop-Qwen` 支持在 **单张 96 GB GPU** 上将预训练 **Qwen3.5 / Qwen3.8-27B-FP8**（64 层混合架构，每组 3×GatedDeltaNet + 1×Full Attention）后训练改造为 **循环深度推理模型（LoopUS）**，并原生接入 **SGLang** 享受 FP8 算子、Radix 前缀缓存、每轮独立 KV/GDN 状态槽与 CUDA Graph 满速推理（`K=3` 实测 **~390 tok/s**，与 PyTorch 逐 token 严格一致）。

---

## 核心特性

- **单卡 96 GB 训 27B FP8**：在线块级 FP8 反量化（`loopus/fp8_linear.py`）+ FP32 主权重训练门控（`in_gate` / `out_gate` / `step_embed`）与核心共享 LoRA（`r=16`，总计仅 43M 可训练参数），实测支持 **`4k: B=4（峰值 69.7 GB, 580 tok/s）`** 与 **`8k: B=2（峰值 68.7 GB, 580 tok/s）`**。
- **V2.5-SFT 黄金去毒配方**：
  - **跨轮共享核心 LoRA（`share_lora_k1=True`）**：彻底消除 $K=1$ 与 $K \ge 2$ 的 LoRA 开关混杂，测得纯粹循环深度收益（$K=1 \to 2 \to 3 \to 4$）。
  - **难 Token 聚焦 + 渐进深度 Margin**：对 $K=1$ 损失最高的 Top-25% 难 token 施加 $4\times$ 权重，叠加单调深度约束 $\text{ReLU}(\ell_k - \text{sg}(\ell_{k-1}) + m)$。
  - **均匀基座 KL 锚定**：$\text{KL}(p_{\text{ref}} \| p_{k=1})$ 全程稳定在 `0.05–0.08`，零语风崩塌。
  - **严格思考模板洁癖**：严禁剥离 `<think>` 伪造短直答，打包后强制校验 `bad_nonthink = 0`。
- **Stage 2 解析 STEM RLVR（`V2-RLVR`）**：精确 Rao-Blackwellized 解析 GRPO + 选项排序 Margin + 跨深度 Margin + 4k SFT 回放（`HLE-513 100% OOD +7.41 pp`，`SuperGPQA-Hard +11.30 pp`）。
- **SGLang 原生 LoopUS 推理引擎**：
  - 未设置 `SGLANG_LOOPUS_CKPT` 环境变量时零侵入、零开销。
  - 0 MB 额外磁盘占用生成虚拟 $K$ 轮模型目录（`scripts/prepare_virtual_model.py`），每轮循环自动分配独立的 RadixAttention KV Cache 与 GatedDeltaNet `conv1d/ssm` 状态槽。
  - 通过 PyTorch 严格对齐验证（**5/5 argmax + 32 token 贪心解码 100% 逐 token 一致**）。

---

## 循环架构示意

```
输入 Token
     │
     ▼
┌────────────────────────────┐
│  编码段 (Layers 0 .. 23)    │  (冻结 FP8，仅跑 1 次 -> 锚点 h0)
└────────────┬───────────────┘
             │ h0
             ▼
┌───────────────────────────────────────────────────────────┐
│  循环核心段 (Layers 24 .. 39，共享 LoRA r=16)               │
│                                                           │
│  k = 1 :  h1 = Core(h0 + step_embed[0])                   │
│  k >= 2:  g_in  = in_gate(h0, h_{k-1})                    │
│           h_in  = h0 + g_in * (h_{k-1} - h0) + step[k-1]  │
│           u_k   = Core(h_in)                              │
│           g_out = out_gate(h_{k-1}, u_k)                  │
│           h_k   = h_{k-1} + g_out * (u_k - h_{k-1})       │
└────────────┬──────────────────────────────────────────────┘
             │ h_K  (推理期可按需切换 K = 1, 2, 3, 4)
             ▼
┌────────────────────────────┐
│  解码段 (Layers 40 .. 63)   │  (冻结 FP8，仅跑 1 次 -> logits)
└────────────────────────────┘
```

---

## 六大基准实测汇总（`Qwen3.8-27B-FP8`，单卡 96 GB）

### 1. 多领域评测总表（全部与原版冻结 `Base_K1` 同口径配对）

| 模型版本 | `BeyondAIME` (100, 奥赛数学 `think=T`) | `LCB-v6 Hard` (80, `think=F`) | `LCB-v6 All` (175, `think=F`) | `BigCodeBench-Hard` (环境完备) | `LCB-v6 Med` (52, `think=T`) | `HLE-Text-MC` (513, 100% OOD) | `SuperGPQA-Hard` (1,000, 留出) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Base_K1`** *(原版冻结)* | 12.00% | 12.50% | **44.57%** | 30.89% | 42.31% | 12.48% | 23.10% |
| **`V2-SFT K=3`** *(Opus-4.6 + 30%短答)* | — | 10.00% | 38.29% | **36.59% (+5.69%)** | **50.00% (+7.69%)** | 12.67% / **LoopCD 13.84%** | 24.20% |
| **`V2-RLVR K=3`** *(解析 STEM GRPO)* | — | 11.25% | 39.43% | 30.65% | — | **18.71% / LoopCD 19.69% (+7.41%)** | **34.70% (+11.30%)** |
| **`V2.5-SFT K=3`** *(去毒 + 2026多教师)* | **16.00% (+4.00%)** | **15.00% (+2.50%)** | 41.71% *(较V2回血+3.42)* | 32.52% (+1.63%) | 42.31% | K2 **13.06%** (`Δlp +0.66`) | **LoopCD_K2 24.20% (+1.10%)** |

### 2. SGLang 原生推理性能实测（1× RTX PRO 6000 Blackwell 96 GB）

| 指标 | 原版 `Qwen3.8-27B-FP8` (64层) | **`V2.5-SFT K=3` (96 虚拟层)** |
|---|---:|---:|
| 模型权重显存 / 加载耗时 | 28.47 GB / 2.97 s | 39.97 GB / 4.03 s |
| KV Cache 容量 (BF16) | 443,934 tokens | 230,600 tokens |
| Mamba/GDN 状态槽位 | 168 | 86 |
| 高并发 Decode 吞吐 | ~560 tok/s (bs=12) | **~390 tok/s (bs=16)** |
| PyTorch vs SGLang 对齐校验 | — | **5/5 argmax + 32/32 token 完全一致** |

完整实验分析见：[docs/BENCHMARK_REPORT_zh.md](docs/BENCHMARK_REPORT_zh.md)。

---

## 目录结构

```text
loop-Qwen/
├── loopus/                        # 训练与评测核心包
│   ├── fp8_linear.py              # 在线 FP8 块级反量化与 LoRA 包装层
│   ├── loopus_model.py            # LoopUSQwen35 核心（SelectiveGate、V2-SFT、V2-RLVR、Seq-GRPO）
│   ├── prepare_data.py            # 零模板污染 4k/8k JSONL 数据打包器
│   ├── train_v25_sft.py           # V2.5-SFT 大微批次 4k->8k 课程训练脚本
│   ├── train_v2_rlvr.py           # Stage 2 解析 STEM GRPO (V2-RLVR) 训练脚本
│   └── eval_loopus.py             # PyTorch K=1..4 与 LoopCD 多选基准评测脚本
├── sglang_loopus/                 # SGLang 原生 LoopUS 推理插件
│   ├── qwen3_5_loopus.py          # LoopUSRuntime、虚拟层映射、192 个 BF16 LoRA Hook
│   ├── qwen3_5_loopus.patch       # 针对 sglang/srt/models/qwen3_5.py 的标准 git 补丁
│   └── verify_sglang_parity.py    # PyTorch vs SGLang 逐 token 精度对齐检验脚本
├── scripts/                       # 一键启动脚本
│   ├── train_v25_sft.sh           # 一键数据打包 + V2.5-SFT 训练
│   ├── train_v2_rlvr.sh           # 一键 Stage 2 解析 RLVR 训练
│   ├── apply_sglang_patch.sh      # 一键给本地 SGLang 打 LoopUS 补丁
│   ├── prepare_virtual_model.py   # 0 MB 额外磁盘生成 K 轮虚拟模型目录
│   ├── serve_sglang.sh            # 一键启动 SGLang 原生 LoopUS OpenAI API 服务
│   └── chat_demo.py               # 零依赖 OpenAI 接口快速测试客户端
└── docs/
    └── BENCHMARK_REPORT_zh.md     # 完整实验报告
```

---

## 快速上手（一键训练与一键推理）

### 0. 安装训练依赖

```bash
pip install -r requirements.txt
```

### 1. 一键训练（`V2.5-SFT`，`4k → 8k` 课程）

准备标准 OpenAI 格式 JSONL 数据（`{"messages": [...]}`，支持 `<think>...</think>`、`reasoning_content` 与多轮 `tool_calls`），直接运行：

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
INPUT_JSONL="/path/to/train_coding.jsonl /path/to/train_math.jsonl" \
OUTPUT_DIR=./outputs/loopus_v25_sft \
bash scripts/train_v25_sft.sh
```

> **显存适配提示**：默认面向 96 GB 单卡配置 `BS_4K=4 ACCUM_4K=2`（~69.7 GB）与 `BS_8K=2 ACCUM_8K=2`（~68.7 GB）。若在 48–80 GB 显存显卡上运行，覆盖环境变量即可：`BS_4K=2 ACCUM_4K=4 BS_8K=1 ACCUM_8K=4`。

*(可选)* **Stage 2 解析 STEM RLVR（`V2-RLVR`）一键训练**：
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
INIT_CKPT=./outputs/loopus_v25_sft/v25_sft_best.pt \
RLVR_JSONL=/path/to/mc_stem_train.jsonl \
REPLAY_4K_PT=./work/packed_data/train_4k.pt \
bash scripts/train_v2_rlvr.sh
```

### 2. 一键给本地 SGLang 安装 LoopUS 插件

```bash
SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh
```

### 3. 一键启动 SGLang 原生 `K=3` 推理服务

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
CKPT_PATH=./outputs/loopus_v25_sft/v25_sft_best.pt \
LOOP_K=3 PORT=30028 \
bash scripts/serve_sglang.sh
```

服务就绪后，一键对话验证：
```bash
python3 scripts/chat_demo.py --url http://127.0.0.1:30028 --thinking \
  --prompt "Prove that there are infinitely many primes congruent to 3 mod 4."
```

---

## 开源协议

本项目基于 [Apache-2.0](LICENSE) 协议开源。
