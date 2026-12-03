# looped-Qwen3.8-27B

**面向 Qwen3.5 / Qwen3.8 FP8 混合架构（GatedDeltaNet + Attention）的 LoopUS 循环潜空间推理后训练与 SGLang 原生推理加速框架**

[English](README.md) | [中文说明](README_zh.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HuggingFace Adapter](https://img.shields.io/badge/HuggingFace-loop--Qwen3.8--27B--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/loop-Qwen3.8-27B-FP8)
[![ModelScope Adapter](https://img.shields.io/badge/ModelScope-loop--Qwen3.8--27B--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/loop-Qwen3.8-27B-FP8)
[![SGLang](https://img.shields.io/badge/SGLang-Native_FP8_LoopUS-orange.svg)](sglang_loopus/)

`looped-Qwen3.8-27B` 支持在 **单张 96 GB GPU** 上将预训练 **Qwen3.5 / Qwen3.8-27B-FP8**（64 层混合架构，每组 3×GatedDeltaNet + 1×Full Attention）后训练改造为 **循环深度推理模型（LoopUS）**，并原生接入 **SGLang** 享受 FP8 算子、Radix 前缀缓存、每轮独立 KV/GDN 状态槽与 CUDA Graph 满速推理（`K=3` 实测 **~390 tok/s**，与 PyTorch 逐 token 严格一致）。

### 预训练适配器权重下载

| 平台 | 模型仓库 | 地址 |
|---|---|---|
| **HuggingFace** | `yhfgyyf/loop-Qwen3.8-27B-FP8` | https://huggingface.co/yhfgyyf/loop-Qwen3.8-27B-FP8 |
| **ModelScope（魔搭）** | `yhfgyyf/loop-Qwen3.8-27B-FP8` | https://modelscope.cn/models/yhfgyyf/loop-Qwen3.8-27B-FP8 |

---

## 核心特性

- **单卡 96 GB 训 27B FP8**：在线块级 FP8 反量化（`loopus/fp8_linear.py`）+ FP32 主权重训练门控（`in_gate` / `out_gate` / `step_embed`）与核心共享 LoRA（`r=16`，仅 `42.98M` 可训练参数，适配器体积 ~164 MB），实测支持 **`4k: B=4（峰值 69.7 GB, 580 tok/s）`** 与 **`8k: B=2（峰值 68.7 GB, 580 tok/s）`**。
- **LoopUS SFT 训练配方**：
  - **跨轮共享核心 LoRA（`share_lora_k1=True`）**：确保 $K=1 \to 2 \to 3 \to 4$ 的纯粹循环深度扩展收益。
  - **难 Token 聚焦 + 渐进深度 Margin**：对 $K=1$ 损失最高的 Top-25% 难 token 施加 $4\times$ 权重，叠加单调深度约束 $\text{ReLU}(\ell_k - \text{sg}(\ell_{k-1}) + m)$。
  - **均匀基座 KL 锚定**：$\text{KL}(p_{\text{ref}} \| p_{k=1})$ 全程稳定在 `0.05–0.08`，零语风崩塌。
  - **严格思考模板洁癖**：严禁剥离 `<think>` 伪造短直答，打包后强制校验 `bad_nonthink = 0`。
- **可选解析 STEM RLVR**：精确 Rao-Blackwellized 解析 GRPO + 选项排序 Margin + 跨深度 Margin + 4k SFT 回放（`loopus/train_rlvr.py`）。
- **SGLang 原生 LoopUS 推理引擎**：
  - 未设置 `SGLANG_LOOPUS_CKPT` 环境变量时零侵入、零开销。
  - 0 MB 额外磁盘占用生成虚拟 $K$ 轮模型目录（`scripts/prepare_virtual_model.py`），每轮循环自动分配独立的 RadixAttention KV Cache 与 GatedDeltaNet `conv1d/ssm` 状态槽。
  - 通过 PyTorch 严格对齐验证（**5/5 argmax + 32 token 贪心解码 100% 逐 token 一致**）。

---

## 循环架构示意

```text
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

## 基准实测汇总（`Qwen3.8-27B-FP8`，单卡 96 GB）

### 1. 已发布适配器多领域评测与消融拆解（`yhfgyyf/loop-Qwen3.8-27B-FP8`）

为精确区分 **纯 SFT/LoRA 收益**（`K=1` 关闭循环 vs 原版）与 **纯 Loop 循环深度收益**（同套权重下 `K=3` vs `K=1`），全部基准均采用严格配对评测：

#### A. 代码与奥赛数学生成基准（共 475 题，SGLang 原生 FP8 推理）

| 评测基准 | 原版 `Qwen3.8-27B-FP8` | `LoopUS (K=1, 无循环)` | **`LoopUS (K=3, 循环3轮)`** | 纯 SFT 效应 (`K1 - Base`) | **纯 Loop 效应 (`K3 - K1`)** |
|---|---:|---:|---:|---:|---:|
| **BeyondAIME**（100 题，奥赛数学 `think=T, 4k`） | 12.00% (12) | 15.00% (15) | **16.00% (16)** | +3.00% | **+1.00%** |
| **LiveCodeBench v6 Hard**（80 题，`think=F`） | 12.50% (10) | 11.25% (9) | **15.00% (12)** | -1.25% | **+3.75%** |
| **LiveCodeBench v6 All**（175 题，`think=F`） | **44.00% (77)** | 39.43% (69) | 41.71% (73) | -4.57% | **+2.29%** |
| **LiveCodeBench v6 Medium**（52 题，`think=T, 4k`） | 42.31% (22) | 40.38% (21) | **42.31% (22)** | -1.92% | **+1.92%** |
| **BigCodeBench-Hard**（环境完备 124 / 全量 148） | 30.65% (38) | 31.45% (39) | **32.26% (40)** | +0.81% | **+0.81%** |
| **生成基准 4 项合并（`n=475`）** | 31.37% (149) | 30.32% (144) | **31.79% (151)** | -1.05% | **+1.47%（4/4 全线正向）** |

#### B. 科学直答多选基准（共 1,513 题，PyTorch 精确配对）

| 评测基准 | 原版 `Qwen3.8-27B-FP8` | `LoopUS (K=1, 无循环)` | `LoopUS (K=2)` | `LoopUS (K=3)` | 纯 SFT 效应 (`K1 - Base`) | 纯 Loop 效应 (`K2/K3 - K1`) |
|---|---:|---:|---:|---:|---:|---:|
| **HLE-Text-MC**（513 题，100% OOD） | 12.48% (`lp=-3.24`) | 12.28% (`lp=-2.61`) | **13.06%** | 12.28% (`lp=-2.58`) | -0.19% (`Δlp +0.630`) | `K2 +0.78%`, `Δlp +0.028` |
| **SuperGPQA-Hard**（1,000 题，留出） | 23.10% (`lp=-2.27`) | 23.70% (`lp=-2.15`) | 23.70% | 23.60% *(LoopCD_K2 **24.20%**)* | +0.60% (`Δlp +0.120`) | `LoopCD_K2 +0.50%`, `Δlp +0.022` |
| **科学直答合并（`n=1,513`）** | 19.50% (295) | 19.83% (300) | **20.09% (304)** *(LoopCD **20.22%**)* | 19.76% (299) | +0.33% (`Δlp +0.293`) | `K2 +0.26%` / `LoopCD +0.40%`, `Δlp +0.024` |

> **消融结论**：**纯 SFT (`K=1`)** 主导奥赛数学基础提升（`BeyondAIME +3.00%`）与科学题 log-prob 校准（`Δlp +0.293`）；而 **纯 Loop 循环深度（`K=1 → K=3`）** 在全部 4 项代码与数学生成基准上实现 **4/4 全线正增益**（合并净增 `+1.47%`，`LCB-v6 Hard +3.75%`），直接将关闭循环时的 `-1.05%` 扭负为正并反超原版基座（`31.37% → 31.79%`）。

### 2. SGLang 原生推理性能实测（1× RTX PRO 6000 Blackwell 96 GB）

| 指标 | 原版 `Qwen3.8-27B-FP8` (64层) | **`loop-Qwen3.8-27B-FP8` (`K=3`, 96 虚拟层)** |
|---|---:|---:|
| 模型权重显存 / 加载耗时 | 28.47 GB / 2.97 s | 39.97 GB / 4.03 s |
| KV Cache 容量 (BF16) | 443,934 tokens | 230,600 tokens |
| Mamba/GDN 状态槽位 | 168 | 86 |
| 高并发 Decode 吞吐 | ~560 tok/s (bs=12) | **~390 tok/s (bs=16)** |
| PyTorch vs SGLang 对齐校验 | — | **5/5 argmax + 32/32 token 完全一致** |

---

## 目录结构

```text
looped-Qwen3.8-27B/
├── loopus/                        # 训练与评测核心包
│   ├── fp8_linear.py              # 在线 FP8 块级反量化与 LoRA 包装层
│   ├── loopus_model.py            # LoopUSQwen35 核心（SelectiveGate、SFT、解析 RLVR、Seq-GRPO）
│   ├── prepare_data.py            # 零模板污染 4k/8k JSONL 数据打包器
│   ├── train_sft.py               # LoopUS 大微批次 4k->8k 课程 SFT 训练脚本
│   ├── train_rlvr.py              # 解析 STEM GRPO (RLVR) 训练脚本
│   └── eval_loopus.py             # PyTorch K=1..4 与 LoopCD 多选基准评测脚本
├── sglang_loopus/                 # SGLang 原生 LoopUS 推理插件
│   ├── qwen3_5_loopus.py          # LoopUSRuntime、虚拟层映射、192 个 BF16 LoRA Hook
│   ├── qwen3_5_loopus.patch       # 针对 sglang/srt/models/qwen3_5.py 的标准 git 补丁
│   └── verify_sglang_parity.py    # PyTorch vs SGLang 逐 token 精度对齐检验脚本
└── scripts/                       # 一键启动脚本
    ├── train_sft.sh               # 一键数据打包 + SFT 训练
    ├── train_rlvr.sh              # 一键解析 STEM RLVR 训练
    ├── apply_sglang_patch.sh      # 一键给本地 SGLang 打 LoopUS 补丁
    ├── prepare_virtual_model.py   # 0 MB 额外磁盘生成 K 轮虚拟模型目录
    ├── serve_sglang.sh            # 一键启动 SGLang 服务（支持自动从 HF / ModelScope 拉取适配器）
    └── chat_demo.py               # 零依赖 OpenAI 接口快速测试客户端
```

---

## 快速上手（一键推理与一键训练）

### 1. 一键启动 SGLang 原生 `K=3` 推理服务

先给本地 SGLang 安装一次 LoopUS 插件：
```bash
SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh
```

**方式 A：从 ModelScope 自动拉取权重并启动（国内推荐）**
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
ADAPTER_REPO=yhfgyyf/loop-Qwen3.8-27B-FP8 ADAPTER_HUB=modelscope \
LOOP_K=3 PORT=30028 \
bash scripts/serve_sglang.sh
```

**方式 B：从 HuggingFace 自动拉取权重并启动**
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
ADAPTER_REPO=yhfgyyf/loop-Qwen3.8-27B-FP8 \
LOOP_K=3 PORT=30028 \
bash scripts/serve_sglang.sh
```

**方式 C：指定本地权重路径启动**
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
CKPT_PATH=./outputs/loopus_sft/loopus_adapter.pt \
LOOP_K=3 PORT=30028 \
bash scripts/serve_sglang.sh
```

服务就绪后，一键对话验证：
```bash
python3 scripts/chat_demo.py --url http://127.0.0.1:30028 --thinking \
  --prompt "证明模 4 余 3 的素数有无穷多个。"
```

---

### 2. 一键训练（`4k → 8k` 课程）

安装训练依赖：
```bash
pip install -r requirements.txt
```

准备标准 OpenAI 格式 JSONL 数据（`{"messages": [...]}`，支持 `<think>...</think>`、`reasoning_content` 与多轮 `tool_calls`），直接运行：
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
INPUT_JSONL="/path/to/train_coding.jsonl /path/to/train_math.jsonl" \
OUTPUT_DIR=./outputs/loopus_sft \
bash scripts/train_sft.sh
```

> **显存适配提示**：默认面向 96 GB 单卡配置 `BS_4K=4 ACCUM_4K=2`（~69.7 GB）与 `BS_8K=2 ACCUM_8K=2`（~68.7 GB）。若在 48–80 GB 显存显卡上运行，覆盖环境变量即可：`BS_4K=2 ACCUM_4K=4 BS_8K=1 ACCUM_8K=4`。

*(可选)* **解析 STEM RLVR 训练**：
```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
INIT_CKPT=./outputs/loopus_sft/loopus_adapter.pt \
RLVR_JSONL=/path/to/mc_stem_train.jsonl \
REPLAY_4K_PT=./work/packed_data/train_4k.pt \
bash scripts/train_rlvr.sh
```

---

## 开源协议

本项目基于 [Apache-2.0](LICENSE) 协议开源。
