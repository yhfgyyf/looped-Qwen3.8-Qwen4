# looped-Qwen3.8-Qwen4

**面向 `Qwen3.8-27B-FP8`（64 层稠密混合架构）与 `Qwen4-35B-A3B-FP8`（40 层 MoE + 4-Stream mHC + 内存常驻 N-gram）的 LoopUS 循环潜空间推理后训练与 SGLang 原生推理加速框架**

[English](README.md) | [中文说明](README_zh.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF Qwen3.8](https://img.shields.io/badge/HuggingFace-loop--Qwen3.8--27B--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/loop-Qwen3.8-27B-FP8)
[![HF Qwen4](https://img.shields.io/badge/HuggingFace-loop--Qwen4--35B--A3B--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8)
[![MS Qwen3.8](https://img.shields.io/badge/ModelScope-loop--Qwen3.8--27B--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/loop-Qwen3.8-27B-FP8)
[![MS Qwen4](https://img.shields.io/badge/ModelScope-loop--Qwen4--35B--A3B--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/loop-Qwen4-35B-A3B-FP8)
[![HF Dataset v3](https://img.shields.io/badge/HF_Dataset-LatentCoT--v3-blue.svg)](https://huggingface.co/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3)
[![MS Dataset v3](https://img.shields.io/badge/ModelScope_Dataset-LatentCoT--v3-purple.svg)](https://modelscope.cn/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3)
[![SGLang](https://img.shields.io/badge/SGLang-Native_FP8_LoopUS-orange.svg)](sglang_loopus/)

`looped-Qwen3.8-Qwen4` 支持在 **单张 96 GB GPU** 上将预训练 FP8 模型后训练改造为 **循环深度潜空间推理模型（LoopUS）**，并原生接入 **SGLang** 享受 FP8 算子、每轮独立 KV/GDN 状态槽、Radix 前缀缓存与 CUDA Graph 满速推理：

- **`Qwen3.8-27B-FP8`**（64 层稠密混合架构，每组 3×GatedDeltaNet + 1×Full Attention）：核心循环段 `L24..39`（`42.98M` 可训练参数，适配器 ~164 MB），SGLang `K=3` 吞吐 **~390 tok/s**。
- **`Qwen4-35B-A3B-FP8`**（40 层 MoE 256 选 8 + 4-stream mHC + QSA/GatedDeltaNet + L1 PLE N-gram）：将 **20.48 GB PLE N-gram 表 100% 常驻主机 CPU 内存（GPU 显存占 0 MB）**，单卡 96 GB 训练峰值 `64–67 GB`（内置无损 Triton W8A16 分组 MoE + 分级 Flash/Flex QSA + 单遍融合 LMHead 算子），SGLang 推理权重 `36.80 GB`（解耦虚拟循环仅 `+1.14 GB`），开启零量化原生无损 MTP `NEXTN(3/4)` 后 `K=3` 吞吐达 **`1,668 tok/s`**（`G=8×8` 并发 / 峰值 **`2,198 tok/s`** / 单流 `bs=1` **`200 tok/s`**）。

### 预训练适配器权重与训练数据集下载

| 资源名称 | 说明 | 体积 | HuggingFace | ModelScope（魔搭） |
|---|---|---:|---|---|
| `loop-Qwen3.8-27B-FP8` | 64L 稠密混合适配器（核心 `L24..39`） | 164 MB | [yhfgyyf/loop-Qwen3.8-27B-FP8](https://huggingface.co/yhfgyyf/loop-Qwen3.8-27B-FP8) | [yhfgyyf/loop-Qwen3.8-27B-FP8](https://modelscope.cn/models/yhfgyyf/loop-Qwen3.8-27B-FP8) |
| `loop-Qwen4-35B-A3B-FP8` | 40L MoE + mHC + CPU N-gram 适配器（核心 `L12..27`） | 126 MB | [yhfgyyf/loop-Qwen4-35B-A3B-FP8](https://huggingface.co/yhfgyyf/loop-Qwen4-35B-A3B-FP8) | [yhfgyyf/loop-Qwen4-35B-A3B-FP8](https://modelscope.cn/models/yhfgyyf/loop-Qwen4-35B-A3B-FP8) |
| **`loop-Qwen4-35B-A3B-LatentCoT-v3`** | **1,608 条 100% 实测精简思维链样本 + 1,005 组跨长度自蒸馏对** | 13.1 MB | [yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3](https://huggingface.co/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3) | [yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3](https://modelscope.cn/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3) |

---

## LoopUS-v3 重磅更新：零遗忘解耦架构与高密度潜空间思维链数据集

为彻底消除 v1/v2 中离策略 SFT 带来的底座掉点，并让循环深度真正承担起显式思维链的压缩工作（实现 **更少思考 Token + 更高准确率**），LoopUS-v3 为 `Qwen4-35B-A3B-FP8` 引入三大联动升级：

1. **零遗忘解耦循环架构（`share_lora_k1=False`）**：
   - 第 1 轮 `K=1` 完全运行在 **100% 原版冻结基座权重** 上（`max|K1 - Base| = 0.000000`，零灾难性遗忘，训练峰值显存再降 ~10 GB）。
   - Loop-Only BF16 Core LoRA（`r=32, alpha=64`, `15.34M`）+ MoE Router LoRA（`r=16, alpha=16`, `0.59M`）+ 唤醒式门控（`in_gate=-0.5`, `out_gate=-1.0`）**仅在 `k >= 2` 激活**。
   - SGLang 原生运行时（`sglang_loopus/qwen4_exp_loopus.py`）仅为虚拟循环层拷贝一份 16 层核心 BF16 权重（**仅增 `1.144 GB` 显存**），32 GB FP8 路由专家指针零拷贝共享，PyTorch Top-1 100% 对齐且全量捕获 CUDA Graph。
2. **100% 实测可执行高密度数据集（`loop-Qwen4-35B-A3B-LatentCoT-v3`）**：
   - 结合原版 `Qwen4-35B-A3B-FP8` **自适应 Best-of-N（`N=4..8`）最短实测正确轨迹**（`1,564` 条，平均压缩比 `0.762x`）与难题 **密度感知投影 MCMC（`arXiv:2610.02140`）**（`44` 条零回声难题，Base NLL 从 `1.0924` 降至 `0.2645`）。
   - **100.0% 真实执行验证**（`0` 条 `ast_ok`、`0` 题基准泄漏、`0` 循环、`0` 提示回声，全库 Base NLL 低至 **`0.1859`**），内含 **`1,005` 组跨长度潜空间思维链自蒸馏对**（`compact_think` 均值 `868` tok vs `long_think` 均值 `2,607` tok，中位压缩比 `0.339x`）。
   - 已公开托管于 [ModelScope（中文 Dataset Card）](https://modelscope.cn/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3) 与 [HuggingFace（English Dataset Card）](https://huggingface.co/datasets/yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3)。
3. **Stage 2A 解耦冷启动 + Stage 2B 长度感知在线 RLTT-GRPO v2 实测结果**：
   - **Stage 2A**（`loopus_qwen4/train_v3_latent.py`，`step140`）：仅基于本 `1,608` 条 v3 数据集执行解耦 SFT + 跨长度自蒸馏。
   - **Stage 2B RLTT-GRPO v2（100 题在线试跑）**（`loopus_qwen4/rltt_rollout.py` + `loopus_qwen4/train_v3_rltt_grpo.py`）：2 轮在线迭代 × 50 道未见可验证题（`G=8`），采用 **Dr.GRPO 轨迹级正负 1:1 平衡归一化**、**Stage 2A 信任域 KL + 简单 token 基座 KL 双锚定**、难 token 深度增量引导及轻量跨长度自蒸馏回放。
   - 在完全相同的 60 题分层难集（`20` BigCodeBench-Hard + `20` LiveCodeBench v6 Med/Hard + `20` BeyondAIME）+ 160 题 Zero-Think MC Probe C（`Base 33 → Stage 2A K3 33 → RL100 v2 K3 35/160 [21.88%]`）上实测：

| 思考预算 | `Base_K1`（平均思考 tok） | `Stage 2A K=2 / K=3`（平均思考 tok） | **`Stage 2B RL100 v2 K=2 / K=3`**（平均思考 tok / 共享比） | `Stage 2B RL500 ep=1 K=2 / K=3`（平均思考 tok / 共享比） |
|---|---|---|---|---|
| `2,048` | `17/60 (28.3%)` (`1,632`) | `14` / **`21/60 (35.0%)`** (`1,542` / `1,631`) | `20/60 (33.3%)` / `17/60` (**`1,496`** / `1,501`, `K3 0.863x`, 0 循环) | **`21/60 (35.0%)`** / `18/60` (`1,574` / `1,533`, `K2 0.929x`, 0 循环) |
| **`8,192`** | `22/60 (36.7%)` (`5,106`) | `26` / `29/60 (48.3%)` (`4,823` / `4,497`) | **`30/60 (50.0%, +13.3%!)`** / `26/60` (**`4,493`**, `K2 0.765x`, `LCB 13/20`) | `27` / **`28/60 (46.7%)`** (`4,623` / `4,608`, **`K3 0.553x [-44.7% tok]`**, `LCB 11/20`) |
| **`32,768`（自然）** | `30/60 (50.0%)` (`11,712`) | `31` / `29/60 (48.3%)` (`10,970` / `11,311`) | `27` / **`31/60 (51.7%!)`** (**`11,059`**, **`K3 0.838x`**, **`BCB 10/20`**) | `26` / `30/60 (50.0%)` (`12,895` / `11,941`, **`LCB 12/20`**, `BA 10/20`*) |

   *\*长程扩展诊断：500 题（162 步）进一步拉升了 LCB 竞赛编程（32k `12/20`、8k `11/20`）与 8k 压缩比（共享 `0.553x`），但 Iter 3–5 在 `kl_s2a=0.03` 下出现策略过漂移（`kl_s2a 0.0008 → 0.0110`、`BeyondAIME 12 → 10/20`、Probe C K3 `35 → 32/160`）。超过 200 题的长程在线 RL 建议收紧 `kl_s2a_coef`、降低 LR 并仅在高通过率题组启用长度压缩奖励。*

4. **无损 P0–P6 训练算子与 SGLang MTP 推理全栈加速（端到端提速 `3.1×–3.7×`）**：
   - **`loopus_qwen4/fast_kernels.py`（默认自动启用，可设 `QWEN4_FAST_KERNELS=0` 关闭）**：
     - **P0**：零同步融合 Triton W8A16 Block128 分组 MoE（`FP8MoE` 提速 **`21.9×`**，0 次 CPU-GPU 同步、0 字节 BF16 专家显存物化、无原子加比特级确定性）。
     - **P2–P4**：分级无损 QSA（`T<=2048` 直连 Flash/CuDNN 因果 SDPA `7.54×` + `T>2048` GPU `BlockMask` SM120 安全 `FlexAttention`）、`fla` Triton `causal_conv1d` + 精确 Sigmoid Triton `RMSNormGated` + 单遍 Triton `RMSNorm`、单遍融合分块 `lm_head` RLTT-PG 损失（`3.94×`，消除 FP32 `[C, 248320]` 显存分配）。
     - **P1 & P5**：合并 `RefLogP-cur/S2A`（`<0.5 ms` GPU 适配器原地切换）+ 主机 Pinned RAM `(h0, h1)` 缓存与异步 CUDA Copy Stream H2D 预取（每条轨迹跳过 28 个冻结层）+ QSA 优先显存受限选择性重计算（96 GB 单卡峰值稳在 `~64–67 GB`）。
   - **P6 零量化无损 SGLang `K=3` + 原生 MTP `NEXTN(3/4)`**：已同步更新官方上游 SGLang（`4852556f65`）完整补丁 [qwen4_exp_loopus.patch](sglang_loopus/qwen4_exp_loopus.patch)，含 MTP Draft 模型 `loop_config=None` 兼容修复（`K=3` 吞吐 `1,668 tok/s` / 峰值 `2,198 tok/s` / `bs=1` `200 tok/s`），并配合 LPT 最长任务优先调度与解耦异步 CPU 沙盒验真。
   - **`nsys` 硬件画像与严格无损对齐实测（1× RTX PRO 6000 Blackwell 96 GB）**：

| 负载场景 | 优化前 | 优化后 (P0–P6) | 提速倍率 | GPU 硬件利用率（前 → 后） | 数值无损对齐验证 |
|---|---:|---:|---:|---|---|
| RLTT 训练单步 (`T=1,845`, p50) | `4,409.9 ms` | **`369.5 ms`** | **`11.94×`** | `45.1% → 76.0%`（峰值 `90.2%`） | `VAL4 K3 NLL`：`0.20415` vs `0.20415` |
| RLTT 训练单步 (`T=3,413`, 均值) | `5,158.4 ms` | **`841.7 ms`** | **`6.13×`** | `58.2% → 95.2%`（峰值 `97.9%`） | `max\|ΔNLL\| = 0.00018`（`0.00e+00` 确定性） |
| RLTT 训练单步 (`T=8,077`, 长序列) | `8,609.1 ms` | **`2,687.9 ms`** | **`3.20×`** | `70.2% → 98.1%`（峰值 `99.1%`） | `VAL16 max\|ΔNLL\| = 0.00069` |
| SGLang `K=3` 零量化采样 | `~625 tok/s` | **`1,668 tok/s`** | **`2.67×`** | 原生 BF16 KV + FP32 SSM + MTP `NEXTN(3/4)` | 100% 无损投机采样校验 |
| 100 题 RLTT 整轮 (`G=8, ep=1`) | `~150–175 min` | **`~46.8 min`**（更新 `13–22m`） | **`3.1×–3.7×`** | `cudaStreamSynchronize` `5,181 → 181 ms` | 合并 `RefLogP` 比特级一致（`0.00e+00`） |

---

## 循环架构与训练配方

```text
输入 Token
     │
     ▼
┌───────────────────────────────────────────────────────────┐
│  冻结编码段（仅跑 1 次 -> 锚点 h0）                         │
│  • Qwen3.8-27B : Layers 0..23  (FP8)                      │
│  • Qwen4-35B   : Layers 0..11  (FP8 MoE + L1 CPU N-gram)  │
└────────────┬──────────────────────────────────────────────┘
             │ h0
             ▼
┌───────────────────────────────────────────────────────────┐
│  循环核心段（16 层，跨轮共享 Core LoRA r=16, alpha=32）      │
│  • Qwen3.8-27B : Layers 24..39  (隐藏维 = 5120)            │
│  • Qwen4-35B   : Layers 12..27  (4-stream mHC = 8192)     │
│                                                           │
│  k = 1 :  h1 = Core(h0 + step_embed[0])                   │
│  k >= 2:  g_in  = in_gate(h0, h_{k-1})                    │
│           h_in  = h0 + g_in * (h_{k-1} - h0) + step[k-1]  │
│           u_k   = Core(h_in)                              │
│           g_out = out_gate(h_{k-1}, u_k)                  │
│           h_k   = h_{k-1} + g_out * (u_k - h_{k-1})       │
└────────────┬──────────────────────────────────────────────┘
             │ h_K  (推理期可动态切换 K = 1, 2, 3, 4)
             ▼
┌───────────────────────────────────────────────────────────┐
│  冻结解码段 -> LM Head                                     │
│  • Qwen3.8-27B : Layers 40..63                            │
│  • Qwen4-35B   : Layers 28..39 -> hyper_connection_mixer  │
└───────────────────────────────────────────────────────────┘
```

- **跨轮共享核心 LoRA（`share_lora_k1=True`）**：确保 `K=1 → 2 → 3 → 4` 严格剥离“纯 SFT 收益（`K1 - Base`）”与“纯循环深度收益（`K3 - K1`）”。
- **难 Token 聚焦 + 递进深度 Margin**：对 `K=1` 损失最高的 Top-25% 难 token 施加 `4×` 权重，并加入单调深度约束 $\text{ReLU}(\ell_k - \text{sg}(\ell_{k-1}) + m)$。
- **均匀基座 KL 锚定**：$\text{KL}(p_{\text{ref}} \| p_{k=1})$ 受控（`kl_coef=0.08`），防止风格漂移。
- **Qwen4 内存常驻 N-gram + 向量化 QSA**：20.48 GB PLE N-gram 表以 `uint8`（`float8_e4m3fn` 位视图）常驻 CPU 内存，单步仅拷贝 ~8 MB 查表切片上卡；FP8 MoE 专家采用 FP32 确定性累加，QSA 索引器完全向量化提速 `13.7×`。

---

## 跨模型消融实测对比：`Qwen3.8-27B-FP8` vs `Qwen4-35B-A3B-FP8`

两个模型使用完全一致的 LoopUS SFT 训练配方（`4k → 8k`，80 步 / 2.62M tokens），并在全部 **6 项基准（共 1,988 题）** 上完成严格配对三组消融：
- **`Base`**：原版冻结 FP8 模型（`K=1`，无适配器）。
- **`K1`（仅 SFT）**：加载训练好的 LoopUS 权重但关闭循环（`K=1`）——衡量 **纯 SFT / LoRA 效应（`K1 - Base`）**。
- **`Loop K3`**：加载完全相同权重并开启 3 轮循环（`K=3`）——衡量 **纯 Loop 循环效应（`K3 - K1`）**。

### 1. 六项基准对比总表（答对题数与百分比）

| 评测基准（题数） | Qwen3.8-27B `Base` | Qwen3.8-27B `K1`（仅 SFT） | Qwen3.8-27B `Loop K3` | Qwen4-35B-A3B `Base` | Qwen4-35B-A3B `K1`（仅 SFT） | Qwen4-35B-A3B `Loop K3` |
|---|---:|---:|---:|---:|---:|---:|
| **BigCodeBench-Hard** (148) | 38 (`25.68%`) | 39 (`26.35%`) | **40 (`27.03%`)** | 36 (`24.32%`) | 33 (`22.30%`) | **39 (`26.35%`)** |
| **LiveCodeBench v6 All** (175, non-think) | **77 (`44.00%`)** | 69 (`39.43%`) | 73 (`41.71%`) | **69 (`39.43%`)** | 64 (`36.57%`) | 63 (`36.00%`) |
| └ LCB-v6 Hard (80, non-think) | 10 (`12.50%`) | 9 (`11.25%`) | **12 (`15.00%`)** | **5 (`6.25%`)** | 4 (`5.00%`) | **5 (`6.25%`)** |
| **LCB-v6 Medium** (52, `think=T`, 4k) | **22 (`42.31%`)** | 21 (`40.38%`) | **22 (`42.31%`)** | 22 (`42.31%`) | 22 (`42.31%`) | **23 (`44.23%`)** |
| **BeyondAIME** (100, `think=T`, 4k) | 12 (`12.00%`) | 15 (`15.00%`) | **16 (`16.00%`)** | **23 (`23.00%`)** | 14 (`14.00%`) | 15 (`15.00%`) |
| **生成类 4 项小计** (475) | 149 (`31.37%`) | 144 (`30.32%`) | **151 (`31.79%`)** | **150 (`31.58%`)** | 133 (`28.00%`) | 140 (`29.47%`) |
| **HLE-Text-MC** (513, 100% OOD) | **64 (`12.48%`)** | 63 (`12.28%`) | 63 (`12.28%`) | **70 (`13.65%`)** | 58 (`11.31%`) | 60 (`11.70%`) *(K4: 66 / 12.87%)* |
| **SuperGPQA-Hard** (1,000, Held-Out) | 231 (`23.10%`) | **237 (`23.70%`)** | 236 (`23.60%`) | 236 (`23.60%`) | **260 (`26.00%`)** | 259 (`25.90%`) *(K2: 265 / 26.50%)* |
| **科学多选 2 项小计** (1,513) | 295 (`19.50%`) | **300 (`19.83%`)** | 299 (`19.76%`) | 306 (`20.22%`) | 318 (`21.02%`) | **319 (`21.08%`)** *(K4: 323 / 21.35%)* |
| **全部 6 项总计** (1,988) | 444 (`22.33%`) | 444 (`22.33%`) | **450 (`22.64%`)** | 456 (`22.94%`) | 451 (`22.69%`) | **459 (`23.09%`)** |

### 2. SFT 效应 vs Loop 效应拆解与核心发现

| 汇总维度 | 拆解项 | `Qwen3.8-27B-FP8` | `Qwen4-35B-A3B-FP8` |
|---|---|---:|---:|
| **生成类总计 (475 题)** | 纯 SFT (`K1 - Base`) | `-1.05%` (`-5` 题) | `-3.58%` (`-17` 题) |
| | **纯 Loop (`K3 - K1`)** | **`+1.47%` (`+7` 题，4/4 全正)** | **`+1.47%` (`+7` 题，BCB `+4.05%`)** |
| **科学多选总计 (1,513 题)** | 纯 SFT (`K1 - Base`) | `+0.33%` (`Δlp +0.29`) | **`+0.79%` (`SuperGPQA +2.40%, Δlp +0.98`)** |
| | **纯 Loop (`K3 / K4 - K1`)** | `-0.07%` (`K2 +0.26%`, `Δlp +0.024`) | **`+0.07% / +0.33%` (`Δlp +0.49`)** |
| **全部 6 项总计 (1,988 题)** | **净增益 (`Loop K3 - Base`)** | **`+0.30%` (`+6` 题)** | **`+0.15%` (`+3` 题)** |

- **生成式代码与推理任务上，Loop 跨架构稳定正向且幅度高度一致**：在 475 道生成题上，纯 SFT（`K1 - Base`）在两个模型上均为负向（`-1.05%` 与 `-3.58%`），而 **纯 Loop（`K3 - K1`）在稠密 27B 与稀疏 35B-A3B MoE 上均带来完全一致的 `+1.47%`（+7 题）净提升**，其中 `Qwen4` 在 `BigCodeBench-Hard` 上纯 Loop 拉升达 **`+4.05%`**（超越原版 `+2.03%`），`Qwen3.8` 在 `LCB-v6 Hard` 上纯 Loop 拉升达 **`+3.75%`**。
- **Qwen4 BeyondAIME 纯 SFT 掉点原因**：`Qwen4-35B-A3B` 底座本身已具很强的 RL 数学推理能力（原版 `23%` 远超 Qwen3.8 的 `12%`），离策略 SFT 拉长了思维链导致 4k 预算截断率从 `76%` 升至 `84%`；即便在此逆风下，开启 Loop 仍较 `K1` 提升 `+1.00%`。
- **Qwen4 科学直答深度校准更强**：在 1,513 题科学直答上，Qwen4 纯 Loop 带来 **`Δlp = +0.49`**（约为 Qwen3.8 的 20 倍），且零样本深度外推 `K=4` 将 100% OOD 的 `HLE-513` 较 `K1` 拉升 **`+1.56%`**，科学直答总分达 **`21.35%`（`+1.12%` vs Base）**。

### 3. SGLang 原生推理性能实测（1× RTX PRO 6000 Blackwell 96 GB）

| 指标 | `Qwen3.8-27B-FP8` (`Base` / `Loop K=3`) | `Qwen4-35B-A3B-FP8` (`Base` / `SFT K=1` / `Loop K=3`) |
|---|---:|---:|
| GPU 权重显存占用 | `28.47 GB` / `39.97 GB` | **`36.64 GB` / `36.80 GB` / `36.80 GB`** |
| 主机内存占用（PLE N-gram） | `0 GB` | **`20.48 GB`（pinned host RAM）** |
| KV Cache 容量 (BF16) | `443,934` / `230,600` tok | `1,157,184` / `1,151,936` / `640,512` tok |
| 高并发推理吞吐 | `~560` / **`~390 tok/s`** | `1,073` / `1,117` / `636 tok/s`（**开启 MTP `NEXTN(3/4)` 后 `K=3` 达 `1,668 tok/s`**） |

---

## 目录结构

```text
looped-Qwen3.8-Qwen4/
├── loopus/                                # Qwen3.5 / Qwen3.8-27B-FP8 训练与评测核心包
│   ├── fp8_linear.py                      # 在线块级 FP8 反量化与 LoRA 包装层
│   ├── loopus_model.py                    # LoopUSQwen35 核心（SelectiveGate、SFT、解析 RLVR）
│   ├── prepare_data.py                    # 零模板污染 4k/8k JSONL 数据打包器
│   ├── train_sft.py                       # 4k->8k 课程 SFT 训练脚本
│   ├── train_rlvr.py                      # 可选解析 STEM GRPO (RLVR) 训练脚本
│   └── eval_loopus.py                     # PyTorch K=1..4 与 LoopCD 多选基准评测脚本
├── loopus_qwen4/                          # Qwen4-35B-A3B-FP8（CPU N-gram + FP8 MoE）核心包
│   ├── fast_kernels.py                    # 无损 P0-P4 GPU 算子（Triton W8A16 分组 MoE、分级 QSA、GDN/RMSNorm、单遍 LMHead）
│   ├── fp8_cpu_ngram.py                   # 20 GB CPU N-gram + FP8 MoE 加载器（默认自动注入 fast_kernels）
│   ├── loopus_model.py                    # LoopUSQwen4（v1/v3 解耦、合并 RefLogP、Pinned (h0,h1) 缓存、选择性重计算、RLTT-GRPO）
│   ├── prepare_data.py                    # Qwen4 原生模板 4k/8k JSONL 数据打包器（v1）
│   ├── prepare_v3_data.py                 # LoopUS-v3 HF/ModelScope 数据加载与 4k/8k/16k + 自蒸馏对打包器
│   ├── train_sft.py                       # 4k->8k LoopUS v1 SFT 训练脚本（单卡 64 GB 峰值）
│   ├── train_v3_latent.py                 # LoopUS-v3 Stage 2A 解耦潜空间 SFT + 跨长度自蒸馏训练脚本
│   ├── rltt_rollout.py                    # Stage 2B 零量化 SGLang K=3 (MTP NEXTN) + LPT + 解耦异步沙盒验真脚本
│   ├── train_v3_rltt_grpo.py              # Stage 2B 无损 P0-P5 正负平衡 Dr.GRPO + Stage 2A KL 在线 RL 训练脚本
│   └── eval_loopus.py                     # PyTorch Base & K=1..4 多选评测脚本
├── sglang_loopus/                         # SGLang 原生 LoopUS 推理插件
│   ├── SGLANG_BASE_COMMIT.txt             # 已验证的官方 SGLang 基线提交（Qwen4: 4852556f65，Qwen3.8: d5101d1719）
│   ├── qwen3_5_loopus.py                  # Qwen3.5/3.8 SGLang 运行时（BF16 LoRA Hook + 门控）
│   ├── qwen3_5_loopus.patch               # SGLang qwen3_5.py 最小侵入补丁
│   ├── qwen4_exp_loopus.py                # Qwen4-Exp SGLang 运行时（支持 v1 共享融合与 v3 1.14 GB 解耦虚拟循环层）
│   ├── qwen4_exp_loopus.patch             # 官方上游 SGLang (4852556f65) 完整补丁：loop_config + v1/v3 LoopUS + MTP NEXTN + </think>
│   ├── apply_qwen4_sglang_patch.py        # 幂等 Qwen4-Exp 安装器（兼容官方上游 SGLang 与预循环分支）
│   └── verify_sglang_parity.py            # PyTorch vs SGLang 逐 token 对齐校验脚本
└── scripts/                               # 一键训练与推理启动脚本
    ├── apply_sglang_patch.sh              # 一键给本地 SGLang 安装 Qwen3.8 + Qwen4 插件
    ├── prepare_virtual_model.py           # 0 MB 虚拟 K 轮目录生成器（Qwen3.8）
    ├── prepare_qwen4_virtual_model.py     # 0 MB 虚拟 K 轮 + CPU N-gram 目录生成器（Qwen4）
    ├── train_sft.sh                       # 一键启动 Qwen3.8-27B SFT 训练
    ├── train_rlvr.sh                      # 一键启动 Qwen3.8-27B STEM RLVR 训练
    ├── train_qwen4_sft.sh                 # 一键启动 Qwen4-35B-A3B v1 SFT 训练
    ├── train_qwen4_v3.sh                  # 一键启动 Qwen4-35B-A3B LoopUS-v3 Stage 2A 训练（自动拉取数据集）
    ├── train_qwen4_v3_rltt.sh             # 一键启动 Qwen4-35B-A3B LoopUS-v3 Stage 2B 在线 RLTT-GRPO 训练
    ├── serve_sglang.sh                    # 一键启动 Qwen3.8-27B SGLang K 轮服务
    ├── serve_sglang_qwen4.sh              # 一键启动 Qwen4-35B-A3B SGLang K 轮服务
    └── chat_demo.py                       # OpenAI 兼容接口对话测试脚本
```

---

## 快速开始

### 1. 安装依赖并打 SGLang 补丁

```bash
git clone https://github.com/yhfgyyf/looped-Qwen3.8-Qwen4.git
cd looped-Qwen3.8-Qwen4
pip install -r requirements.txt

# 一键为本地 SGLang 同时安装 Qwen3.8-27B 与 Qwen4-35B-A3B 的原生 LoopUS 插件
SGLANG_DIR=/path/to/sglang bash scripts/apply_sglang_patch.sh
```

### 2. 一键启动 SGLang 推理服务（支持自动下载官方权重）

#### 方案 A：启动 `Qwen4-35B-A3B-FP8`（`K=3`，CPU N-gram + 原生无损 MTP `NEXTN(3/4)`）

```bash
# 从 ModelScope 自动下载（如需 HuggingFace 可省略 ADAPTER_HUB=modelscope；设 ENABLE_MTP=0 可关闭 MTP）
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
ADAPTER_REPO=yhfgyyf/loop-Qwen4-35B-A3B-FP8 ADAPTER_HUB=modelscope \
LOOP_K=3 ENABLE_MTP=1 PORT=30029 \
bash scripts/serve_sglang_qwen4.sh
```

#### 方案 B：启动 `Qwen3.8-27B-FP8`（`K=3`）

```bash
# 从 ModelScope 自动下载（如需 HuggingFace 可省略 ADAPTER_HUB=modelscope）
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
ADAPTER_REPO=yhfgyyf/loop-Qwen3.8-27B-FP8 ADAPTER_HUB=modelscope \
LOOP_K=3 PORT=30028 \
bash scripts/serve_sglang.sh
```

#### 对话接口测试

```bash
python3 scripts/chat_demo.py --url http://127.0.0.1:30029 --thinking \
  --prompt "证明模 4 余 3 的素数有无穷多个。"
```

### 3. 单卡 96 GB 一键训练

#### 训练 `Qwen4-35B-A3B-FP8` LoopUS-v3 Stage 2A（零遗忘解耦 `share_lora_k1=False` + 跨长度自蒸馏，峰值显存 ~77.6 GB）

```bash
# 从 ModelScope 自动下载并打包 yhfgyyf/loop-Qwen4-35B-A3B-LatentCoT-v3（如需 HuggingFace 可省略 DATASET_HUB）
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
DATASET_HUB=modelscope \
bash scripts/train_qwen4_v3.sh
```

#### 训练 `Qwen4-35B-A3B-FP8` LoopUS-v3 Stage 2B（无损 P0–P6 在线 RLTT-GRPO v2，峰值显存 ~67 GB，每 100 题 ~47 分钟）

```bash
# 默认自动启用 Triton/Flash/Flex 无损算子（设 QWEN4_FAST_KERNELS=0 可退回基线对比）
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
S2A_CKPT=./outputs/qwen4_35b_loopus_v3_stage2a/loopus_adapter.pt \
PROMPTS_JSONL=/path/to/verifiable_prompts.jsonl \
NUM_ITERS=2 EPOCHS=1 \
bash scripts/train_qwen4_v3_rltt.sh
```

#### 训练 `Qwen4-35B-A3B-FP8` LoopUS v1（共享核心 LoRA，峰值显存 ~64 GB，~745 tok/s）

```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 \
INPUT_JSONL="/path/to/your_sft_data.jsonl" \
bash scripts/train_qwen4_sft.sh
```

#### 训练 `Qwen3.8-27B-FP8`（峰值显存 ~70 GB，~580 tok/s）

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-FP8 \
INPUT_JSONL="/path/to/your_sft_data.jsonl" \
bash scripts/train_sft.sh
```

---

## 开源协议

Apache-2.0，详见 [LICENSE](LICENSE)。
