---
title: "跨芯片做强化学习：如何让 NVIDIA GPU 与 Atlas 950 上的 DeepSeek-V4.1-Flash 训推结果逐位一致？"
summary: "在 DeepSeek-V4.1-Flash-1017 检查点上，我们在 NVIDIA GPU（vLLM）rollout 与 Atlas 950 纯 PyTorch 全 40 层 GRPO LoRA 训练前向之间实现了 FP32 对数概率逐位一致（0 bit diff，ratio = 1.0）。"
date: 2026-12-15
author: "Rong Liu (Huawei), XiaoXin Wang (Huawei), YongQiang Ma (Huawei), Ao Shen (vLLM Team)"
tags: ["强化学习", "DeepSeek", "异构硬件"]
cover: "images/zero-mismatch-gpu-atlas950-deepseek-v41.png"
coverAlt: "NVIDIA GPU 与 Atlas 950 跨芯片 DeepSeek-V4.1-Flash 训推逐位一致封面图"
featured: false
draft: true
---

*中文译稿｜原作者：Rong Liu (Huawei), XiaoXin Wang (Huawei), YongQiang Ma (Huawei), and Ao Shen (vLLM Team)｜英文原文：[Zero Mismatch Across NVIDIA GPUs and Atlas 950 on DeepSeek-V4.1-Flash](https://vllm.ai/blog/2026-12-15-zero-mismatch-gpu-atlas950-deepseek-v41)（发布日期：2026-12-15）*

在 [Zero Mismatch, Simple Async RL](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl) 一文中，REINFORCE Zero 的作者指出，强化学习（RL）中 rollout 样本生成与训练侧之间的差异可以拆成两类：一类是**权重滞后**，在常规重要性采样下偏移比较平滑、容易处理；另一类是**内核差异**，即便两端权重完全相同，也会造成突发的数值偏离。消除内核差异、让 rollout 与训练前向的结果逐位一致（`0 bit diff`）之后，团队已经在 NVIDIA GPU 和 AMD MI355X 各自的单厂商技术栈上跑通了简单、稳定的强化学习。

如果把同一个 RL 闭环里的 rollout 和训练拆到**两家不同厂商的芯片**上，情况又会怎样？

本文在 **`DeepSeek-V4.1-Flash-1017`** 检查点上，将训推结果逐位一致扩展到了跨芯片厂商场景：rollout 运行在 `4× NVIDIA GPU` 的 **`vLLM 0.31.0`** 上，全 40 层 GRPO LoRA 训练则跑在 `8× Atlas 950` NPU 上的**独立纯 PyTorch（`torch 2.10.0+cpu` + `torch_npu 2.10.0.post7`）训练器**中。

> **测量范围（逐位一致保证的边界）**
>
> 我们在 **NVIDIA GPU 的 `vLLM 0.31.0` rollout 引擎**与 **Atlas 950 独立纯 PyTorch GRPO 训练器的全 40 层前向**之间，直接校验了采样 token 原始模型对数概率的 **IEEE-754 FP32 逐位一致**。每一步执行 `optimizer.step()` 之前，所有采样 token 均满足 `train_new_lp == rollout_lp` 的逐位相等（`train_vs_rollout_bit_diffs = 0`，更新前原始策略比值精确为 `ratio == 1.0`，`clip_frac = 0.0`）。反向梯度覆盖**全部 40 个 Transformer 层（`layers 0..39`，共 160 组 LoRA）**，通过在每张 NPU 上按逆序（`head → Layer 39 → … → Layer 0`）逐层重算原生 BF16 雅可比获得。

**核心结论（TL;DR）**

- **跨 NVIDIA GPU 与 Atlas 950 的打包 FP4/FP8 规范算子。** 保持 `DeepSeek-V4.1-Flash-1017` 的 FP4-E2M1 路由专家、FP8-E4M3FN 稠密层权重、`UE8M0` 缩放因子以及 POSIX `mmap` Engram 表的打包存储不变，全部 **20 / 20** 个规范算子的 SHA-256 摘要（Gate 1）、全部 **40 / 40** 层隐状态的 16 位十六进制 SHA-256 前缀，以及全词表 FP32 logits 和对数概率的完整 SHA-256 摘要（Gate 2），在 `4× NVIDIA GPU` 与 `8× Atlas 950` 上全部匹配，且两侧集群各自的预填充（prefill）与解码（decode）对比均为 **0** 差异。
- **跨在线权重更新的纯 PyTorch 全 40 层 GRPO 对齐（Gate 3，`B = 16`，`max_new_tokens = 2,048`）。** 在 GSM8K 上连续跑完两个同步 GRPO 训练步（共 **3,466 个已验证回复 token**，实际回复长度 44–166 tokens），Atlas 950 独立纯 PyTorch 训练器的 40 层前向与 GPU `vLLM` rollout 在 **3,466 / 3,466 个 token 上实现了 0 个 FP32 对数概率差异**（`logp_max_abs_diff = 0.0`、`rollout_probs_diff_max = 0.0`、`train_pre_update_ratio_max_abs_err = 0.0`、Schulman `ppo_kl = 0.0`）。其中 Step 1 的 **1,926 个 token** 是在同步更新后的全 40 层 LoRA 权重（`160` 组、`9.90 MB`，`943da167… → 694b2b3d… → f0dea2df…`）之后生成的，且两步中全部 **40 / 40** 层都获得了非零梯度。
- **单遍前向与低显存占用的全 40 层反向。** 纯 PyTorch 训练器直接执行一遍 40 层前向即可算出训练对数概率；配合主机内存保存逐层激活检查点和逐层逆序重算，全 40 层 LoRA 训练可以放进单台 `8× Atlas 950` 节点运行。
- **代码与校验产物。** 全部打包 FP4/FP8 规范算子、树外 `vLLM` GPU rollout 插件、Atlas 950 独立纯 PyTorch 全 40 层 GRPO 训练器、CPU 单元测试以及经 SHA-256 审计的一致性清单，均已公开在 [vllm-project/zero-mismatch-rl#15](https://github.com/vllm-project/zero-mismatch-rl/pull/15)（提交 `ce82da94`）。

---

## 1. 为什么跨芯片会破坏训推逐位一致？

在异构后训练部署中（例如用 NVIDIA GPU 承担自回归 rollout，用 Atlas 950 NPU 承担 RL 训练），即便采用零权重滞后的同步 RL，跨指令集架构的数值漂移依然会出现。

即使只在单一芯片厂商内部，想把 `logp diff` 做到 `0`，就已经要消除批大小变化、预填充与解码内核分叉以及不确定并行归约带来的影响。一旦跨越 CUDA / PTX / NVIDIA Tensor Core（BF16/FP8/INT8）与 CANN / BiSheng / 达芬奇 Cube 和 Vector 核心，还会额外引入五类分歧来源：

1. **矩阵乘法的 `K` 维分块与累加顺序。** NVIDIA Tensor Core 与达芬奇 Cube 单元对 `K` 维归约的分块方式不同，中间浮点累加次序并不一致。
2. **厂商各自的特殊函数单元（SFU）与超越函数实现。** `exp`、`log`、`rsqrt`、`sqrt`、`div`、`sigmoid` 等运算在 CUDA 和 CANN 里的硬件查找表或数学库实现并非逐位一致；每一层的微小差异会在深层量化 MoE 和 20 步 Sinkhorn 迭代中逐步放大。
3. **隐式 FMA 融合。** 编译器生成融合乘加（FMA），还是拆分为独立舍入的先乘后加，跨工具链时会产生逐位分歧。
4. **预填充/解码与变长批处理路径分叉。** 注意力、稀疏索引和 MoE 分发内核通常会随序列长度或批大小变化改变归约顺序。
5. **与硬件绑定的量化权重重排。** 不同推理栈会把 FP8 和 FP4 权重重排为各厂商专属布局，并执行依赖后端的在线激活量化。

`DeepSeek-V4.1-Flash-1017` 在不同结构的网络层上同时触发了上述五类问题：40 层骨干网络（`hidden_size = 5,120`）、每层 384 个 FP4-E2M1 路由专家（`top-6`、`sqrtsoftplus` 门控、`swiglu_limit = 10.0`）、带 `UE8M0` 缩放因子的 FP8-E4M3FN 稠密注意力与共享专家、超连接（Hyper-Connections，`hc_mult = 4`，20 轮 Sinkhorn 迭代）、三种 KV 压缩模式（第 0–1 层 `compress_ratio = 0` 纯滑窗，第 2–19 层 `compress_ratio = 2`，第 20–39 层 `compress_ratio = 1`）、两级稀疏注意力索引（`index_topk = 512`、`candidate_source_layer_id = 20`，共 8 个 `index_source` 层），以及位于第 1 层和第 14 层的片外 HBM Engram N-gram 嵌入表。

---

## 2. 统一的运算规则与跨芯片 RL 闭环

为了消除 NVIDIA GPU rollout（`vLLM 0.31.0`）与 Atlas 950 **独立纯 PyTorch 全 40 层 GRPO 训练前向**之间的跨厂商内核差异，两端共同遵循一套统一的运算规则，同时将 8 张 Atlas 950 上全 40 层反向传播的显存占用控制在可用范围内。

![跨芯片 DeepSeek-V4.1-Flash 强化学习闭环](./images/zero-mismatch-gpu-atlas950-deepseek-v41/architecture.svg)

*图 1：跨芯片 DeepSeek-V4.1-Flash 强化学习闭环。NVIDIA GPU 运行 `vLLM 0.31.0` rollout（`rollout_lp`），Atlas 950 运行独立的纯 PyTorch（`torch` + `torch_npu`）全 40 层 GRPO LoRA 训练器（`train_new_lp`）。每次 `optimizer.step()` 前直接在 `train_new_lp` 与 `rollout_lp` 之间断言 FP32 逐位一致（`0 / 3,466` 差异），保证更新前原始策略比值精确为 `ratio == 1.0`，随后在单 NPU 上按逆序（`L39 → L0`）逐层完成全 40 层反向传播。*

这套方案由四个核心部分组成：

1. **基于精确 `INT8 × INT8 → INT32` 的三切片 Ozaki-I GEMM。** 跨厂商的浮点矩阵引擎很难直接对齐，而精确整数矩阵乘法（在 INT32 累加范围内，`INT8 × INT8 → INT32`）满足结合律，在 NVIDIA 的 `torch._int_mm` 和 Atlas 950 的 `torch_npu.npu_quant_matmul(..., output_dtype=torch.int32)` 上输出逐位一致。每个操作数按行或按列对齐到最大指数，拆成三个有符号 7-bit 幅度切片（`[-127, 127]`，共表示 21 位对齐尾数）。选定的上三角 INT8 部分积在 INT32 中累加，两端再按固定顺序用 FP32 加法重建结果。
   - *数值边界说明：* 这套方法提供的是跨架构可复现的统一运算规则，而不是无限精度下的理想 FP32 点积。三切片表示的动态范围有限，行内指数跨度很大时低位会被截断，固定顺序的 FP32 重建本身也会引入舍入误差。按行缩放消除了批组成变化带来的一大差异来源；我们另外在目标算子和端到端路径上分别验证了批不变性。
2. **不依赖 SFU 的非线性算子与固定归约树。** 各类非线性运算（`rcp`、`rsqrt`、`sqrt`、`exp2`、`exp`、`log`、`sigmoid`、`silu`、`softplus`、`rmsnorm_xarch`、`log_softmax_xarch` 以及 20 步 Hyper-Connections Sinkhorn）均用显式指定顺序的 IEEE-754 算术和位运算实现，完全不调用各厂商专属的 SFU 或超越函数库。固定的成对归约树（`tree_sum`、`tree_max`）配合将 `-0.0` 统一为 `+0.0`，消除了跨架构与跨批大小的归约次序差异。
3. **单遍全 40 层前向 + 显式单 NPU 逆序反向。** 在 Atlas 950 上，`DSV41Full40LayerGRPOTrainer` 直接基于 PyTorch + `torch_npu` 运行：
   - *40 层统一规则前向（`torch.no_grad()`，`micro_batch = 8`）：* 将全部 40 层（`layers 0..39`，160 组）的在线 FP32 LoRA 参数经 CPU 转为 BF16（与导出的 safetensors 逐位一致）并同步进每个 `XArchLayer`，随后以完全一致的变长批打包 FP4/FP8 前向，从 Embedding 依次算过 Layer 0 → Layer 39 → 末层 RMSNorm → 预打包 Ozaki-I `lm_head` → `log_softmax_xarch`。逐层输入激活 `(h_in, pre_mix_in)` 以及去重后的源层稀疏上下文 `(compress_kv, topk_idxs_raw)` 卸载到主机内存（每个 micro-batch 约 2 GB，不在 NPU HBM 里常驻保存激活）。
   - *显式单 NPU 逆序反向（`head → Layer 39 → … → Layer 0`）：* 算出 GRPO 裁剪代理损失的梯度 `dLoss/d(train_new_lp)`，并在 `npu:7` 上完成按 128 token 分块的解析 softmax 与 `lm_head` 反向后，训练器从第 39 层依次倒推到第 0 层。进入每一层前先调用 `torch.npu.set_device(layer.device)`，再逐条轨迹重算该层可微的原生 BF16 雅可比，覆盖纯滑窗注意力（`compress_ratio = 0`）、压缩稀疏注意力（`compress_ratio = 2` 和 `1`）、可微 Engram 门控（第 1、14 层）以及紧凑的 `_FrozenFP4Linear` / `_FrozenFP8Linear` 权重引用。每次 `torch.autograd.grad` 都在持有该层的那张单卡 NPU 本地执行，从而把整条 `8× Atlas 950` 流水线上的设备侧激活显存限制在单层单轨迹的量级。
   - *按卡独立 FP32 `AdamW`：* 在全部 40 层上算完全局梯度范数并按 `0.5` 裁剪后，每张 NPU 各自对名下 5 层运行一个 `torch.optim.AdamW(..., foreach=False)`（数学上与全局 AdamW 完全等价，同时避免跨卡优化器操作），再将全部 160 组 LoRA 导出为 `9.90 MB` 的 BF16 safetensors，发回 GPU 集群热加载。
4. **统一的一致性指标。** 在随机采样（`temperature = 0.7`、`top_p = 0.95`）下直接对比原始模型对数概率，并报告 FP32 位模式不相等的数量（`bit_diffs`）、`logp_max_abs_diff`、`rollout_probs_diff_max`、非负 Schulman `ppo_kl`（`mean(exp(Δ) - Δ - 1)`）、更新前比值最大误差（`max |exp(train_new_lp - rollout_lp) - 1.0|`）、更新前裁剪比例（pre-update clip fraction），以及全部 40 层的梯度覆盖情况。

---

## 3. 原生量化（打包 FP4/FP8）执行与集成

### 实验配置

| 组件 | 配置详情 |
| :--- | :--- |
| **模型与检查点** | `DeepSeek-V4.1-Flash-1017`，原生打包量化格式（FP4 路由专家 + FP8 稠密层 + `UE8M0` 缩放因子 + `mmap` Engram）；两侧集群抽样校验的基础权重指纹一致：`8a5fbdd58c580455…` |
| **Rollout 集群** | `4× NVIDIA GPU`（CUDA），`vLLM 0.31.0`，`keep_raw_for_training=False` |
| **训练集群** | `8× Atlas 950` NPU（单卡 `96 GB HBM`），**独立纯 PyTorch**（`torch 2.10.0+cpu` + `torch_npu 2.10.0.post7`），`keep_raw_for_training=True` |
| **LoRA 配置（全 40 层）** | **全部 40 个 Transformer 层（`layers 0..39`）**，每层 4 个投影目标（`wq_a`、`wkv`、`wo_b`、`gate`），`rank = 4`、`alpha = 16`、`scale = 4.0`，共 **`160` 组 LoRA = `4,935,680` 个可训练 FP32 参数**；`train_micro_batch = 8`，显式单 NPU 逆序反向（`Layer 39 → Layer 0`），按卡独立 FP32 `AdamW`，导出适配器 `9,900,176 bytes`（`9.90 MB`） |
| **数据集与批配置** | GSM8K `train.jsonl`，**`B = 16`**（`4 prompts × 4 completions`），最大生成上限 `max_new_tokens = 2,048`（`max_model_len = 4,096`），随机采样（`temperature = 0.7`、`top_p = 0.95`），对比原始模型对数概率 |
| **跨集群传输** | 跨越独立集群网络的原子化文件级 SHA-256 中继 |

### 3.1 保持 FP4 与 FP8 权重打包存储

若将 40 层里每层 384 个 FP4 路由专家全部解压为 BF16，显存占用会远超单台 4 卡 GPU rollout 节点。因此，rollout 和训练前向都直接运行在**打包存储的 `uint8` FP4/FP8 权重和 `uint8` `UE8M0` 缩放因子**之上：

- **保留有效位的解码。** 对于有限的 FP4-E2M1（1 位尾数）和 FP8-E4M3FN（3 位尾数）数值，乘以 2 的幂次 `UE8M0` 缩放因子（`2^(e - 127)`）只平移指数、不改变有效位。只要缩放后的值落在 BF16 可精确表示的范围内（排除上溢、下溢和特殊编码），反量化本身不会引入额外舍入误差。这一性质只适用于解码已存储的量化权重，不会消除模型本身的量化误差，也不消除后续 Ozaki-I GEMM 的近似误差。
- **片外 HBM 的 `mmap` Engram 表。** 第 1 层和第 14 层的 FP8+UE8M0 Engram 嵌入表直接通过 POSIX `mmap` 映射自检查点分片文件，不加载进设备 HBM。确定性的 CPU `int64` N-gram 哈希（`NgramHashState`）在 x86_64 和 aarch64 上以逐位一致的方式只取出当前批活跃 token 对应的行，再传输到加速卡。在第 1、14 层执行反向时，只依赖 token 的 `engram.wkv` 投影放在 `torch.no_grad()` 下，有符号平方根门控残差则对隐状态 `h` 干净可微。
- **仅训练侧保留的紧凑原始 FP8 权重。** GPU rollout 侧（`keep_raw_for_training=False`）对稠密 FP8 层只保存预打包的 Ozaki-I `int8` 切片。Atlas 950 训练侧（`keep_raw_for_training=True`）则额外留一份紧凑的 `uint8` FP8 权重、`UE8M0` 缩放因子（每卡 5 层约占 2.0 GB）以及 `ffn.gate.weight`，使 `_FrozenFP8Linear` 能够在反向时按需重算 BF16 矩阵乘，不必在显存里常驻整套 BF16 副本。

### 3.2 非侵入式推理插件与保持一致性的优化

在 NVIDIA GPU 集群上，`vLLM 0.31.0` 通过 `ModelRegistry.register_model("DeepseekV41ForCausalLM", ...)` 非侵入式地加载 `XArchDeepseekV41ForCausalLM`，并 patch `Sampler.compute_logprobs` 使对数概率统一走 `log_softmax_xarch`，无需改动 `vllm/` 核心源码。在 Atlas 950 上，`dsv41_950_pytorch_trainer_daemon.py` 则是完全独立的纯 PyTorch 进程（仅依赖 `torch`、`torch_npu`、`transformers.AutoTokenizer` 和 `safetensors`）。

以下四项优化在全部一致性检查中保持了 `0` 跨厂商差异，同时让批量 rollout 和全 40 层统一规则前向训练能够顺畅运行：

1. **稠密层与 `lm_head` 的 Ozaki-I 权重预打包。** 模型加载时一次性将所有稠密投影（`wq_a`、`wq_b`、`wkv`、`wo_a`、`wo_b`、共享专家、gate、压缩器、索引器、`engram.wkv`）以及 `129,280 × 5,120` 维的 `lm_head` 预打包为 Ozaki-I `int8` 切片。
2. **NVIDIA GPU 上关闭 FMA 的 CUDA Triton Ozaki-I 与融合 `FP4-to-Ozaki` 内核。** 通过内联 PTX `add.rn.f32` / `mul.rn.f32` 关闭 FMA 融合，使 Triton 与 PyTorch/NPU 的舍入结果逐位一致；同时 `_fp4_to_ozaki3_bcat_t_kernel` 直接把打包 FP4+UE8M0 解码融合成连续的 Ozaki-I 切片，免去物化中间 BF16 权重矩阵的开销。
3. **Rollout 与训练前向统一的变长批处理。** 将同一调度步里的活跃请求（GPU rollout 为 `B = 16` 解码，Atlas 950 纯 PyTorch 训练为 `micro_batch = 8` 预填充）拼成单个 `[1, T, ...]` token 流，统一过稠密层、Hyper-Connections、Engram、MoE 和 `lm_head`，同时严格隔离每条请求的 KV、压缩器、索引器和 Engram 哈希状态。
4. **向量化稀疏注意力（`sparse_attn_xarch`）。** 将逐 token 的 Python 循环替换为按 4 个查询位置分块（`chunk_t = 4`）的批量 Ozaki-I `Q @ K^T` GEMM，跨分块复用预打包 KV 权重，并将有效的窗口索引和压缩索引按确定、无并列歧义的顺序紧靠左侧排列。在固定归约树布局下，针对统一成 `+0.0` 零值的成对 `tree_sum` 对尾部 `+0.0` 填充是不敏感的，因此分块向量化的 `tree_sum(probs * V)` 在所测配置中保持了预填充与解码的逐位一致。

---

## 4. 渐进式验证与全 40 层纯 PyTorch GRPO 结果

我们分三道门禁（Gate）逐层验证了跨厂商逐位一致（全部 12 份本地运行产物已在 `manifest.json` 中完成 SHA-256 审计）：

- **Gate 1（20 / 20 个打包 FP4/FP8 算子）：** 全部 20 个规范算子的 SHA-256 摘要（`dequant_fp8`、`act_quant_fp8`、`linear_fp8`、`dequant_fp4`、`linear_fp4`、`fp4_act_e8m0`、`fp4_act_e4m3`、`rmsnorm_1e20`、`softplus`、`sqrtsoftplus`、`silu`、`sigmoid`、`log_softmax`、`hc_mixes`、`hc_pre`、`hc_post`、`hc_comb`、`rope_fwd`、`rope_inv`、`sparse_attn`）在 NVIDIA GPU 与 Atlas 950 上全部一致，且稀疏注意力在最终测试位置的预填充与解码差异为 `0`。
- **Gate 2（完整 40 层一致）：** 全部 40 层隐状态的 16 位十六进制 SHA-256 前缀在 `4× NVIDIA GPU` 与 `8× Atlas 950` 上全部匹配；全词表 FP32 logits（`91e657d1…`）与对数概率（`08465fa2…`）的完整 SHA-256 摘要完全一致，两侧集群各自的预填充与解码对比均为 `0` 差异。
  - *原生保真度说明：* 在一条 8-token 的 GSM8K 贪心解码冒烟测试（`' Natalia sold 48/2 ='`）中，统一规则前向完整复现了原生 GPU `vLLM` 的全部 `8 / 8` 个 token ID，但底层对数概率数值本身存在差异（例如第 6 个 token：统一规则前向为 `−0.380581`，原生 `vLLM` 为 `−0.081684`，`|Δ| = 0.298897`）。这项冒烟测试只验证了贪心解码 token 一致，不代表与原生浮点引擎的对数概率保真度一致。
- **Gate 3（端到端 2 步纯 PyTorch 全 40 层 GRPO，`B = 16`，`max_new_tokens = 2,048`，`max_model_len = 4,096`）：** 在 `4× NVIDIA GPU`（`vLLM 0.31.0`，`B = 16` 变长批解码）与 `8× Atlas 950`（独立纯 PyTorch `torch 2.10.0+cpu + torch_npu 2.10.0.post7`，`micro_batch = 8` 预填充，全 40 层 LoRA）之间，在 GSM8K 上完整跑通了两个同步 GRPO 训练步（每步 `4 prompts × 4 completions = 16` 条随机采样轨迹）。全部 32 条回复均在远低于 2,048 token 上限时以 `stop` 自然结束（回复长度 44–166 tokens，整体平均约 108.3 tokens）。

### 表 1：Gate 3 训推逐位一致结果（Atlas 950 纯 PyTorch 训练前向 == NVIDIA GPU vLLM Rollout）

| RL 训练步 | Token 数 | 回复长度（最小 / 平均 / 最大） | 训练前向 vs. Rollout 差异数 | 更新前 Ratio 误差 |
| :--- | ---: | ---: | ---: | ---: |
| **Step 0**（LoRA 贡献 = 0） | 1,540 | 44 / 96.2 / 166 | **0** | **0.0** |
| **Step 1**（全 40 层 LoRA 同步后） | 1,926 | 60 / 120.4 / 166 | **0** | **0.0** |
| **合计**（32 条回复） | **3,466** | 44 / 108.3 / 166 | **0 / 3,466** | **0.0** |

*批配置：每步 `B = 16`（`4 prompts × 4 completions`），最大生成上限配置为 `max_new_tokens = 2,048`。两个训练步均满足 `logp_max_abs_diff = 0.0`、`rollout_probs_diff_max = 0.0`、Schulman `ppo_kl = 0.0` 及 `train_pre_update_clip_frac = 0.0`。*

### 表 2：Gate 3 全 40 层在线 LoRA 更新与权重同步

| RL 训练步 | 活跃权重指纹（更新前 → 更新后） | 活跃 LoRA 层数 | Atlas 950 梯度范数 | Atlas 950 LoRA B L2 范数 | 训练批次准确率 / 奖励\* |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Step 0** | `943da167… → 694b2b3d…` | **40 / 40** | 0.032057 | 0.159532 | 75.00% / 0.8125 |
| **Step 1** | `694b2b3d… → f0dea2df…`† | **40 / 40** | 0.038114 | 0.246715 | 100.00% / 1.1000 |

*\*Step 0 与 Step 1 抽样自不同的 GSM8K 训练题，这里的训练批次准确率用于确认采样轨迹有效，不代表具备统计显著性的学习收益。†Step 1 是在把 Step 0 产出的 `9.90 MB`（`160` 组）LoRA 适配器同步回 GPU `vLLM` 之后，基于更新后的全 40 层策略权重 `694b2b3d…` 执行 rollout 与训练的；在这轮两步验证中，Step 1 更新后的权重状态 `f0dea2df…` 不再触发后续 rollout。全部 40 层（包括纯滑窗的 `layer_00`、带 Engram 的 `layer_01` 与 `layer_14`、候选源层 `layer_20` 以及末层 `layer_39`）在两步中都记录到了非零梯度范数，并更新了 `lora_B` 权重（明细见[附录 B](#b-全-40-层梯度覆盖情况gate-3)）。*

---

## 5. 当前局限与后续方向

当前原型聚焦于证明严格的跨厂商 FP32 对数概率逐位一致，而不是最大化端到端训练吞吐。面向生产部署，还有四项局限有待解决：

1. **直通式原生 BF16 反向雅可比。** 训练器在前向传播里做到了严格的 `0` 差异（`train_new_lp == rollout_lp`、`ratio == 1.0`），但反向传播是通过重算原生 BF16 雅可比完成的，并未直接对 Ozaki-I 整数切片求导。在长周期强化学习里，这种代理梯度相对完全可微规范反向算子的梯度保真度，还需要进一步评估。
2. **NPU 侧 Ozaki-I 与 FP4 反量化的内核融合。** GPU rollout 集群已经用关闭 FMA 的 CUDA Triton 内核实现了 Ozaki-I 重建与融合 `FP4-to-Ozaki` 权重切片，而 Atlas 950 目前仍在 eager PyTorch 中执行 FP4 反量化与 Ozaki 切片。将这部分内核迁移到 NPU Triton 或融合 CANN 内核，是首要的性能优化方向。
3. **独立纯 PyTorch LoRA 训练器向全参数分布式 RL 框架（`verl` + `MindSpeed` / `Megatron-LM`）演进。** 本次实验在保持打包 FP4/FP8 基座权重不变的前提下，训练了全 40 层 rank-4 LoRA 适配器（`4,935,680` 个可训练参数）。将同一套规范算子库接入由 `verl` 编排的 `MindSpeed` / `Megatron-LM` 全参数分布式训练框架，并支持每步量化权重导出，仍有待后续实现。
4. **两步同步周期与跨集群文件中继。** 由于实验用的 GPU 和 Atlas 950 集群位于彼此隔离的网络中，轨迹数据与 `9.90 MB` 全 40 层 LoRA 检查点经由原子化文件级 SHA-256 中继传输；同机房互联的异构集群可以进一步评估直连 RDMA 或集合通信桥接。更多步数的长周期训练，以及如 REINFORCE Zero 所采用的异步 lag-`N` RL 流水线，也有待进一步验证。

---

## 附录

### A. 指标定义

- **`bit_diffs`（FP32 对数概率差异数）：** Atlas 950 纯 PyTorch 训练器前向与 GPU `vLLM` rollout 之间，采样 token 原始模型对数概率的 IEEE-754 `uint32` 位模式不相等的计数（不是单个不同比特位的总和）。
- **`ppo_kl`：** 按非负 Schulman 估计量 `mean(exp(Δ) - Δ - 1)` 计算，其中 `Δ = logp_train - logp_rollout`。
- **`train_pre_update_ratio_max_abs_err` 与 `train_pre_update_clip_frac`：** 在紧邻 `optimizer.step()` 之前，全部采样 token 上 `|exp(logp_train - logp_rollout) - 1.0|` 的最大值，以及超出 `clip_eps = 0.2` 裁剪范围的 token 比例。在 Step 0 和 Step 1 上两项均精确等于 `0.0`。
- **原始模型对数概率 vs. 采样分布：** 策略比值与一致性指标均基于温度缩放和 top-p 过滤之前的原始模型对数概率计算。它们衡量的是 GRPO 目标函数所使用的模型分数的数值对齐程度，而不是变换后随机采样分布的相等性。

### B. 全 40 层梯度覆盖情况（Gate 3）

下表列出 `DeepSeek-V4.1-Flash-1017` 中每类典型结构层在梯度裁剪前记录的 LoRA L2 梯度范数（两步中全部 `40 / 40` 层均为非零）：

| 层号 | 结构角色 | Step 0 梯度范数 | Step 1 梯度范数 |
| :--- | :--- | ---: | ---: |
| `layer_00` | 纯滑窗注意力（`compress_ratio = 0`） | 0.001726 | 0.001782 |
| `layer_01` | 纯滑窗注意力 + Engram N-gram 表 | 0.002355 | 0.002112 |
| `layer_14` | 2:1 压缩 KV + 稀疏索引源 + Engram | 0.006749 | 0.008987 |
| `layer_20` | 1:1 压缩 KV + 候选块源 | 0.008092 | 0.009034 |
| `layer_39` | 末层 RMSNorm 与 `lm_head` 前的最后一层 | 0.004920 | 0.006043 |

---

## 参考资料

- [Zero Mismatch Across NVIDIA GPUs and Atlas 950 on DeepSeek-V4.1-Flash (vLLM Blog, Dec 2026)](https://vllm.ai/blog/2026-12-15-zero-mismatch-gpu-atlas950-deepseek-v41)
- [混用 NVIDIA GPU 做强化学习，如何让 GB200 和 H200 等训推结果逐位一致？（中文译稿）](https://mp.weixin.qq.com/s/7-NBUf9L_eXHJycScCxZSQ)
- [Toward Zero-Mismatch RL on Any Mix of NVIDIA GPUs (vLLM Blog, Dec 2026)](https://vllm.ai/blog/2026-12-18-zero-mismatch-gb200-h200-deepseek-v41)
- [Zero Mismatch, Simple Async RL: REINFORCE Zero, DeepSeek-V4.1 and Kimi K3.1 (vLLM Blog, Nov 2026)](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl)
- [vllm-project/zero-mismatch-rl](https://github.com/vllm-project/zero-mismatch-rl)
- [vllm-project/vllm](https://github.com/vllm-project/vllm)
