---
title: "GPU 采样、Atlas 950 训练：DeepSeek-V4.1-Flash 的 50 步训推数值对齐实验"
summary: "我们在 NVIDIA GPU 上用 vLLM 采样，在 8 张 Atlas 950 上用 verl 和 MindSpeed 训练 DeepSeek-V4.1-Flash 的全 40 层 LoRA。连续 50 步同步 GRPO 中，156,351 个回复 token 的更新前原始对数概率均达到 FP32 逐比特一致。固定 128 题训练池内，三个完整训练轮次的平均奖励从 0.7402 升至 0.9297。"
date: 2026-12-17
author: "Rong Liu (Huawei), XiaoXin Wang (Huawei), YongQiang Ma (Huawei), Ao Shen (vLLM Team)"
tags: ["强化学习", "DeepSeek", "异构硬件", "verl", "MindSpeed"]
cover: "images/zero-mismatch-gpu-atlas950-deepseek-v41.png"
coverAlt: "NVIDIA GPU 与 Atlas 950 跨芯片 DeepSeek-V4.1-Flash 训推数值对齐封面图"
featured: false
draft: true
---

强化学习中，即使采样和训练使用同一份模型权重，两端算出的 token 对数概率也可能不同。矩阵乘的累加顺序、非线性函数的实现，甚至同一个请求与哪些请求一起组成 batch，都可能影响最终结果。

vLLM 团队在 [Zero Mismatch, Simple Async RL](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl) 中讨论了两类偏差。一类来自采样与训练使用不同版本的权重，另一类来自算子实现本身。即使消除了权重滞后，后一类偏差仍然可能存在。

这次，我们把采样和训练放到了两种不同的芯片上。实验使用 `DeepSeek-V4.1-Flash-1017`：NVIDIA GPU 上的 vLLM 负责生成回复，8 张 Atlas 950 通过 verl 和 MindSpeed 运行 GRPO，采用 8 路流水并行，更新全部 40 层的 LoRA 参数。我们想检查两端能否在每一步更新前算出完全相同的对数概率。

> **本文所说的零偏差**
>
> 每次更新参数前，我们对同一批采样 token 分别计算 `rollout_lp` 和 `train_new_lp`，比较两者的 FP32 比特模式。
>
> 比较对象是温度缩放和 top-p 过滤前的原始模型对数概率。反向传播采用 BF16 重算得到代理梯度，梯度不在本次逐比特一致性验证的范围内。

**主要结果**

- **算子与整模型前向对齐。** 两端 20 个测试算子、40 层隐状态，以及最终 logits 和对数概率均通过一致性检查。
- **连续 50 步训练零失配。** 每步采样 32 条回复，累计验证 156,351 个回复 token，更新前的 FP32 对数概率未发现比特差异。
- **训练池内奖励上升。** 在固定 128 道 GSM8K 训练题上，三个完整轮次的平均奖励分别为 `0.7402`、`0.8535` 和 `0.9297`（前后 10 步均值从 `0.6938` 升至 `0.9094`，增加 21.56 个百分点）。本次未运行独立验证集，无法据此判断未见题目上的泛化效果。

跨架构算子库、vLLM 推理插件以及短流程对齐验证脚本已公开在 [vllm-project/zero-mismatch-rl#15](https://github.com/vllm-project/zero-mismatch-rl/pull/15)。本文的 50 步训练结果来自独立的完整运行，统计口径见下文。

---

## 1. 跨芯片的数值偏差从哪里来

即使 GPU 和 Atlas 950 使用相同版本的权重，两端的前向计算也可能产生不同的舍入结果。在单芯片厂商内部，消除 batch 形状变化、Prefill 与 Decode 路径分叉以及并行归约的非确定性就已经不轻松；跨芯片后，矩阵乘、非线性函数和量化权重的处理又多了几处需要对齐的细节：

1. **矩阵乘累加顺序不同。** NVIDIA Tensor Core 与达芬奇 Cube 单元在 `K` 维上的分块方式和中间累加顺序并不一致。
2. **非线性函数与倒数实现不同。** `exp`、`log`、`rsqrt`、`sqrt`、`div` 和 `sigmoid` 在 CUDA 与 CANN 中并非逐比特等价。这些微小差异可能在多层计算和 Sinkhorn 迭代中累积，并影响后续的专家路由。
3. **编译器是否融合乘加。** 融合乘加（FMA）与拆分为乘法再加法在末位舍入上可能不同。
4. **Prefill 和 Decode 使用不同的计算路径。** 注意力、稀疏索引与 MoE 分发通常会随序列长度或 batch 组成改变归约顺序。
5. **量化权重的布局和重排方式。** 不同推理和训练框架会把 FP8、FP4 权重重排成各自偏好的布局，在线激活量化也依赖后端实现。

`DeepSeek-V4.1-Flash-1017` 的 40 层并不完全相同。除了量化 MoE，模型还包含三种注意力配置，部分层需要额外访问 Engram 表。对齐工作需要覆盖这些不同的计算路径：

| 模块 | 本文使用的配置 | 对齐时需要关注的计算 |
| :--- | :--- | :--- |
| MoE | 每层 384 个 FP4-E2M1 路由专家，Top-6，`swiglu_limit = 10.0` | `sqrtsoftplus` 门控、专家选择、FP4 反量化 |
| 稠密层 | `hidden_size = 5,120`，FP8-E4M3FN + `UE8M0` 缩放因子 | 反量化解码与矩阵乘重建 |
| Hyper-Connections | `hc_mult = 4`，20 次 Sinkhorn 迭代 | 非线性函数与归约顺序 |
| 注意力 | 第 0–1 层纯滑窗；第 2–19 层 2:1 压缩；第 20–39 层 1:1 压缩（`index_topk = 512`，候选层 20，8 个索引源层） | KV 压缩、稀疏索引选择与注意力归约 |
| Engram | 第 1、14 层片外 HBM 嵌入表 | CPU N-gram 哈希与查表 |

---

## 2. 如何让两端算出相同的对数概率

为了让 NVIDIA GPU 采样与 Atlas 950 训练前向得到一致的对数概率，我们让两端使用相同的切片规则、舍入顺序和归约树。具体做法分为四部分。

![GPU 采样与 Atlas 950 训练的数据流](./images/zero-mismatch-gpu-atlas950-deepseek-v41/architecture.svg)

*图 1. 每一步中，GPU 先生成回复并记录原始对数概率。Atlas 950 重算相同 token 的对数概率，在更新前完成一致性检查，随后更新 LoRA 参数并将权重传回 GPU。*

### 2.1 基于 `INT8 × INT8 → INT32` 的三切片 Ozaki-I GEMM

两端浮点矩阵乘很难逐比特对齐，但整数矩阵乘在 `INT32` 累加不溢出的范围内满足结合律，NVIDIA 的 `torch._int_mm` 与 Atlas 950 的 `torch_npu.npu_quant_matmul(..., output_dtype=torch.int32)` 会给出完全相同的整数结果。

我们采用三切片 Ozaki-I 方案：先按行或按列对齐到最大指数，再把每个操作数拆成 3 个有符号 7-bit 幅度切片（取值 `[-127, 127]`，共 21 位对齐有效数字）。选定的上三角 `INT8` 部分积在 `INT32` 中累加，两端按相同的 FP32 加法顺序重建输出。

这种方案追求的是跨架构可复现，而不是无损复刻理想 FP32 点积。三切片表示的动态范围有限，行内指数跨度很大时会截断低位比特，固定顺序的 FP32 重建也会引入舍入误差。按行缩放减少了对 batch 组成的依赖，我们又分别检查了单个算子和端到端前向的 batch 不变性。

### 2.2 固定非线性函数的运算顺序与归约树

所有非线性算子（`rcp`、`rsqrt`、`sqrt`、`exp2`、`exp`、`log`、`sigmoid`、`silu`、`softplus`、`rmsnorm_xarch`、`log_softmax_xarch` 以及 20 轮 Sinkhorn 迭代；下文代码中以 `XArch` 标识这套跨架构算子实现）都改用显式指定顺序的 IEEE-754 算术和位运算，不调用各厂商的超越函数库。所有求和与取最大值都走固定的成对归约树（`tree_sum`、`tree_max`），并对零值做 `+0.0` 规范化，避免归约顺序随 batch 形状变化。

### 2.3 在 verl 中接入 8 路流水并行

在 8 张 Atlas 950 上，我们将自定义的 `MindspeedXArchEngine(BaseEngine)` 注册进 `verl.workers.engine.base.EngineRegistry`，通过 `mindspeed.megatron_adaptor` 和 `megatron.core.parallel_state.initialize_model_parallel(1, 8)` 构建 8 路流水并行。每张卡持有连续 5 层，Stage 0 负责 Embedding 与 `L0..4`，Stage 7 负责 `L35..39` 与 `lm_head`。单步更新分三步完成：

1. **8 路流水前向重算（`micro_batch = 4`）。** 每步先将 FP32 LoRA 参数在 CPU 上统一舍入为 BF16，确保训练前向加载的权重与导出给 GPU 的权重逐比特一致。随后在 `torch.no_grad()` 下按 `Stage 0 → Stage 7` 通过 HCCL 传递激活 `(h, pre_mix)`、通过 Gloo 传递稀疏共享状态，在 Stage 7 得到 `train_new_lp`。每层的输入激活与去重后的稀疏上下文异步卸载至主机内存，单张 NPU 的显存峰值保持在 `40–44 GB / 96 GB`。
2. **GRPO 目标与更新前检查。** Stage 7 调用 `verl.trainer.ppo.core_algos.compute_grpo_outcome_advantage` 计算组内归一化优势，调用 `verl.trainer.ppo.rollout_corr_helper.compute_offpolicy_metrics` 统计 `kl`、`k3_kl`、`log_ppl_diff_max` 和 `ppl_ratio`，再通过 `compute_policy_loss_vanilla` 计算裁剪策略梯度 `dLoss/d(train_new_lp)`。
3. **BF16 反向重算与参数更新。** 训练使用直通式代理梯度：前向保留规范算子的输出，反向从 `Stage 7 → Stage 0`（`L39 → L0`）按层重新执行可微的 BF16 计算路径，通过自动微分求得向量–雅可比积并累加到 LoRA 参数梯度上。Ozaki-I 前向中的整数切片和舍入操作不直接参与求导。反向完成后，在流水并行组内通过 `dist.all_reduce` 汇总全局梯度范数并裁剪（`grad_clip = 1.0`），再用 FP32 AdamW 更新本阶段参数，最后把 40 层共 160 组 BF16 LoRA 权重导出为 safetensors 文件。

### 2.4 更新前检查口径

随机采样使用 `temperature = 0.7`、`top_p = 0.95`，但两端比较的不是变换后的采样分布，而是采样前由模型直接输出的原始对数概率。更新前，我们对已采样 token 计算 `r_t = exp(logp_train(y_t) - logp_rollout(y_t))`，同时记录 FP32 比特失配数（`bit_diffs`）、最大绝对差、`ppo_kl` 以及 verl 的 off-policy 统计项（详细定义见[附录 A](#a-指标定义)）。

---

## 3. 如何运行完整的量化模型

### 实验配置

| 组件 | 配置详情 |
| :--- | :--- |
| **模型与权重** | `DeepSeek-V4.1-Flash-1017`（FP4 路由专家 + FP8 稠密层 + `UE8M0` 缩放因子 + `mmap` Engram）；两端加载同一模型版本的 FP4/FP8 基座权重，分别按推理和流水训练需要打包 |
| **采样集群** | NVIDIA GPU，`vLLM 0.31.0`，`keep_raw_for_training=False`；运行汇总记录为 2 个推理 Worker，每个 Worker 使用 4 张 GPU（非单实例 8 卡张量并行），全局采样批量 `B = 32` |
| **训练集群** | `8× Atlas 950`（单卡 `96 GB HBM`），`verl 0.10.0.dev` + `MindSpeed 0.18.0` + `Megatron-Core 0.18.2+571370c`，`torch 2.10.0+cpu` + `torch_npu 2.10.0.post7`，`PP=8` HCCL 流水并行，`keep_raw_for_training=True` |
| **LoRA 配置** | 全部 40 层（`layers 0..39`），每层 4 个目标（`wq_a`、`wkv`、`wo_b`、`gate`），`rank = 8`、`alpha = 16`、`scale = 2.0`，共 160 组、`9,871,360` 个 FP32 可训练参数；`train_micro_batch = 4`、`grad_clip = 1.0`；余弦学习率调度，Step 0–3 峰值学习率为 `4e-5`，Step 4 起调整为 `3e-5`，最低学习率 `1e-5`（Step 49 实际约 `1.002e-5`）；序列化后的 BF16 导出文件大小 `19,771,888 bytes`（`18.86 MiB`，其中纯参数字节数为 `19,742,720 bytes`） |
| **数据集与采样** | 固定 128 道 GSM8K 训练题（筛选题干 ≥ 240 字符且解析 ≥ 280 字符），每步抽 8 题、每题采 4 条（`B = 32`），共 50 步（遍历训练池 3 轮，另完成第 4 轮前 16 题，共 3.125 轮）；`max_new_tokens = 160`、`max_model_len = 4,096`、`temperature = 0.7`、`top_p = 0.95`，按 verl GSM8K 规则计分 |
| **跨集群传输** | 原子化文件级 SHA-256 校验中继 |

### 3.1 保留 FP4/FP8 打包存储与 Engram 查表

每层 384 个 FP4 路由专家如果全部解压成 BF16，单节点显存根本放不下。因此两端前向都直接读取打包存储的 `uint8` 权重和 `UE8M0` 缩放因子：

- **为什么反量化可以保留有效位。** FP4-E2M1 只有 1 位尾数，FP8-E4M3FN 有 3 位尾数，乘以 2 的幂次 `UE8M0` 缩放因子（`2^(e - 127)`）只移动指数、不改变有效位。只要结果落在 BF16 可精确表示的范围内（不含上溢、下溢和特殊值），解码本身不会引入额外舍入误差。这只适用于权重解码阶段，不会消除模型原本的量化误差，也不消除后续 Ozaki-I 矩阵乘的近似误差。
- **片外 `mmap` Engram 表。** 第 1 层和第 14 层的 Engram 表通过 POSIX `mmap` 直接映射自权重分片文件，不常驻设备显存。CPU 侧确定性的 `int64` N-gram 哈希（`NgramHashState`）在 x86_64 和 aarch64 上按同样顺序只取出当前 batch 需要的行，再拷贝到加速卡。第 1、14 层反向时，只依赖 token ID 的 `engram.wkv` 投影放在 `torch.no_grad()` 下，有符号平方根门控残差则正常对隐状态 `h` 求导。
- **训练侧保留紧凑 FP8 权重与融合 `w13`。** GPU 推理侧（`keep_raw_for_training=False`）对稠密 FP8 层只留预打包的 Ozaki-I `int8` 切片。Atlas 950 训练侧（`keep_raw_for_training=True`）额外保留紧凑的 `uint8` FP8 权重、`UE8M0` 缩放因子和 `ffn.gate.weight`，并在加载时把每个路由专家的 `w1` 与 `w3` 合并存为 `exp_w13_u8` / `exp_w13_s`，反向按需解码即可，不需要常驻全量 BF16 副本。

### 3.2 vLLM 插件接入与推理优化

GPU 侧通过 `ModelRegistry.register_model("DeepseekV41ForCausalLM", ...)` 注册 `XArchDeepseekV41ForCausalLM`，并在运行时 patch `Sampler.compute_logprobs`，使对数概率统一走 `log_softmax_xarch`，无需改动 `vllm/` 仓库源码。

下面介绍采样和训练中采用的五项优化，以及它们如何保持计算顺序一致：

1. **稠密层与 `lm_head` 预打包。** 模型加载时一次性将稠密投影（`wq_a`、`wq_b`、`wkv`、`wo_a`、`wo_b`、共享专家、gate、压缩器、索引器、`engram.wkv`）和 `129,280 × 5,120` 的 `lm_head` 预打包成 Ozaki-I `int8` 切片。
2. **GPU 上的 Ozaki-I 重建与分组 MoE 解码。** CUDA Triton 算子内联 PTX `add.rn.f32` 和 `mul.rn.f32` 禁用 FMA，使舍入行为与 Atlas 950 一致。针对 MoE 解码热路径，我们用单次发射的分组 Triton 算子（`_grouped_fp4_ozaki3_fast_kernel`）配合预切片 FP8 激活和融合 `w13` 布局，直接从打包 FP4+UE8M0 解码并完成 Ozaki-I 乘加，并在次正规缩放边界（`s_b = 0, 1`）上验证了 0 比特差异。
3. **变长批处理（ragged batching）。** 推理侧（`B = 32` 解码）与训练前向（`micro_batch = 4` 预填充）都将当前步的活跃 token 拼成单个 `[1, T, ...]` token 流过稠密层、Hyper-Connections、Engram、MoE 和 `lm_head`，同时隔离每条请求的 KV、压缩器、索引器和 Engram 状态。
4. **向量化稀疏注意力（`sparse_attn_xarch`）。** 将逐 token Python 循环改为按分块（`chunk_t = 4 / 8`）批量计算 Ozaki-I `Q @ K^T` 并复用预打包 KV 权重。有效窗口和压缩索引按固定顺序紧挨左侧排列、尾部补零；在固定归约树布局和 `+0.0` 零值规范化下，`tree_sum(probs * V)` 对尾部补零不敏感，从而保持 Prefill 与 Decode 一致。
5. **Atlas 950 流水并行与融合 `w13` 反向。** 40 层按每卡 5 层切分到 8 张 Atlas 950；反向在单个 micro-batch 内按活跃专家聚合 token，配合融合 `w13` 一次性解码并完成 SwiGLU 反向，避免按轨迹重复反量化同一专家。

---

## 4. 从单算子到 50 步 GRPO 的验证结果

验证分三层进行，先比较单个算子，再检查整模型前向，最后跑完整的 50 步 GRPO。其中 Gate 1 和 Gate 2 来自独立的前置一致性校验脚本（归档于 [vllm-project/zero-mismatch-rl#15](https://github.com/vllm-project/zero-mismatch-rl/pull/15)），Gate 3 来自本次 50 步 `verl + MindSpeed` 运行。

### 4.1 Gate 1 与 Gate 2：单算子及 40 层整模型前向

- **Gate 1（20 个打包 FP4/FP8 算子）。** 两端 20 个规范算子的输出 SHA-256 摘要全部一致（完整算子列表见[附录 C](#c-gate-1-规范算子清单)），稀疏注意力在最终测试位置的 Prefill 与 Decode 差异为 `0`。
- **Gate 2（完整 40 层前向）。** 40 层隐状态的 SHA-256 摘要前 16 个十六进制字符（64 bit）在两端完全一致；全词表 FP32 logits（`91e657d1…`）和对数概率（`08465fa2…`）的完整 SHA-256 摘要一致，两端各自的 Prefill 与 Decode 对比均为 `0` 失配。

### 4.2 与原生 vLLM 的差距

统一计算路径后，GPU 和 Atlas 950 可以算出逐比特相同的结果，但这些结果仍可能与原生浮点 vLLM 不同。在一条 8-token 的 GSM8K 贪心解码测试（`' Natalia sold 48/2 ='`）中，两条路径生成的 8 个 token ID 全部相同，但第 6 个 token 的对数概率却相差 `0.298897`（规范前向 `−0.380581`，原生 vLLM `−0.081684`）。

这项测试只说明该样例的贪心输出一致。规范算子相对原生模型分布的数值保真度，还需要在更多样本上做系统评估。

### 4.3 Gate 3：50 步 GRPO 对齐结果与训练池奖励变化

在固定 128 题 GSM8K 训练池上，我们连续运行了 50 步同步 GRPO，每步采样 32 条回复，累计生成 1,600 条轨迹、156,351 个回复 token（单条回复长度 34–160 tokens，平均 `97.7` tokens）。50 步内，所有已验证回复 token 的更新前原始模型对数概率均逐比特一致（`0 / 156,351`），已采样 token 上的原始模型概率比值全部为 `1.0`，基于这些分数计算的 KL 估计值均为 `0.0`。

![50 步 GRPO 训练池奖励变化](./images/zero-mismatch-gpu-atlas950-deepseek-v41/reward_curve.svg)

*图 2. 同一批 128 道 GSM8K 训练题上的奖励变化。浅蓝虚线表示每步 32 条回复的平均奖励，深蓝实线表示最近 5 步的滑动均值（前 4 步按已有步数计算）。每 16 步遍历一次训练池，最后两步（Step 48–49）属于第 4 轮。*

### 表 1：每 10 步的对齐检查与训练池奖励统计

以下奖励与正确率均由逐轨迹二值奖励（`per_traj[].reward`）直接复算并在最终展示时保留四位小数：

| 训练步区间 | 已验证 token 数 | 失配数 | verl `kl` / `ppl_ratio` | 正确轨迹 / 总轨迹 | 区间平均奖励 | 末步 `lora_B` L2 范数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Steps 00–09 | 39,603 | **0** | `0.0` / `1.0` | 222 / 320 | 0.6938 | 0.23056 |
| Steps 10–19 | 35,137 | **0** | `0.0` / `1.0` | 264 / 320 | 0.8250 | 0.36105 |
| Steps 20–29 | 29,858 | **0** | `0.0` / `1.0` | 269 / 320 | 0.8406 | 0.44277 |
| Steps 30–39 | 24,548 | **0** | `0.0` / `1.0` | 302 / 320 | 0.9438 | 0.47586 |
| Steps 40–49 | 27,205 | **0** | `0.0` / `1.0` | 291 / 320 | 0.9094 | 0.49416 |
| **全程 50 步** | **156,351** | **0** | **`0.0` / `1.0`** | **1,348 / 1,600** | **0.8425** | **0.49416** |

前后 10 步对比中，训练池内轨迹正确率从 `69.375%`（`222/320`）升至 `90.9375%`（`291/320`），增加 **21.56 个百分点**（平均奖励增加 `0.2156`）。后期仍有波动：Step 30–39 的均值（`0.9438`）高于最后 10 步（`0.9094`），Step 48 为 `0.7500`，Step 49 为 `1.0000`。由于前后 10 步覆盖的题目集合不完全相同（前 10 步含 80 道不同题目，后 10 步含 71 道且跨轮次），下面按完整训练轮次比较同一批 128 道题的表现。

### 表 2：同一 128 题训练池的逐轮统计

| 训练轮次 | 对应步数 | 正确轨迹 / 总轨迹 | 平均奖励（较 Epoch 1） | 非零梯度步数 | 末步 `lora_B` L2 范数 |
| :--- | :--- | ---: | :--- | ---: | ---: |
| Epoch 1 | Steps 00–15 | 379 / 512 | **0.7402** | 14 / 16 | 0.31313 |
| Epoch 2 | Steps 16–31 | 437 / 512 | **0.8535**（+11.33 个百分点） | 13 / 16 | 0.45243 |
| Epoch 3 | Steps 32–47 | 476 / 512 | **0.9297**（+18.95 个百分点） | 7 / 16 | 0.49079 |
| Epoch 4（前 16 题） | Steps 48–49 | 56 / 64 | 0.8750 | 0 / 2 | 0.49416 |

本次实验没有运行独立验证集。上述奖励变化反映模型在重复使用的 128 题训练池上的表现，不能直接说明未见题目上的泛化收益。

### 4.4 零梯度步骤与权重指纹衔接

50 步中共生成 50 个互异的更新后 LoRA 指纹。在全部可核验的 49 次相邻步骤衔接（Step 1–49）中，下一步 GPU 采样加载的 `rollout_lora_sha256` 均与上一步训练导出的 `lora_sha256` 一致（Step 49 更新后的 `c1b4b025…` 无后续 Step 50 采样）。

| 代表步骤 | 采样加载指纹 → 更新后指纹 | 当步非零梯度层数 | 全局梯度范数 | `lora_B` L2 范数 | 当步奖励 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Step 00 | `00000000…`（初始标记）→ `2dd9a555…` | 40 / 40 | 0.01257 | 0.05989 | 0.6250 |
| Step 01 | `2dd9a555… → c6eaa196…` | 40 / 40 | 0.00804 | 0.09719 | 0.5312 |
| Step 06 | `201180d8… → 9b23f882…` | 0 / 40 | 0.00000 | 0.18987 | 0.6250 |
| Step 31 | `054679b8… → 7ac98f8d…` | 40 / 40 | 0.03070 | 0.45243 | 0.9688 |
| Step 47 | `e1206b5f… → aaa74fd2…` | 40 / 40 | 0.02064 | 0.49079 | 0.9375 |
| Step 49 | `1b73a9ea… → c1b4b025…` | 0 / 40 | 0.00000 | 0.49416 | 1.0000 |

50 步中，有 34 步在全部 40 层记录到非零梯度；其余 16 步中，每道题的 4 条回复得分完全相同，组内归一化优势均为 `0`，当步梯度范数为 `0.00000`。随着训练池正确率升高，这类零梯度步数明显增多（Epoch 1 为 2 步，Epoch 2 为 3 步，Epoch 3 增至 9 步）。

零梯度步骤并不意味着整批全对。以 Step 6 为例，当步正确率只有 `62.5%`（5 道题 4 条回复全对，另外 3 道题 4 条回复全错），但每道题组内都没有得分差异，GRPO 因而没有产生新的组内学习信号。这些步骤更新后的 LoRA 指纹依然发生了变化：即使当前梯度为零，AdamW 保留的历史动量仍可能使参数继续更新。另外，全程 50 步中全部 40 层的 `lora_B` 矩阵始终具有非零范数，但这与当步是否产生新梯度是两回事（代表层梯度见[附录 B](#b-全层梯度覆盖与代表层实测值)）。

---

## 5. 实验还没有回答的问题

这 50 步实验回答了一个具体问题：GPU 负责采样、Atlas 950 负责训练时，两端可以在每次参数更新前，对采样 token 算出逐比特相同的原始模型对数概率。

但还有几个问题没有回答：

1. **代理梯度的误差尚未量化。** 本次实验对齐了采样和训练前向的原始对数概率，反向则通过 BF16 路径重算得到代理梯度来更新 LoRA 参数。我们还没有将这条路径与参考反向实现做梯度对照（例如余弦相似度或范数误差），因此无法判断代理梯度在更长周期训练中的影响。
2. **缺少独立测试集评估。** 128 道 GSM8K 训练题上的奖励上涨无法证明未见题目上的泛化效果，后续需要引入独立验证集并扩大题池规模。
3. **Atlas 950 侧的算子开销与通信延迟。** GPU 侧的 Ozaki-I 重建与分组 FP4 MoE 已用 CUDA Triton 融合，Atlas 950 目前仍在 eager PyTorch 中执行 FP4 反量化和 Ozaki 切片；后续可以优先测量这部分开销，再评估下沉至 NPU Triton 或 CANN 融合算子的收益。跨集群通信目前依赖文件级 SHA-256 中继，同机房互联环境可进一步测试直连 RDMA 或集合通信。
4. **全参数训练与异步权重滞后。** 本次仅训练全 40 层 rank-8 LoRA 参数、基座 FP4/FP8 权重保持冻结。全参数训练还需要解决每步重新量化、打包和同步基座权重的问题；当采样与训练异步执行、存在权重滞后（lag-`N`）时，这套实现能保持怎样的训练效果也有待验证。

---

## 附录

### A. 指标定义

- **`bit_diffs`**：同一批采样 token 上，Atlas 950 训练前向与 GPU vLLM 采样输出的原始模型 FP32 对数概率 `uint32` 比特模式不相等的 token 数（不是不同比特位的总和）。50 步全部为 `0`。
- **`ppo_kl`**：非负 Schulman 估计量 `mean(exp(Δ) - Δ - 1)`，其中 `Δ = logp_train - logp_rollout`。50 步全部为 `0.0`。
- **verl `rollout_corr` 指标**：由 `verl.trainer.ppo.rollout_corr_helper.compute_offpolicy_metrics` 计算，包含 `kl`、`k3_kl`、`log_ppl_diff_max`、`ppl_ratio` 和 `chi2_token`。50 步中 `kl = 0.0`、`k3_kl = 0.0`、`log_ppl_diff_max = 0.0`、`ppl_ratio = 1.0`、`chi2_token = 0.0`。
- **`train_pre_update_ratio_max_abs_err` 与 `train_pre_update_clip_frac`**：更新前全部采样 token 上 `|exp(logp_train - logp_rollout) - 1.0|` 的最大值，以及超出裁剪阈值的比例。50 步全部为 `0.0`。
- **原始模型对数概率与采样分布**：以上指标全部基于温度缩放和 top-p 过滤前的模型原始分数计算，衡量模型前向得分的数值对齐程度，不代表经过温度和 top-p 变换后的采样分布。

### B. 全层梯度覆盖与代表层实测值

在 34 个非零梯度训练步中，全部 40 层均记录到非零梯度。下表选取 5 个具有不同计算结构的层，列出其中三个训练步在全局梯度裁剪前记录的 LoRA L2 梯度范数：

| 层号 | 计算结构角色 | Step 0 | Step 1 | Step 47 |
| :--- | :--- | ---: | ---: | ---: |
| `layer_00` | 纯滑窗注意力（`compress_ratio = 0`） | 0.000578 | 0.000342 | 0.002861 |
| `layer_01` | 纯滑窗注意力 + Engram 表 | 0.000640 | 0.000410 | 0.004417 |
| `layer_14` | 2:1 压缩 KV + 稀疏索引源 + Engram 表 | 0.002333 | 0.001490 | 0.004576 |
| `layer_20` | 1:1 压缩 KV + 候选块源 | 0.003159 | 0.001849 | 0.003187 |
| `layer_39` | 末层 RMSNorm 与 `lm_head` 前的最后一层 | 0.001856 | 0.001209 | 0.001481 |

### C. Gate 1 规范算子清单

Gate 1 在 NVIDIA GPU 与 Atlas 950 上逐一核验了以下 20 个打包 FP4/FP8 与非线性算子的 SHA-256 摘要（代码见 [vllm-project/zero-mismatch-rl#15](https://github.com/vllm-project/zero-mismatch-rl/pull/15)）：

`dequant_fp8`、`act_quant_fp8`、`linear_fp8`、`dequant_fp4`、`linear_fp4`、`fp4_act_e8m0`、`fp4_act_e4m3`、`rmsnorm_1e20`、`softplus`、`sqrtsoftplus`、`silu`、`sigmoid`、`log_softmax`、`hc_mixes`、`hc_pre`、`hc_post`、`hc_comb`、`rope_fwd`、`rope_inv`、`sparse_attn`。

---

## 参考资料

- [Zero Mismatch, Simple Async RL: REINFORCE Zero, DeepSeek-V4.1 and Kimi K3.1 (vLLM Blog, Nov 2026)](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl)
- [vllm-project/zero-mismatch-rl](https://github.com/vllm-project/zero-mismatch-rl)
- [vllm-project/vllm](https://github.com/vllm-project/vllm) & [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)
- [volcengine/verl](https://github.com/volcengine/verl) & [Ascend/MindSpeed](https://gitee.com/ascend/MindSpeed)
