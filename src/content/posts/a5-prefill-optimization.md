---
title: "基于 A5(PR) LLM 模型 Prefill 优化方案及实践"
summary: "面向 AI Coding / Agent 的 Prefill-Heavy 负载，以昇腾 A5 PR 卡 + vLLM-Ascend 为实践基线，把 TTFT 拆成 Tw / Ts / Tp 三段，系统梳理调度、并行、KV Cache、量化、算子融合与通信组图等 Prefill 优化手段，并给出 HY3-preview 实测优化案例。"
date: 2026-12-08
author: "vLLM Ascend 团队"
tags: ["性能分析", "推理优化", "vLLM-Ascend"]
featured: false
draft: false
---

> 适用范围：本文实践基于昇腾 A5 PR（Atlas 350 标卡，950PR 系列，单卡 112GB HBM）与 vLLM-Ascend 推理引擎、PD 分离部署形态，涉及模型以 HY3-preview / GLM5.1 / DS-V4 等为主。文中收益数字均来自 HY3-preview 现场实测（47K 定长、纯 Prefill 为主），复现时请以现场 vLLM-Ascend 版本与组网拓扑为准。

随着 LLM 模型的不断演进，客户/业务对模型性能的诉求越来越高，尤其对于新发布的模型攻关，往往需要几周甚至几月的时间摸索攻关。

**痛点**：模型性能调优是一个系统性工程，对综合能力要求较高，需要涉及推理框架、模型架构、算子、通信等方方面面，整体门槛较高。

**解决方案**：本文主要基于 vLLM 推理引擎，以 A5 PR 卡在 Prefill 阶段优化实践中泛化总结的方案，旨在提供一个系统性的指导思路——主要从 **调度耗时 T_s** 分析与 **NPU 耗时 T_p** 分析两方面着手，识别关键瓶颈并针对性优化。

## 一、Agent 业务场景洞察及痛点分析

### 1.1 AI Coding 将率先工业落地并商业闭环

AI Coding 将是首个达到 AGI 的场景。在软件开发流程中，AI 可胜任代码开发、单元测试、脚本配置等明确输出工作，人类聚焦需求对齐、架构设计等高阶工作。开源（国产化）模型快速上线业务，开源模型的 Coding 能力已可比肩 TOP 闭源模型。

![AI Coding 工业落地全景：软件开发流程分工、开源/闭源模型 Coding 能力柱状图（Coding Agent Index v2.1）、AI 编程份额（11%→50%+）与单请求 Tokens 消耗对比、SWE-bench 榜单](./images/a5-prefill-optimization/fig-01.jpg)

> **使用公共 AI 服务工具面临三重安全风险，头部企业首选自建算力：**
>
> - **传统安全**：非开源 coding agent 易设置安全后门，在 agent 强大能力加持下破坏力呈指数级放大；
> - **业务安全**：大量业务类交互信息直接进入模型服务厂商后台，极易泄露企业核心业务机密；
> - **发展安全**：大量高质量数据直接贡献给模型服务供应商，促进对方模型质量快速提升。

2026 年关键进展：阿里等互联网大厂鼓励使用海内外 AI 工具并支持大额报销；6 月 Claude Code 被曝内置中国用户检测机制，7 月 10 日起阿里全面禁用；腾讯内部超 90% 工程师使用 CodeBuddy，AI 生成代码占比超 50%。

### 1.2 Agent 下 Coding 场景负载分析：主要由 Prefill 主导

Agent 与单轮对话的本质差异在于上下文累积——每次工具调用返回后，模型都需要重新处理"历史对话 + 工具输出 + 代码库/文档片段"的完整上下文，agentic workloads 变得高度 I/O-bound。以 AI Coding 场景为例（金融行业数据）：多轮对话、长输入短输出，平均序列 64k/1k。

| 序列长度 | 评估（金融行业） | 占比 |
| --- | --- | --- |
| 16k/1k | 最小序列，包含 skills | ~10% |
| 32k/1k | 典型序列，skills 和 history | ~20% |
| 64k/1k | 典型平均序列（GH/YC/JH/TB 测试序列） | ~30% |
| 128k/1k | 典型长序列（JH/YC 测试代表序列） | ~20% |
| 190k/1k | 典型摸高长序列代表 | <10% |

备注：整个数据集的 input/output token 比约为 131:1。

| 模型 | 客户典型用例 |
| --- | --- |
| DS V3.1 | 3.5K 输入，1K 输出 |
| HY3 | 4.1k/20k/47k 输入，1k/2k/4k 输出 |
| GLM 5.1 | 32K/50K/64K/128K 输入，0.5k/1k/2k/4k 输出 |

![Codex 与 GPT-5.4 在 SWE-bench Pro 上的真实 trace（2026-05）](./images/a5-prefill-optimization/fig-02.png)

### 1.3 Prefill-Heavy 场景下的技术挑战

代码补全、Codebase 搜索、Craft Agent 等是典型的 Prefill-Heavy 场景，典型用例场景 45-60K，I:O 比高可达 10:1-50:1 以上。为缓解显存容量瓶颈，业界通过集群内存资源共享等池化方案，增大 Cache 容量和推理 Batch Size 提升吞吐。PD 分离已成趋势，Prefill/Decode 计算特征不同，集群化分离部署可充分利用资源。

| 业务场景 | 产品 | 典型输入 | 典型输出 | I:O 比 |
| --- | --- | --- | --- | --- |
| 代码补全 | CodeBuddy | 2K~8K | 50~500 | 10:1-50:1 |
| Codebase 搜索+修改 | CodeBuddy | 16K~64K（典型用例） | 1K~4K | 10:1~40:1 |
| Code Review | CodeBuddy | 8K~32K | 500~2K | 8:1~30:1 |
| 代码问答 | CodeBuddy | 4K~16K | 500~2K | 4:1~20:1 |
| Craft Agent | CodeBuddy | 16K~64K | 500~2K/轮 | 15:1 |

> **三大挑战：**
>
> - **PD 混部下资源抢占**：Prefill 的大规模计算会抢占 decode 执行资源，导致 decode 请求延迟增加；
> - **KV Cache 爆炸**：KV cache 随长下文线性增长，以 HY3-Preview 模型为例，47K 上下文需要 15.4GB，64G 显存只能服务 3-4 个请求并发；
> - **TTFT 延迟**：大量长输入请求 prefill 对 TTFT 影响较大，甚至可达数十秒甚至几分钟，严重影响产品体验。

### 1.4 Agent 场景下 TTFT 分析洞察

TTFT 是用户真正感知的唯一延迟指标，是 AI Agent 产品体验的关键衡量——它决定用户是否相信"这个 Agent 在为我工作"。Agent 场景下 TTFT 的重要性从"响应速度"转移到了"反馈可信度"。实测显示，"正在思考""正在检索"等拟人化提示可为产品赢得约 10 秒的用户耐心，这是 Agent 场景下缓解 TTFT 痛点的关键体验设计。

| 延迟档位 | 用户感受 | 工程含义 |
| --- | --- | --- |
| 0.1s | 感觉「即时响应」 | 人机交互极限，低于此值用户无法感知延迟 |
| ≤0.3~0.5s | 代码补全上限 | 超过即明显打断编码心流 |
| ≤1s | 对话「秒回」极限 | 1s 内保持思维不中断 |
| 1~3s | 仍感觉「快」 | 但必须配加载指示，否则用户怀疑卡死 |
| >2s | 焦虑感显著上升 | 对话场景最常被引用的工程红线，超过即视为体验事故 |
| >3s | 感知「慢」 | 客服场景每多等 1 秒，用户流失 +7%~10% |

| 场景 | 典型 TTFT | 说明 |
| --- | --- | --- |
| 内联代码补全 | 0.1~0.6s | SLO 业界建议 ≈100ms 量级；补全需「几秒」用户即感知卡顿 |
| 对话问答 / Chat | 0.4~3s | 裸 TTFT ≈400ms；叠加长上下文 prefill 与网络开销后普遍 1~3s |
| Agent 任务 | 首反馈 2~5s | 需先规划/检索/调用工具，天然越过 2s 红线；首反馈（TTFT-1）比首产出（TTFT-2）更关键 |

### 1.5 CodeBuddy 典型业务场景：TTFT 是重点优化方向

加速 ToB/ToC（智能体服务）核心业务 AI 技术升级，核心诉求是开箱性能与极致性价比；同时为缓解 H20 等海外芯片供应不确定性，选择国产化算力（A5 PR）为混元 HY3 及 20+ Agent 业务提供推理算力底座。

> **Prefill 优化目标**：在典型序列输入场景下，TPS（A5 PR）> 1.3~1.5 倍 TPS（H20）；TTFT 作为核心 SLO，相比 H20 基线可降低 20%~33%。

![长序列场景下 CodeBuddy E2E 时延拆解（prefix cache: FALSE）：请求接入→分词调度→Prefill→PD 传输→Decode→反分词，Prefill 耗时占比 50%+](./images/a5-prefill-optimization/fig-03.jpg)

#### 业务 / 模型 / 硬件三方面分析

- **业务分析**：输入/输出特征 ISL >> OSL，TTFT 是核心 SLO（与客户体验强相关），对首 Token 延迟敏感；腾讯 WorkBuddy、CodeBuddy 面向 ToB/ToC 已正式商业化收费。
- **模型分析**：覆盖 HY3/GLM5/KIMI3/DSV4 等国内主流模型，多为 MoE 架构，attention 部分覆盖 MLA/GQA/GDN/DSA 等结构；T 项目采用 PD 分离部署方案，P 节点选 A5 PR，D 节点使用 H20。
- **硬件组网分析**：Prefill 节点选 A5 PR（基于 X86 机型整机集成 8 卡），Decode 节点选 H20（整机 8 卡）；A5 PR 整机内部 4 卡 fullmesh、4 卡间走 PCIe 5.0，整机间走 ROCE 200Gb/s 带宽；PD 异构场景下 KV 传输复用 ROCE 网卡。

### 1.6 主流 LLM 模型结构及 forward 耗时洞察

主流 LLM 模型的层结构已收敛为 Pre-Norm + Attn + FFN/MoE，核心差异在 Attention 头机制。主流 LLM 使用集群（多卡）部署，MC2/VC 等融合算子已成趋势，且在 forward 前向过程中两者一般至少占比 40%~50% 以上。LLM 耗时占比主要在 attention、MoE/FFN 及通信三部分，优化的主要对象也在这里。

![主流 LLM 模型主层结构（Input→RMSNorm→Attention→RMSNorm→MoE/FFN→Output）与 Attention 主要变体（MHA/GQA/MLA/GDN/DSA/SWA）、算子与通信分类](./images/a5-prefill-optimization/fig-04.jpg)

## 二、A5 硬件及组网介绍

### 2.1 基于 A5 + vLLM 的部分智能体业务方案架构

T 局点 LLM 部分业务应用基于 vLLM 推理引擎、PD 分离场景；P 节点使用 A5 PR 卡、D 节点使用 950 DT 等设备，充分发挥 A5 高算力优势。通过自研 Flexible Connector 及 Hover cache KVCache 传输技术，端到端打通 Prefill+Decode 异构互联链路。优化 Prefill 阶段性能成为 T 项目重点工作之一，覆盖主流模型 GLM/DS/HY/KIMI 等。

![基于 A5 + vLLM 的智能体业务方案架构图](./images/a5-prefill-optimization/fig-05.png)

### 2.2 A5 PR 硬件拓扑

PCIE 标卡机型，单卡算力 425T，CPU 采用 Genoa 9K84 2.6GHz。每个 PCIe-SW 直连两张 ROCE 网卡（CX7 200Gbps），整机内部 4 卡 FullMesh（4 卡间走 PCIe 5.0），多机之间通过 ROCE 交换机互联。

![A5 PR 单机硬件拓扑：CPU→CX7 网卡→PCIe-SW→NPU 四层结构、4P FullMesh 卡间互联及 BF16/显存/通信规格表](./images/a5-prefill-optimization/fig-06.jpg)

![A5 PR 多机组网拓扑：多机通过 ROCE 交换机互联，支持 D2D 直连、KVCache 传输共用 ROCE 网络](./images/a5-prefill-optimization/fig-07.jpg)

注意：PD 异构场景下，KV 传输复用 ROCE 网卡，会带来流量冲突，影响整体吞吐。

![A5 PR 加速卡（架构图中 NPU 卡示意）](./images/a5-prefill-optimization/fig-08.png)

### 2.3 950PR 标卡硬件介绍：Atlas 350 标卡

![Atlas 350 标卡外观：正面、斜侧视角（被动散热）与顶面（红色拉手）](./images/a5-prefill-optimization/fig-09.jpg)

| 规格 | Atlas 350 参数 |
| --- | --- |
| 尺寸 | 框高（137mm）× 全长（312mm）× 双宽（39.04mm） |
| 算力 | 425T@FP16（cube+vector） |
| 计算精度 | FP32/HF32/FP16/BF16/FP8/FP4/INT8 |
| 显存容量 | 112 GB |
| 显存带宽 | 1.4 TB/s |
| PCIe | PCIe 5.0 x16，双向 128GB/s |
| 卡间互联 | ① 单卡 3 个 UB Port，双向 300GB/s，支持四卡互联；② 单卡 4 个 UB Port，双向 400GB/s，支持两卡互联 |
| 功耗 | ≤600W |
| 进风口温度 | ≤35℃ |
| 散热方式 | 被动散热 |
| 上市时间 | 2026Q2 上市 |

#### HGX H20 vs Atlas 350 对比

| 型号 | HGX H20 | Atlas 350 |
| --- | --- | --- |
| 芯片 | H20 | 950PR |
| FP4 | — | 1514T |
| FP8 | 296T | 757T |
| INT8 | 296T | 757T |
| BF16/FP16 | 148T+96T（vector） | 378T+47T（vector） |
| 内存容量 | 96GB | 112GB |
| 内存带宽 | 4TB/s | 1.4TB/s |
| H2D 带宽 | 128GB/s | 128GB/s |
| D2D 带宽 | 节点内 900GB/s；节点间 900GB/s | 8P Switch 424GB/s（2 卡互联）/ 318GB/s（4 卡互联），FullMesh+CLOS |
| 功耗 | 400W/卡 | 600W/卡 |

### 2.4 950 系列芯片分离架构

AI Core 分为 AIC 和 AIV 两个独立的核，分别用于矩阵计算和向量计算，AIC 核与 AIV 核配比为 1:2。每个核都有自己的 Scalar 单元，能独立加载自己的代码段。

![950 系列芯片 AIC/AIV 分离架构](./images/a5-prefill-optimization/fig-10.png)

> **关键特点：**
>
> - 增加 L0C Buffer → Unified Buffer、Unified Buffer ↔ L1 Buffer 的数据通路；
> - 删除 Global Memory → L0A/L0B Buffer、L1 Buffer → Global Memory 的数据通路；
> - SSBuffer 用于 AIC 和 AIV 的核间通信；
> - 增加 SIMD Register File 存储层次，中间结果可直接在寄存器计算；
> - 新增 SIMT 相关硬件单元。

| 规格项 | 昇腾 950PR | 昇腾 950DT |
| --- | --- | --- |
| Cube Core 数 | 32/28 | 36/32/28 |
| Vector Core 数 | 64/56 | 72/64/56 |
| MXFP4 总算力 | 1784/1561 TFLOPS | 2007/1784/1561 TFLOPS |
| HiF8/MXFP8/FP8 | 919/804 TFLOPS | 1034/919/804 TFLOPS |
| INT8 算力 | 919/804 TOPS | 1034/919/804 TOPS |
| BF16/FP16 算力 | 486/425 TFLOPS | 547/486/425 TFLOPS |
| TF32 算力 | 243/212 TFLOPS | 273/243/212 TFLOPS |
| Vector FP16/BF16 | 54/47 TFLOPS | 60/54/47 TFLOPS |
| Vector FP32 | 27/23 TFLOPS | 30/27/23 TFLOPS |

### 2.5 AI Core / AI Vector Core 性能指标字段说明

为了进行细粒度分析，需要将模型组网中的算子一一拆解，计算算子详情中会展示 AI Core 和 AI Vector Core 性能指标字段。这些指标可帮助分析算子的计算瓶颈，通过各算子耗时占比判断应重点优化哪个算子，或通过组图优化进行优化。在 Profiling 文件（分析 skill）中，`kernel_details.csv` 记录着每张卡上算子的性能细节。

| 字段 | 说明 | 含义解读 |
| --- | --- | --- |
| aicore_time(us) | AI Core 执行时间 | 算子在 AI Core 上的实际执行时间，不含等待时间 |
| aic_total_cycles | AI Core 总周期数 | 执行总时钟周期数，可用于估算指令执行效率 |
| aic_mac_time(us) | MAC 单元耗时 | 矩阵乘单元耗时 |
| aic_mac_ratio | MAC 单元占比 | MAC 耗时/总耗时，高值表示计算密集 |
| aic_scalar_time(us) | Scalar 单元耗时 | 标量处理单元耗时 |
| aic_scalar_ratio | Scalar 单元占比 | Scalar 耗时/总耗时 |
| aic_mte1_time(us) | MTE1 耗时 | 内存传输引擎 1，从 L1 缓存读取数据 |
| aic_mte2_time(us) | MTE2 耗时 | 内存传输引擎 2，从 DDR/L2 读数据到 L1 |
| aic_mte2_ratio | MTE2 占比 | 高值表示内存带宽瓶颈，算子为 memory bound |
| aic_fixpipe_time(us) | FixPipe 单元耗时 | 数据后处理单元，负责格式转换和精度处理 |
| aic_icache_miss_rate | iCache 未命中率 | 高值表示指令缓存命中率低 |

| 字段 | 说明 | 含义解读 |
| --- | --- | --- |
| aiv_time(us) | AI Vector 执行时间 | 算子在 AI Vector Core 上的实际执行时间 |
| aiv_vec_time(us) | Vector 单元耗时 | 向量计算单元耗时 |
| aiv_vec_ratio | Vector 单元占比 | 高值表示向量计算密集 |
| aiv_scalar_time(us) | Vector Scalar 单元耗时 | 向量标量处理单元耗时 |
| aiv_mte2_time(us) | Vector MTE2 耗时 | 从 DDR/L2 读数据 |
| aiv_mte2_ratio | Vector MTE2 占比 | 高值表示内存带宽瓶颈 |
| aiv_mte3_time(us) | Vector MTE3 耗时 | 将数据写回 DDR/L2 |
| aiv_icache_miss_rate | Vector iCache 未命中率 | 向量指令缓存未命中率 |
| cube_utilization(%) | Cube 利用率 | 矩阵乘单元利用率百分比 |

## 三、Prefill 阶段推理性能影响因素分析

### 3.1 大模型推理性能及关键指标拆解：吞吐和时延

输出吞吐或端到端吞吐由系统能支持的最大并发数和推理时延（TTFT、TPOT）决定。推理性能重点需要优化显存开销以提升系统可支持的最大并发、降低端到端推理时延。本文主要针对 Prefill 阶段的 TTFT 进行拆解→分析→优化，在满足 TTFT 延迟下实现 P 端最大吞吐。

- **TTFT**（Time to First Token）：Prefill 阶段，首 Token 生成延迟；
- **TPOT**（Time Per Output Token）：Decode 阶段，每输出 Token 耗时；
- **Latency**：端到端延迟。

NPU/GPU 的显存主要由系统开销（NPU OS、HCCL Buffer size、驱动开销等）、模型权重、KVCache、激活值、显存碎片、ACLGraph 图模式等维度影响。

### 3.2 HBM 显存占用常见影响因素分析及优化思路

KVCache 的大小影响整体系统吞吐。项目中常见的权重优化主要是量化方式和 TP/PP/EP 切分；KVCache 优化主要通过量化方式（DCP 目前不常用，适合超长序列）。

| 显存组成元素 | 影响因素 | 技术手段 |
| --- | --- | --- |
| NPU OS 系统开销 | OS 版本固定开销 | — |
| NPU Driver 固定开销 | Driver 版本固定开销 | — |
| HCCL Buffer | HCCL Buffer 配置 | HCCL Buffer 配置 |
| 模型权重开销 | 量化方式 / 并行模式 | W4A8 / W8A8；TP/PP/EP；权重开销优化（如 layer sharding） |
| 动态显存开销（激活值、中间变量） | 峰值激活 / Attention backend 空间预留 | 融合算子直接消除中间 tensor、Chunked Prefill 等 |
| KV Cache | 量化方式 | KV Cache C8；DCP（减少显存开销） |
| Aclgraph 入图开销 | aclgraph 实现方式 | — |
| 内存碎片 | PTA 内存管理 | — |

#### 实际业务开销参考（Qwen3.5-35B W8A8 / TP1 / util 0.85 / MTP3，单卡 112GB 显存）

| # | 组件 | MB | GiB | 占全卡比 |
| --- | --- | --- | --- | --- |
| 1 | NPU OS / 固件 / 驱动静态预留 | 4,675 | 4.57 | 4.10% |
| 2 | 进程附属驱动开销（队列/页表等） | 744 | 0.73 | 0.60% |
| 3 | 模型权重（W8A8 主模型 + MTP 头） | 39,745 | 38.81 | 34.70% |
| 4 | KV Cache | 50,965 | 49.77 | 44.40% |
| 5 | 分配器碎片 | 205 | 0.20 | 0.20% |
| 6 | 残余常驻张量 | 164 | 0.16 | 0.10% |
| 7 | ACLGraph 图内存（32 张 decode 图） | 512 | 0.50 | 0.40% |
| 8 | CANN 运行时上下文（non-torch） | 133 | 0.13 | 0.10% |
| 9 | HCCL 通信 buffer（单卡） | 0 | 0 | 0 |
| 10 | 峰值激活（瞬态） | 2,918 | 2.85 | 2.54% |
| 11 | 空闲 | 14,628 | 14.29 | 12.75% |

### 3.3 vLLM-Ascend 请求生命周期：看 Prefill 阶段耗时组成

整个请求流程严格分层：**API Server → AsyncLLMEngine（预处理，含 tokenization）→ EngineCore：Schedule（调度和组 batch 操作）→ EngineCore：Execute（输入数据准备、主模型 Forward、后处理和采样）**。

TTFT"首字时延"由 **T_w（等待时间）+ T_s（调度执行耗时）+ T_p（NPU 执行耗时）** 三段共同决定，受请求到达速率、调度策略、Prefill 阶段计算效率与当前并发数综合影响。T_w 主要与 PRIORITY 策略下抢占有关；

- **T_s**：请求被调度进入 Prefill Model Forward 阶段的调度耗时，含 Processor → Tokenizer → Scheduler → Prepare Inputs；
- **T_p**：Prefill 阶段（前向 + KV 写入 + 采样首 token）的执行耗时，反映模型 forward 在 NPU 上的执行速度。

### 3.4 TTFT 常见影响因素及优化思路

TTFT 为首 Token 生成延迟，直接影响用户请求响应体验。主要优化方向包括调度策略、并行模式、组图方式等系统级优化，以及算子优化和集合通信等底层加速手段。

> **关键认知**：TTFT 优化不是「算子调优」单点工作，而是调度策略 × 拓扑亲和并行 × 通算融合 × 低精通信 × 大融合算子 × 量化等系统工程。注意 CPU 性能也是影响因素之一（HostBound）：Scheduler（Python 调度开销）、Prepare Inputs（H2D copy）、kernel launch（eager 模式 CPU 下发开销）等。

| 影响因素 | 优化手段 |
| --- | --- |
| Tokenization 执行时间 | fasttokenizer |
| 调度策略 | 异步调度、DP 间调度、Chunk 调度 |
| 并行模式 | DP/TP/EP/PP、SP/DCP/PCP |
| 组图方式 | flashcomm1/2/3、共享专家多流 |
| KVCache | PrefixCache、KVCache 分级池化 |
| 专家负载均衡 | EPLB |
| 量化方式 | 权重量化 / KV 量化 |
| 算子优化 | VC 融合、通算融合 |
| 集合通信 | 低精通信 / 通信算法优化、AIV/AICPU/CCU |

### 3.5 HostBound 影响因素介绍及优化思路

Hostbound 问题是指在大模型推理场景中，由于 CPU 侧处理能力不足、调度不当或资源冲突，导致算子下发、数据预处理、内存管理等 CPU 侧操作耗时过长，进而造成 NPU 算力空闲（Idle/Free）、流水线停顿、整体吞吐低于预期。核心特征是：NPU 利用率低、端到端延迟高，瓶颈存在于 Host 侧而非 Device 侧。

通常情况下，LLM 模型 prefill 阶段很少有明显的 Hostbound 问题，在小模型推理场景下比较常见。通用优化方案：流水优化、绑核优化、编译优化等。

![图1 Device Bound 模型](./images/a5-prefill-optimization/fig-11.jpg)

![图2 Host Bound 模型](./images/a5-prefill-optimization/fig-12.jpg)

通过打开 `async_npu` 连线确认，若下发连线垂直且 NPU 存在大量空白则可认定存在下发问题；通过系统视图覆盖分析的 free 占比（理想状态下 free 占比不超过 10%）确认。

![HostBound 定位（async_npu 连线）](./images/a5-prefill-optimization/fig-13.png)

![覆盖分析 free 占比](./images/a5-prefill-optimization/fig-14.png)

### 3.6 优化路径：先分析看懂模型，再「存得下 → 算得快 → 配得准」

> **优化主线：看懂模型 → 存得下（吞吐天花板）→ 算得快（时延 SLO）→ 配得准（全局最优）**

- **分析模型**（剖析结构 · 明确需求）：剖析模型结构，明确各模块计算特征与资源需求，识别潜在算子适配风险及需新增开发的算子，为显存开销计算打基础；
- **存得下**（压缩显存 · 抬高并发）：尽可能压缩权重、激活、中间态等显存占用，为 KV Cache 预留空间，抬高并发上限与吞吐天花板；
- **算得快**（优化效率 · 守住 SLO）：优化 Prefill 与 Decode 阶段执行效率，充分发挥硬件利用率，在高并发下守住时延 SLO；
- **配得准**（PD 配比 · 全局最优）：在 PD 分离架构下基于最优吞吐反算 PD 配比，实现全局最优（PD 混部场景下无需考虑配比）。

本文聚焦 Prefill 阶段"算得快"的优化。参考：稼先《【万字长文】大语言模型推理性能优化分析实践——自顶向下的方法》。

### 3.7 HY3-preview 模型架构与 KV Cache 估算

#### 模型总览

**295B Total | 21B Active | 80 Layers | GQA + MoE | MTP Layer: ~3.7B | context: 262144 | vocab_size: 120832**。从 HY3-preview 模型结构上看都是常见的算子结构，无新增算子风险。

- **GQA**（Grouped Query Attention）：num_heads=64、num_kv_heads=8、head_dim=128、qk_norm=True（64 Q-heads → 8 groups × 8 Q-heads，每组共享 1 个 K-head 和 1 个 V-head）；
- **MoE**：192 experts，每 token 激活 8 experts + 1 Shared；前 1 层 Dense FFN，后 79 层 MoE。

#### 附：HY3-preview Weight Shapes

| Module | Weight Name | Shape [out, in] | Per-Layer | ×Layers | Total |
| --- | --- | --- | --- | --- | --- |
| Embedding | embed_tokens.weight | [120832, 4096] | 494.9M | ×1 | 494.9M |
| Attention | q_proj.weight | [8192, 4096] | 33.6M | ×80 | 2.68B |
|  | k_proj.weight | [1024, 4096] | 4.2M | ×80 | 335.5M |
|  | v_proj.weight | [1024, 4096] | 4.2M | ×80 | 335.5M |
|  | o_proj.weight | [4096, 8192] | 33.6M | ×80 | 2.68B |
|  | q_norm.weight / k_norm.weight | [128] | 8.2K / 1.0K | ×80 | 655K / 82K |
| RMSNorm | input_layernorm / post_attn_layernorm | [4096] | 4.1K | ×80 | 327.7K |
| Dense FFN (L0) | gate_proj / up_proj / down_proj | [13312, 4096] / [4096, 13312] | 54.5M | ×1 | 54.5M |
| MoE (L1-79) | router.gate.weight | [192, 4096] | 0.79M | ×79 | 62.2M |
|  | experts.{i}.gate_proj ×192 | [1536, 4096] ×192 | 1205.9M | ×79 | 95.3B |
|  | experts.{i}.up_proj ×192 | [1536, 4096] ×192 | 1205.9M | ×79 | 95.3B |
|  | experts.{i}.down_proj ×192 | [4096, 1536] ×192 | 1205.9M | ×79 | 95.3B |
| Shared Expert | shared_mlp.gate/up/down_proj | [1536, 4096] / [4096, 1536] | 6.3M | ×79 | 497.0M |
| Output | norm.weight / lm_head.weight | [4096] / [120832, 4096] | 4.1K / 494.9M | ×1 | 494.9M |
| MTP Layer | eh_proj / final_layernorm / MoE DecoderLayer | [4096, 8192] 等 | ~3644M | ×1 | ~3644M |

#### KV Cache 占比计算逻辑（HY3-preview 实例估算，PP2TP4EP4）

KV Cache 可用显存计算公式：`KV Cache = total_gpu_memory × gpu_memory_utilization（0.9 默认值）− model weights − non_torch_memory − PyTorch activation peak − cudagraph_memory`。权重分配后不释放，激活值周期性分配释放依赖 PyTorch。

A5 950PR：`112GB × 0.9 = 100.8GB`，剩余 10%（11.2GB）用于固件/驱动动态波动 + 安全冗余。

> **KV Cache 可用容量计算**：KV Cache = 100.8 − 36.46（权重）− 8（激活峰值等）≈ 56.34 GB。  
> **并发路数估算（输入/输出 = 47K/400）**：单 Token（FP8）= 2×8×128×80 层 = 163.84KB；单 bs = 47.4K tokens ≈ 7.7GB；支持 batch size ≈ 56.34 / 7.7 ≈ 7 路。

权重 36.2% / 非 KV 开销 7.9% / KV Cache 55.89%。

| 模块 | 单卡显存(GB) | 备注 |
| --- | --- | --- |
| LMHead + Embedding | 0.124 | / |
| Attention (q/k/v_proj) | 0.419 | 按 Head 切分（TP4） |
| O 矩阵 (o_proj) | 0.335 | TP4PP2 切分 |
| MOE 专家（192 专家 × 79 层） | 36.2 | EP4 专家粒度，四卡分 40 层 |
| 共享专家 Shared Expert | 0.186 | / |
| FNN dense（1 层） | 0.040 | 仅 PP1 阶段 |
| 合计 weights_memory | 36.46 | 单卡权重占比 |

| 开销项 | 显存(GB) | 说明 |
| --- | --- | --- |
| NPU OS/Driver | 3.5 | 经验值 |
| 显存碎片 | 1~3 | 一般碎片不大 |
| HCCL Buffer（默认 200M × 通信域个数） | 2.0 | 通信域缓存 |
| PyTorch activation peak 激活峰值 | 2~4 | 取中值 3 |
| Aclgraph 显存预留 | 1.0 | 图模式捕获 |

### 3.8 LLM 推理 TTFT 优化分析 · 六步法

> **优化原则**：抓大放小（把耗时占比高的算子/结构专项优化）；自顶向下（顶层指标 → 定位瓶颈 → 建模估算 → profiling 对照 → 针对性优化 → 验证）；避免局部最优（不要"拿到 profiling 就开始调算子"）；关注稳态性能；有条件利用 MSModeling 仿真工具沙盘推演。

1. **顶层指标检查**：TTFT 是否达标？定位瓶颈在 T_s 还是 T_p；
2. **调度执行耗时（T_s）分析**：检查 chunk 之间是否存在调度空泡，采集调用栈判断空泡来源；
3. **NPU 执行耗时（T_p）分析**：提取 kernel_details.csv、梳理单层算子组网信息、分析算子耗时占比、输出算子列表；
4. **算子瓶颈定位**：判断 Memory / Cube / Vector / Scalar Bound，检查算子流水是否实现好，识别可融合的上下游算子；
5. **NPU 耗时针对性优化**：根据 NPU 耗时影响因素针对性优化（并行模式、专家负载、组图方式、算子优化、kvcache、集合通信、量化方式等）；
6. **验证优化效果**：重新采集 Profiling 对比、回归顶层指标验证、形成 T_s/T_p 闭环迭代。

### 3.9 vLLM 推理调度执行耗时 T_s 流程解析

调度执行部分包含：API Server → Processor → Tokenizer → Scheduler → Prepare Inputs，总耗时 `Ts = Tprocessor + Ttokenizer + Tscheduler`。

| 阶段 | 说明 | 处理事务 |
| --- | --- | --- |
| 01 Processor（请求预处理） | AsyncLLM 的 Processor 组件接收原始请求，完成协议解析与输入规范化，是请求进入推理引擎的入口 | Chat Template 应用；多模态输入处理；请求入队等待调度 |
| 02 Tokenizer（文本分词） | 将文本切分为模型可处理的 token 序列，一般是调度执行中相对耗时最长的环节，长序列场景尤为明显 | BPE/SentencePiece 分词；特殊 token 插入；词表映射 |
| 03 Scheduler（调度决策） | 根据 Token 级调度策略进行 Step 调度，生成本步执行的 SchedulerOutput，决定哪些请求进入 forward | Continuous Batching 组批；Chunked Prefill 长序列切分；KV/ Prefix Cache block 分配 |
| 04 Prepare Inputs（数据准备） | 根据 SchedulerOutput 准备模型输入张量，为 NPU Forward 下发做准备 | 张量组装；block_table 构建与 KV 索引；投机解码验证数据准备 |

> **T_s 常见瓶颈**：Tokenizer 一般是相对耗时最长的环节，可采用 FastTokens（Rust 实现的高效 Tokenizer）缩短 T_s。调度策略常用 DP 间负载均衡、Chunked Prefill、Prefix Cache、异步调度等优化。多模态输入预处理（图片/音频）也是常见耗时环节。

### 3.10 vLLM 推理主流模型 NPU 执行耗时 T_p 流程解析

模型 forward 在 PP 分片下执行，每个 PP Stage 内为 **Attention Block + MoE FFN Block** 的重复堆叠，最后经 Final Norm + LM Head 输出 Logits 采样。

- **Attention Block**：AddRmsNorm → QKV_Proj → RoPE → Attention 计算 → O_Proj → AllReduce。HY3: GQA | GLM5.1: MLA（低秩）| DS-V4: Hybrid Attn（CSA+HCA）；
- **MoE FFN Block**：AddRmsNorm → Gate（Router）→ MoEGatingTopK → MoEInitRouting → Gate_up+swiglu+gate_down，共享专家与路由专家多流并行；
- **TP 切分**：GQA 结构 QKV/O 按 Head 切到 4 卡并行；MLA 结构 head 间共享需每卡复制完整 latent；Hybrid Attn 沿稀疏 block/压缩 channel 并行；
- **EP 切分**：专家分散到 4 卡。

#### 主要优化点（对应 forward 流程）

| # | 优化点 | 说明 |
| --- | --- | --- |
| 2 | 量化精度-速度权衡 | Linear 层量化（attention 及 MoE）；低 bit 存在精度衰减需权衡 |
| 3 | Attention 计算效率 | MLA/GQA 变体多，Attention 往往优化重点（融合、量化、MFU） |
| 4 | MoE 算子协同效率 | 专家负载均衡、共享与路由专家多流、MegaMoE 大融合算子 |
| 5 | AllReduce 通信效率 | 集合通信占比约 5~10%，flashcomm 叠加低精；选择合适 CCU/AICPU/AIV |
| 6 | 计算-通信重叠 | CANN 提供大量 MC2 算子库（matmul+AG、matmul+RS 等） |
| 7 | PP Bubble 流水线气泡 | A5 整机拓扑特殊性一般需结合 PP 并行，需减少 bubble |

### 3.11 Profiling 分析 NPU 算子耗时占比及优化（无 GPU 对比）

算子级 Profiling 分析（协助工具 Mind Studio Insight）：将模型组网中的算子一一拆解，看每个算子的耗时占比，判断应重点优化哪个算子，或通过组图优化进行优化。`kernel_details.csv` 记录每张卡上算子的性能细节。以 GLM5 为例提取单层算子组网信息看单层执行耗时。

![GLM5 单层算子组网耗时分布（Mind Studio Insight）](./images/a5-prefill-optimization/fig-15.jpg)

#### 优化方向分析（根据组图算子信息看占比最高的算子）

- **算子融合**：上下游算子是否可融合（VC 融合或通算融合），减少算子执行时间；
- **计算瓶颈**：计算算子主要 bound 在 cube、vector、scalar 还是 memory？判断性能是否合理；
- **通信优化**：通信算子走 CCU、AIV 还是 AICPU？能否上低精通信；
- **MFU 优化**：耗时占比较大的算子 MFU 是否合理，明显偏低是否有优化空间（需算子专家评估）；
- **量化优化**：是否可上量化（MXFP8/MXFP4 等，确保精度平衡），这是目前常用手段。

| 判断条件 | 瓶颈类型 | 说明 |
| --- | --- | --- |
| MTE2 耗时远高于其他模块，接近算子整体耗时 | Memory Bound（访存瓶颈） | Decode 算子比较常见 |
| aic_mac_time 远高于其他模块耗时 | Cube Bound（矩阵乘瓶颈） | 计算密集型算子 |
| aiv_vec_time 远高于其他模块耗时 | Vector Bound（向量计算瓶颈） | 向量计算密集 |
| aic/aiv_scalar_time 或 ratio 过高 | Scalar Bound（标量瓶颈） | 需算子专家判断是否存在过多指令分发 |
| 算子整体耗时高于所有子模块，cube 利用率也很低 | 算子流水未实现好 | 流水线优化空间大 |

### 3.12 Profiling 分析 NPU 算子耗时（有 GPU 对比）

与 GPU 对比可直观看出每个类型算子（计算、通信）的耗时情况，哪些算子需要优化也有大概方向。备注：算子有 cube 类型、vector 类型、混合类型，可根据算力占比估算耗时。

| 算子类型 | 算力比 NPU:H20 | 耗时比 NPU:H20 | 结论 |
| --- | --- | --- | --- |
| 纯 cube/tensor | 378 : 148 ≈ 2.55 | 148 : 378 ≈ 0.39 | NPU 快 2.55× |
| 纯 vector | 47 : 96 ≈ 0.49 | 96 : 47 ≈ 2.04 | H20 快约 2× |
| 混合（cube 占比 α） | α×(148/378) + (1−α)×(96/47) |  | 取决于 α |

纯 cube/tensor 算子实测耗时比异常 → 可能 memory bound（访存瓶颈，算力未打满）或算子实现低效等；纯 vector 算子实测耗时比异常 → 同上，需排查访存或调度开销。

![NPU vs H20 BF16 算力对比（Cube / Vector）](./images/a5-prefill-optimization/fig-16.png)

## 四、Prefill 阶段性能优化方案

### 4.1 vLLM 推理方案框架 · Prefill 阶段常用特性矩阵

Prefill 阶段常见的攻关优化手段主要涉及 **vLLM Engine、modeling、CANN** 三个层面：vLLM Engine 主要涉及调度、缓存优化；modeling 涉及组图优化（需针对不同模型 layer 层修改代码）；CANN 主要有算子、通信、量化优化（主流 VC、通算融合算子在这一层实现）。一般优化难度：算子（新算子开发）> 组图 > 调度。

- **调度层**：Scheduler——DP 间负载均衡 / Chunk Prefill / 动态 chunk Prefill / CPP / DCPP / CPU 高性能模式 / tokenizer；
- **缓存层**：Cache Engine——KVCache 池化 / Prefix Cache；
- **执行层**：Executor/Worker——PP Send/Recv 异步通信；
- **模型层（vllm-ascend）**：FlashComm1/2/3、O 矩阵 allgather、Attention 前低精通信、Dispatch 前低精通信、EP 动态/静态负载均衡、PCP、PP 并行；
- **算子层（CANN）**：fused MOE、MC2 融合、GroupedMM+Swigluquant、MLAProlog+allgather、SFA 算子优化、MLA Tiling 负载均衡、量化 MatMul 与反量化算子融合、量化 kernels（w8a8c8/w4a8c8）、通信（CCU/AIV/AICPU）。

### 4.2 Prefill 阶段优化特性汇总（基于 A5 PR / vLLM）

#### （1）调度与框架层

主要是优化调度、负载、tokenizer、prefix cache、算子下发时延等。

| 优化方案 | 说明 | 优化目标 | 备注 | vLLM 参数 |
| --- | --- | --- | --- | --- |
| Chunked Prefill | 长输入按 chunk_size 切分，与 Decode 混批调度；峰值激活 O(N²)→O(C²) | ITL 吞吐；显存 | 混部提升整体吞吐；PD 分离长序列场景必开；单长请求 TTFT 可能略增；V1 默认开启 | `--enable-chunked-prefill --max-num-batched-tokens 8192` |
| 动态 Chunked Prefill | 按计算量自适应切分 chunk，均衡变长 batch 间流水空泡 | ITL 吞吐 | / | / |
| 调度策略选择 | FCFS 先到先服务 / priority 优先级队列 | 请求时延 | 按业务场景选择；priority 需请求带 priority 字段 | `--scheduling-policy {fcfs,priority}` |
| Prefix Caching | 基于哈希的块级前缀复用，命中部分跳过 KV 计算 | TTFT | 系统提示词/多轮对话/RAG 收益显著 | `--enable-prefix-caching` |
| DP 间负载均衡(DPLB) | 多 DP rank 实时负载感知，请求路由到最轻引擎；支持内部/外部 LB | 吞吐 | DP 并行场景可尝试开启；外部 LB 可接 Nginx/Ingress | `--data-parallel-size N --data-parallel-external-lb` |
| CPU 高性能模式/绑核 | 固定 CPU 最大频率、绑核、减少线程漂移，解 HostBound | 算子下发时延 | 高吞吐/Prefill 重场景必开；执行 cpu_bind_all.py -a | `CPU_AFFINITY_CONF=1` + 绑核脚本 |
| FastTokenizer | Rust/高效分词器，缩短 Ts 中 Tokenizer 耗时 | TTFT | Tokenizer 通常调度段最长环节；长序列明显 | `VLLM_USE_FASTOKENS=1` |
| PP 异步 Send/Recv | Stage 间非阻塞传递，调度为空时及时调度新请求 | TTFT；吞吐 | PP 并行场景；TP4PP4+DeepSeek-V3.1 取得约 4% 吞吐提升和 6% TTFT 降低 | vLLM 默认开启 |

#### （2）并行策略

主要是 TP/PP/CP/EP 策略分配，具体模型最优并行策略需结合现场验证。

| 优化方案 | 说明 | 优化目标 | 备注 | vLLM 参数 |
| --- | --- | --- | --- | --- |
| 张量并行 TP | 层内权重分片 + AllReduce/AllGather 通信 | 显存；TTFT | 通信密集，建议限四卡 UB FullMesh 域内 | `--tensor-parallel-size N` |
| 数据并行 DP | 将完整模型权重复制到多组独立实例/NPU，每组独立处理不同 batch，横向扩展吞吐 | 吞吐 | 每份完整模型独立跑自己的请求队列；配合 DP 负载均衡使用 | `--data-parallel-size` |
| 流水线并行 PP | 层间分片 + Send/Recv，模型按层切到多卡 | 显存 | 推理一般少用；A5 标卡跨四卡 PCIe 带宽有限时 PP 更优；单请求 TTFT 无收益（有 bubble） | `--pipeline-parallel-size N` |
| 序列并行 CP/PCP | 超长输入在序列维度切分到多卡，降低单卡激活压力 | 显存；TTFT(超长) | 32K/128K/1M 超长序列；并非所有场景有收益；DSA 结构需 DSA-CP 适配 | `--prefill-context-parallel-size N` / `--context-parallel-size N` |
| DSA-CP + zigzag | 稀疏注意力基于稀疏索引只通信选中 KV 块；zigzag 首尾交错分片均衡负载 | 通信；TTFT | 解决 CP 梯形负载递增；zigzag 待开发；PR #10060 支持 MXFP8 动态量化 | `--additional-config '{"enable_flashcomm1":true,"enable_dsa_cp":true}'` |
| 专家并行 EP | MoE 专家分散到多卡，Dispatch/Combine AlltoAll 通信 | 显存；TTFT | MoE 模型必开；一般需配合 EPLB（收益需实测） | `--enable-expert-parallel` |
| DCPP | Dynamic Chunked Pipeline Parallel，按计算量动态调 chunk 大小，消除 PP bubble | TTFT；吞吐 | PP + 变长请求场景；已合入 vllm-ascend | `--enable-dcpp --dcpp-min-chunk 4096 --dcpp-length-threshold 32768 --long-prefill-token-threshold 16384` |
| 组合并行策略 | TP4PP2EP4 / CP4PP4EP4 等组合，通信密集算子限四卡内 | 综合 | A5 标卡 8 卡推荐 PP2TP4EP4；需结合现场拓扑验证 | 组合 `--tp --pp --enable-expert-parallel` |

#### （3）显存与 KV Cache、量化

显存与 KV Cache：充分利用显存开销，主要有 PA 管理、KVCache 量化等。量化：减少显存开销、提升推理性能，但有一定精度损失（一般 <1%），是模型攻关优化重点。

| 优化方案 | 说明 | 优化目标 | 备注 | vLLM 参数 |
| --- | --- | --- | --- | --- |
| PagedAttention 分页 | 类 OS 虚拟内存的块管理，KV 按 block 分配，消除碎片 | 显存 | 所有场景默认启用，核心机制 | 自动生效（block manager） |
| 显存利用率调优 | 预分配更多 KV Cache 空间，抬高并发上限 | 显存；吞吐 | 默认 0.9；碎片严重降至 0.88；过高有 OOM 风险 | `--gpu-memory-utilization 0.9` |
| KV Cache 量化 | KV 以 FP8 存储，相对 BF16 存储体积减半 | 显存；吞吐 | 对应 WxAxC8 中的 C8；综合精度影响；需硬件支持 | `--kv-cache-dtype {fp8,fp8_e4m3,fp8_e5m2}` |
| KVCache 池化 | 集群显存/DRAM/SSD 组成分布式缓存池，跨请求/节点共享 KV | 显存；TTFT、吞吐 | 长序列、多轮对话；需配套 mooncake/memcache | vllm-ascend KVCache pool 配置 |
| KV Connector(PD 传输) | PD 分离时通过 P2P connector 传输 KV，端到端打通异构链路 | TTFT(端到端) | FlexibleConnector/mooncake；A5 与 H20 异构；KV 复用 RoCE 注意流量冲突 | `--kv-transfer-config '{"kv_connector":"...","kv_role":"..."}'` |
| FP8 量化 | 权重/激活低精度存储与计算 | TTFT；显存 | 需硬件支持 FP8（950/H20）；精度优先 W8A8C8 | `--quantization ascend` |
| MXFP8 (W8A8C8) | 每 32 元素共享 E8M0 scale，接近 BF16 精度（<0.5% 误差） | TTFT；显存 | 精度优先推荐；额外存储 ≈3.125% | `--quantization ascend` |
| MXFP4 (W4A8C8) | 4bit 权重 + FP8 激活/KV，性能摸高 | TTFT；显存 | 敏感层（lm_head/部分 Attention）保留 BF16；需分层校准 | `--quantization ascend` |
| FIA 差异化量化 | FusedInferAttentionScore：Q/K per-token-perhead 动态 FP8，V per-head 静态 FP8 | TTFT | softmax 对 QKᵀ 敏感，差异化保精度；消除中间 BF16 落盘 | vllm-ascend FIA attention 后端 |

#### （4）算子融合 / Attention 后端

在模型 forward 过程中充分利用硬件特性（vector+cube+通信）提升相关算子执行效率，是模型攻关优化重点；接入新算子一般需设置环境变量开关控制，方便代码维护。

| 优化方案 | 说明 | 优化目标 | 备注 | vLLM 参数 |
| --- | --- | --- | --- | --- |
| FlashAttention | 减少 HBM 访问，融合 QKᵀ/softmax/V | TTFT | 全场景默认启用；V1 自动选后端 | `--attention-backend {FLASH_ATTN,FLASHINFER,...}` |
| Fused MOE / MegaMoE | MoE mega kernel（大融合算子），消除 7 次框架调度开销 | TTFT；通信 | MoE 核心优化 | `--moe-backend deep_gemm_mega_moe` 或 `--enable-fused-moe` |
| MC² 通算融合 | GMM+AllGather / GMM+ReduceScatter 算子内切分多轮，计算通信流水并行 | TTFT；通信 | 总耗时 max(T通信,T计算)+拖尾；需 m mod rankSize=0 | `--additional-config '{"enable_fused_mc2":1}'` |
| GroupedMM+SwiGLUQuant 融合 | GMM(gate+up)+Dequant+SwiGLU+Quant+GMM(down)+Dequant 融合，减冗余访存 | TTFT | MoE 模型；过渡算子，优先 MOE 融合算子 | vllm-ascend 融合算子 |
| O 矩阵 AllGather | CP 场景 O 权重 AllGather 全载，省去 alltoall+reduce_scatter，可前置计算掩盖 | 通信；TTFT | 配合 CP 并行；默认生效 | vllm-ascend 组图优化 |
| SFA 算子优化 | Sparse FlashAttention，将 scalar bound 转为访存 bound | TTFT | DSA 结构；使用 DSA-CP 后非 scalar bound | vllm-ascend DSA 算子 |
| MLA Tiling 负载均衡 | 变长序列按 token 数（非 seq 条数）分核，消除长尾木桶效应 | TTFT | MLA 结构（DeepSeek）；待开发 | vllm-ascend（待开发） |
| ScatterPAKVCache | KV 写入算子，支持 NHD/HND 布局、FP8/MXFP8、非连续 block | 显存 | NHD 通用，HND 适合 decode per-head | vllm-ascend KV cache 算子 |
| 其他融合算子 | add_rms_norm_dynamic_quant / add_rms_norm_cast / GDN 等融合 | TTFT | 量化/归一化类融合，消除中间 tensor | vllm-ascend 融合算子 |

#### （5）组图优化（多流掩盖 / 低精通信等）

对"通信算子"与"计算算子"在计算图中的排布、融合、数据流向进行重组，以减少通信量、隐藏通信延迟或降低通信带宽压力。一般新模型需临时开发适配，是模型攻关优化重点；部分组图优化无显性开关（如低精）。

| 优化方案 | 说明 | 优化目标 | 备注 | vLLM 参数 |
| --- | --- | --- | --- | --- |
| FlashComm1 | AllReduce 拆分为 ReduceScatter+AllGather，AllGather 走 FP8，通信量减半 | 通信→TTFT | 通用；仅大数据量场景有优势，小并发/小数据量下 AllReduce 更优 | `VLLM_ASCEND_ENABLE_FLASHCOMM1=1` |
| FlashComm2 | O 矩阵 TP→DP 转换，All2All 替换 ReduceScatter，以存换传降低通信量 | 通信→TTFT | 配合 FC1；按模型验证收益 | vllm-ascend 组图配置 |
| FlashComm3 | 共享专家计算+Gating+Dispatch/Combine 多流并行，通算掩盖 | 通信&计算掩盖 | MoE 模型；需充分验证精度（多流时序风险），灰度+回归 | `--additional-config '{"multistream_overlap_shared_expert":true}'` |
| Attention 前低精通信 | Attention 前 AllGather 采用 FP8/MXFP8，通信量减半 | 通信→TTFT | 叠加 FC1；精度无损；无显性开关需代码组图 | vllm-ascend 组图 |
| Dispatch 前低精通信 | MoE Dispatch AllGather 量化前移至通信前，FP8 通信量减半，精度无损 | 通信→TTFT | MoE 模型；参考 PR #10749 | `--enable-dispatch-fp8` |
| 静态 EPLB | 离线采集专家热度，冗余专家部署+全局贪心装箱，分摊热点专家 | TTFT；吞吐 | 无运行时开销，行为可预测；难适应负载动态变化 | vllm-ascend 静态 EPLB 扩展 |
| 动态 EPLB | 在线采集专家热度，周期性调整专家映射，迁移热点专家 | TTFT；吞吐 | 自适应负载波动；专家迁移有额外通信/短暂延迟，需平滑因子 | `--enable-eplb` |

#### （6）通信硬件加速 / 图捕获编译优化

通信硬件加速支持 AICPU/AIV/CCU，推荐使用 CCU。图捕获/编译优化中图模式主要适合 decode 阶段，prefill 阶段使用 eager 模式。

| 优化方案 | 说明 | 优化目标 | 备注 | vLLM 参数 |
| --- | --- | --- | --- | --- |
| CCU 集合通信 | 950 片上专用集合通信处理器，offload AllGather/AllReduce/ReduceScatter，不占 AI Core | 通信 | 片上 buffer 降 HBM 压力；保序；消减 CCL buffer 拷贝 | 自动生效（HCCL+950 硬件） |
| AIV/AICPU 通信引擎 | 按消息大小/场景选执行单元：AICPU 不占计算核、适合大数据量跨机；AIV 时延低但占 Vector 核，适合小数据低时延 | 通信 | 950 通信方案；按算子特征自动/手动选择 | CANN/HCCL 层配置 |
| CUDA Graph / Aclgraph | 捕获计算图消除 Kernel 启动/调度开销 | 算子下发时延 | Decode 更有效；Prefill 变长需 piecewise | 默认开启；`--enforce-eager` 关闭 |
| Cudagraph Capture Sizes | 预捕获多档 batch size 的图，减少重新捕获 | 算子下发时延 | 按业务 batch 分布设定 | `--cudagraph-capture-sizes 1,2,4,8,...` |
| Torch.compile / Inductor | 算子融合与代码生成（部分后端完善中） | 算子执行效率 | 视硬件后端成熟度启用 | `--compilation-config '{"level":"..."}'` |

### 4.3 附：Mindstudio Agent Skills 协助性能/精度分析

Mindstudio 提供了很多关于性能/精度调优的 Skill，比如计算算子 MFU、快慢卡分析、计算瓶颈、通信瓶颈等。

| Skill | 作用 | 示例 prompt |
| --- | --- | --- |
| ascend-profiler-collect-adaption | 为训练、推理、强化学习场景适配 torch_npu.profiler 采集接口 | 帮我给这个训练框架接入 torch_npu.profiler |
| ascend-profiler-data-validation | 检查 profiling 数据是否完整、可分析 | 帮我检查这个 profiler 目录能不能进入后续分析 |
| ascend-profiler-db-explorer | 分析 Ascend profiler 数据库 | 查一下这个 db 里 TopK 算子和通信耗时 |
| ascend-cluster-fast-slow-rank-detector | 做集群快慢卡分析 | 分析这个集群 profiling 目录里的快慢卡原因 |
| ascend-msprof-analyze-cli | 做 Ascend 性能综合分析 | 用 msprof-analyze 看下这个性能瓶颈 |
| ascend-computation-analysis | 分析计算侧瓶颈 | 看这个 rank 的计算热点和融合机会 |
| ascend-communication-analysis | 分析通信侧瓶颈 | 查这个集群里通信耗时和慢卡 |
| ascend-schedule-analysis | 分析调度、下发和 Host Bound 问题 | 看看下发延迟和调度卡在哪里 |
| mindstudio-cpu-binding | 分析 CPU 绑核、NUMA 和 Host 侧瓶颈 | 排查这个多卡任务的 CPU binding 问题 |
| memory-analysis | 显存数据全链路分析（采集 + 泄漏/OOM/调优诊断） | 帮我解读这份显存数据，分析显存瓶颈 |
| op-mfu-calculator / op-mfu-profiler | 计算/采集解析算子 MFU | 按这个 shape 和耗时算 MFU |
| ascend-cluster-compare | 比对两个集群 profiling 数据，定位性能差异并输出劣化归因报告 | 比对这两个集群的性能数据，分析劣化原因 |
| ascend-prof-compare | 比对两个 Prof 数据集（GPU vs NPU / NPU vs NPU），生成 HTML 比对分析报告 | 对比优化前后这两个 prof 数据集的性能差异 |
| msagent-profiler-breakdown | 场景化拆解一步到位：场景确认 → 阶段归因 + 单次执行边界 → 报告 | 帮我按层拆解这个 profiling 数据的阶段与 step |

## 五、实践案例参考

### 5.1 HY3-preview 实践优化特性汇总

> **场景：47K 定长。开箱性能 0.5×H20 → 1.18×H20。**

| # | 优化措施 | 预估性能收益 | 参考开启方式 |
| --- | --- | --- | --- |
| 00 | 并行策略 TP4EP4PP2（现场验证最优） | / | `--tensor-parallel-size 4 --pipeline-parallel-size 2` |
| 01 | FusedInferAttentionScore 融合算子与 FP8 量化策略 | 整网预计 15%~30%；47K 场景收益 15.2% | 自动启用 FIA；量化通过 `--quantization` 识别 |
| 02 | CPU 高性能模式 | 整网预计 1~2%；47K 场景收益 <1% | `--additional-config '{"enable_cpu_binding":true}'`（默认开启）+ 离线绑核脚本 |
| 03 | Pipeline Parallelism 异步调度 + DCPP | 整网预计 10%~15%；47K 场景收益 8.4% | `--pipeline-parallel-size 2` + `VLLM_PP_SEND_OVERLAP=1` + `--enable-dcpp` |
| 04 | Flashcomm3（只开共享专家多流）+ 低精优化 | 整网预计 10%~15%；47K 场景收益 7.6% | `--additional-config '{"multistream_overlap_shared_expert":true}'` |
| 05 | FlashComm1 + 低精优化 | 整网预计 10%~15%；47K 场景收益 13% | `VLLM_ASCEND_ENABLE_FLASHCOMM1=1` |
| 06 | 静态 EPLB（验证无收益，未启用） | 整网预计 1~2%；47K 场景收益 <1% | `--additional-config '{"expert_map_path":"/path/to/eplb.json"}'` |
| 07 | MC² 融合算子、megaMOE（优化中） | 整网预计 3%~5%；47K 场景收益 1% | `--additional-config '{"enable_fused_mc2":1}'` |

### 5.2 HY3-preview 性能优化思路

1. **确定性能目标**：客户指定目标不一定合理，建议多维度求真（仿真、实测 profiling 分析可达路径、与竞品实测对比）。Prefill 阶段输入/输出 47K/1，性能目标 1.3×H20，开箱性能 0.55×H20。
2. **分析部署卡数**：A5 卡显存 112GB，可用空间 112×0.9=100.8GB；HY3-preview 295B 采用 FP8 权重 295GB；47K/1 单路 7.7GB 缓存，加上激活值、workspace 预留，4 卡无法正常运行，需最低 8 卡部署。
3. **确定并行方式**：现场组合验证并行策略 TP4EP4PP2 最优；PP 域间采用 PP2 部署，最大化标卡机型带宽利用率，四卡间采用 TP。
4. **调度耗时 T_s 优化**：PP 并行需开启异步调度减少 bubble；为减少气泡最终采用 DCPP（减少长序列 chunk 间流水空泡、均衡变长数据 batch 间流水空泡）；profiling 上无明显的 hostbound，验证 CPU 绑核无明显受益。
5. **算子耗时 T_p 优化**：MOE 模型 TP4EP4PP2 下按经验使用 FC1+低精通信、FC3 整体收益较大；根据 Kernel_detail 文件查看算子分布及耗时占比，分析其他潜在优化手段。
6. **验证收益及目标**：根据分析优化措施开发验证；Check 收益，异常需进一步分析；最终组合确认是否达成整体目标。优化过程性能优先，谨防精度掉点（需与客户对齐）。

### 5.3 算子性能优化路径分析及预估收益

#### TOP 耗时分析（Top5 算子占总耗时 85.46%）

- **FusedInferAttentionScore：占比 58.5%**（Attention 核心注意力计算）——单算子即占近 6 成，是首要优化点；
- **hcom_reduceScatter_AicpuKernel：15.2% + 5.72%**（O 矩阵之后的 RS 通信 + combine 阶段）；
- **GroupedMatmulSwigluQuantV2：3.5%**（MoE 专家 FFN，SwiGLU+量化）；
- **hcom_allGather：2.565%**（Attention 前 AG）。

#### 优化措施预估收益（整体端到端提升约 36%）

- FusedInferAttentionScore 使用 attention C8 量化：性能提升 16%；
- hcom_reduceScatter_AicpuKernel 耗时异常（由 FIA 耗时波动导致）：优化后性能提升 432%；
- Attention 前 AG 低精：提升 50%；
- combine 阶段 RS 通信尝试使用 EP 负载均衡：提升 30%。

![算子性能优化路径分析及预估收益](./images/a5-prefill-optimization/fig-17.png)

### 5.4 Flashcomm & FIA & DCPP 优化特性实测收益

在 HY3 中叠加 Flash Comm V1 和低精通信后整体性能收益如下。部署场景：MXFP8 + TP4PP2EP4 + Chunk-size=16K + 纯 Prefill + 1 并发。

| INPUT_LEN | MAX_MODEL_LEN | baseline AVG TTFT | with flashcomm(低精 AG) AVG TTFT | 加速比 |
| --- | --- | --- | --- | --- |
| 4096（4K） | 8192 | 346.40ms | 265.93ms | 30% |
| 20480（20K） | 24576 | 1685.12ms | 1334.20ms | 26% |
| 48128（47K） | 49152 | 4400.91ms | 3893.54ms | 13% |

![C8 FIA 算子耗时由 20014 → 15887：提升 26%](./images/a5-prefill-optimization/fig-18.png)

实测 DCPP 性能收益：32K 场景 mean TTFT 收益 3%；64K 场景 mean TTFT 收益 8.4%。

![DCPP 实测性能收益（32K/64K 场景）](./images/a5-prefill-optimization/fig-19.jpg)

> **说明**：验证静态 EPLB 几乎无收益，未启用；动态 EPLB 专家分析收益不大且需开发工作量，最终只开启 EP4。MC² 融合算子现场临时开发，验证后收益不大；megaMOE 算子还在开发中。现场遗留：megaMOE、MC2 算子的优化。

## 总结

本文围绕 **A5 PR 卡 + vLLM-Ascend 推理引擎**，系统性地梳理了 LLM 模型 Prefill 阶段性能优化的完整方法论：从业务场景洞察出发，分析 Prefill-Heavy 负载特性与 TTFT 核心指标；介绍 A5 硬件与组网架构；拆解 Prefill 阶段 TTFT 的耗时组成（T_w/T_s/T_p）与显存开销；最后给出覆盖调度、并行、量化、算子融合、组图、通信六大类的优化特性矩阵，并以 HY3-preview 模型为实践案例验证优化收益——**47K 定长场景开箱性能从 0.5×H20 提升至 1.18×H20**。

> 核心方法论可概括为：**看懂模型 → 存得下 → 算得快 → 配得准**，通过「顶层指标 → 定位瓶颈 → 建模估算 → profiling 对照 → 针对性优化 → 验证」的六步闭环，实现 TTFT 的系统性优化。
