---
title: "别让一张卡拖慢整个 MoE 集群：vLLM Ascend EPLB 异步负载均衡解析"
summary: "围绕 vLLM Ascend（Model Runner V2）的 EPLB 异步负载均衡，拆解 STAIR 调度、HIXL 原生 FRACTAL_NZ 单边直传、ACL Graph 算子融合与动静部署闭环，并附上 Atlas A3 单算子与 8× A5 端到端实测。"
date: 2026-12-24
author: "田馥玮"
tags: ["EPLB", "MoE", "负载均衡", "性能分析"]
cover: "images/vllm-ascend-eplb.png"
coverAlt: "关闭与开启 vLLM Ascend EPLB 的多卡负载均衡对比示意图"
featured: false
draft: false
---

在多卡部署 DeepSeek、Qwen3-MoE、GLM 等大规模 MoE（混合专家）模型时，通常会开启 **EP（专家并行）**，把成百上千个专家切分到不同 NPU 上。

但真实请求的 Token 路由天生不均匀——热门专家所在的卡算力打满，冷门专家所在的卡却大部分时间在空等。由于每层 MoE 推理都需要跨卡同步，**最慢的那张卡会拖慢整个集群**，直接拉高首字延迟（TTFT）和生成延迟（TPOT）。

**EPLB（专家并行负载均衡）** 的思路很直观：**给热门专家多配几个副本，把流量分摊到清闲的卡上**。

真要在线上跑出正收益，其实要解决三个工程问题：怎么规划布局才不会“反复横跳”、在线搬运权重怎么不卡推理、加了路由查表和负载统计怎么不拖慢静态图执行。本文基于 **vLLM Ascend（Model Runner V2 架构，兼容 vLLM v0.34.0 及主线，支持 A2 / A3 / A5 系列）**，结合图解介绍这套 EPLB 方案的核心设计与实测效果。

## 一、纯异步三平面架构：把规划、搬运和推理拆开

vLLM Ascend 直接复用上游 vLLM 的控制面（负载窗口与重排事务），在昇腾侧把系统清晰地拆成**控制面、迁移面、数据面**，全程纯异步、逐层提交：

![vLLM Ascend EPLB 纯异步三平面流水线](./images/vllm-ascend-eplb/fig2_async_three_plane.png)

* **逐层异步提交，无全局停顿**：后台线程逐层搬运权重；主线程只在 step 间隙原位刷新已完成层的路由表并提交，再通过延迟确认事件通知后台复用接收缓冲。推理过程既不会停下来等搬运，也不会读到写了一半的权重。
* **初始化即均衡**：配置了冗余专家时，启动阶段就会把冗余副本按轮询均匀分散到各个 EP 卡上（而不是堆在最后几张卡），让推理从第一步开始负载就更均匀。

## 二、核心技术设计

### 1. 默认调度策略 STAIR：防共振、防抖动、不抢主线程

相比只看平均 Token 数的贪心策略，vLLM Ascend 默认启用的 **STAIR（Statistically and Temporally Aware Incremental Rearrangement，统计与时序感知的增量重排，详见 [RFC #17506](https://github.com/vllm-project/vllm-ascend/issues/17506)）** 策略主要针对线上流量的突发性与集群拓扑做了改进：

* **协方差风险建模**：把负载窗口按时间分成多个桶（默认 64 bins），统计专家均值、方差以及**专家之间的协方差**，用分位数风险（`μ + z·σ`）评估每张卡的过载风险，避免把“经常同时变热”的两个专家放到同一张卡上。
* **双迟滞门控 + 不回退约束**：只有均衡度跌破相对阈值（默认 `0.95`）或绝对阈值（默认 `0.90`）时才触发重排，减少无意义的反复迁移；同时要求候选方案在 **Mean 和 P95 负载比** 上都不能回退。
* **拓扑限流 + 独立子进程并行求解**：支持配置单卡迁移上限和跨机迁移上限（例如设 `cross_node_transfer_limit=0` 禁止跨机搬运），本地保留的专家原地不动，优先走机内互联；各层按轮询分片到所有 Rank 的**独立常驻子进程**并行计算，避免占用主推理进程的 Python GIL。

### 2. HIXL 单边直传 + 原生 `FRACTAL_NZ` 零重排

在昇腾 NPU 上，为了配合 Cube 矩阵计算单元，许多量化格式的 MoE 权重加载后通常会转换为私有分形格式 **`FRACTAL_NZ`（简称 NZ 格式，低比特下还会派生特定 C0 变体如 `FRACTAL_NZ_C0_16`）**。如果迁移时先转成 ND、经 CPU 拷贝过去、再转回 NZ，不仅慢，还会占用大量额外资源。

![传统 CPU 中转重排 vs vLLM Ascend HIXL 原生 FRACTAL_NZ 直传](./images/vllm-ascend-eplb/fig3_hixl_nz_vs_trad.png)

* **HIXL 单边 `READ` 先落入接收缓冲（Buffer）**：接收卡直接从远端 NPU 显存单边拉取权重写入本地接收缓冲，**不经 CPU 中转、不触碰正在推理的线上权重，也无需发送卡前景推理流停下来配合**；启动时将专家权重与接收缓冲按 2 MiB 对齐合并注册，并锁定底层 Storage 防止内存变动导致注册失效。
* **原生 `FRACTAL_NZ` 保形搬运，片内拷贝至工作区即算**：各量化方法通过 `get_eplb_weight_views()` 暴露实际参与计算的权重与 Scale 视图；分配接收缓冲时改用 `torch_npu.empty_with_format` 保留源专家的 NZ 格式与 Stride（避免普通 `empty_like` 在 ACLNN 下静默退化成 ND）。待该层全部搬运完成后，主线程在 step 间隙将缓冲区的原生 NZ 数据片内拷贝到线上权重工作区（workspace）并刷新路由表，**全程无需格式转换即可送入 Fused MoE / MegaMoE 算子**。
* **全组共识 + `NzCastSpec` 降级兜底**：启动时自动探测官方 `hixl` 包或内置 `ctypes` 绑定；只要集群中任意 Rank 不可用，整组会自动切到 `torch_gloo` 并收紧未手动配置的 STAIR 迁移限额，防止 CPU 中转引发拥塞。同时借助随视图透传的统一 **`NzCastSpec`** 配方，即便走 Gloo 回退路径，也能在设备侧还原带参 C0 变体（如 A5 上的 W4A8 MXFP4）。

### 3. ACL Graph 图安全与 Gating 算子融合

昇腾上的高性能推理很依赖 **ACL Graph（静态图捕获与重放）**。为了不让 EPLB 破坏静态图、也不在热路径上引入额外开销，数据面做了两项关键优化：

* **固定形状周期路由表（零重捕、零同步）**：用一张固定大小 `[1024, E]` 的确定性设备表替代随机选副本，重排提交时仅原位异步覆写内容，**张量地址和形状保持不变，不会触发 ACL Graph 重捕，热路径也没有 `.item()` 同步**。
* **Gating + EPLB 映射算子融合**：把 Softmax / Renormalized Sigmoid 门控计算和逻辑到物理专家的查表合并进同一个算子，省去一次独立 Kernel 启动；非融合路径下则使用无全局原子操作的 Triton 算子，并在启动阶段通过 JIT 预编译消除首请求抖动。在 Atlas A3（CANN 9.2.0、NPU Graph 重放 25 次中位数，1–8,192 rows 扫描，详见 [PR #22911](https://github.com/vllm-project/vllm-ascend/pull/22911)）上，融合算子将单算子延迟降低了 **37.0%–80.7%**：

![Atlas A3 实测：MoE Gating + EPLB 映射融合算子延迟对比](./images/vllm-ascend-eplb/fig4_a3_fusion_benchmark.png)

### 4. 多量化精度与跨代昇腾硬件支持

依托量化自描述视图与 `FRACTAL_NZ` 保形搬运，EPLB 目前已支持主流精度与昇腾代际（不支持的格式如 block-wise FP8、W4A16 会在启动阶段直接报错，不会静默跑错）：

| 权重格式 | 支持状态 | 存储与搬运方式 | 适用硬件 |
| :--- | :---: | :--- | :--- |
| **BF16 / FP16** | 支持 | 直接搬运未量化权重与 Bias | A2 / A3 / A5 |
| **W8A8 / W8A8 Dynamic** | 支持 | 持久化单专家权重（支持 NZ）与 Scale（已含 NPU 回归测试） | A2 / A3 / A5 |
| **W4A8** | 支持 | 持久化单专家权重（支持 NZ）、Scale 与 Scale-Bias | A2 / A3 / A5 |
| **W4A4 / W8A8 MXFP** | 支持 | 保持原生 ND 专家张量直接搬运 | A5 |
| **W4A8 MXFP** | 支持 | 专家权重以原生 `FRACTAL_NZ` List 搬运（配 `NzCastSpec`），Scale 保持 ND | A5 |

> 注：A2 暂不支持冗余专家，需保持 `num_redundant_experts=0`；A3 与 A5 支持配置冗余专家。

### 5. 从压测到上线：动态导出与静态零开销部署

![生产落地三步闭环：摸清上限 → 动态标定导出 → 静态零开销上线](./images/vllm-ascend-eplb/fig5_dynamic_to_static.png)

此外，针对线上常见的混部与观测需求，还配套了两个实用能力：

* **PD 混部按阶段采集（`load_collection_phase`）**：专门面向 **PD 混部** 场景，支持指定只采集 `prefill`（优先优化 TTFT）、`decode`（优先优化 TPOT）或 `all` 阶段的负载（PD 分离部署本身已按阶段拆机，无需开启）。
* **内置可观测指标（`ms_metrics`）**：开启均衡度日志时直接复用归约结果上报 `avg_tokens / max_tokens / balancedness`（不引入额外集合通信），同时按层记录 HIXL 迁移专家数、请求数与字节量，方便线上评估效果。

## 三、端到端实测效果

在 **8× A5**（CANN 9.3.0 环境）单机上，我们用 **DeepSeek-V4.1-Flash（MXFP 量化 + MTP 5-token 投机推理）** 以 **DP8 / TP1 / EP8 PD 混部**形态（`FULL_DECODE_ONLY` ACL Graph）跑了 AISBench 端到端压测（16K 输入 / 1K 输出，`ignore_eos`，固定 64 并发，256 条请求全部零失败完成），对比关闭 EPLB 的基线和开启异步 EPLB（STAIR + HIXL，8 个冗余专家，`window_size=300`，`step_interval=500`）的实测表现：

![端到端实测：开启 EPLB（STAIR + HIXL）吞吐与长尾延迟全面改善](./images/vllm-ascend-eplb/fig6_e2e_a5_benchmark.png)

* **吞吐提升 7.5%**：即便在 8 卡 EP 这种较小规模下，整机总吞吐（`9,784.3 → 10,514.6 tok/s`）与输出吞吐（`562.5 → 604.5 tok/s`）同步提升 **7.5%**，256 条请求总耗时由 `466.0 s` 缩短至 `433.7 s`（**-6.9%**）。
* **均值与长尾同步改善**：TPOT 均值从 `105.6 ms` 降到 **`97.3 ms`（-7.9%）**，E2EL 均值从 `113.4 s` 降到 `104.7 s`（**-7.7%**），TTFT P90 从 `14.15 s` 降到 `13.05 s`（**-7.8%**）——开启 EPLB 没有拖慢首字响应，反而在拥堵长尾上收益明显。
* **11 轮在线迁移无明显卡顿**：压测期间后台共完成 **11 轮**权重迁移（计量前预热 5 轮），反映 Token 间最大抖动的 **ITL P99 从 `726.3 ms` 降到 `603.1 ms`（-17.0%）**，说明 HIXL 单边直传和异步逐层提交没有给推理带来停顿。

## 总结

vLLM Ascend 的 EPLB 并不是孤立地调一个均衡算法，而是把调度策略（STAIR）、单边直传（HIXL）、图安全与算子融合、原生 `FRACTAL_NZ` 保形搬运以及动静切换工具链串在了一起。

如果你想在自己的集群上试用或查看完整参数，可以参考 [vLLM Ascend EPLB 官方使用指南](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/expert_parallelism_load_balancer.html)，也欢迎到 [vLLM Ascend 社区](https://github.com/vllm-project/vllm-ascend) 提 Issue 或交流经验。
