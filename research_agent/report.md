# LatentTSF 相关进展综述

## 研究问题

传感器尖峰干扰下，怎样用有限修改次数保护多步预测？

在逐时刻编码器与共享 DLinear 之间，用单小时编码增量和时间响应列计算反事实预测，按解码后的变化选择有限个修复点。

检索日期为 2026-12-30。Agent 进行了 8 轮检索，从 arXiv 和 Crossref 返回的 210 条记录中按规范化题名合并出 162 条候选。接口失败 0 次。题名合并可能遗漏改名版本，也可能合并同名条目。

下文逐项对照 13 项资料，其中 4 项的链接与检索快照直接匹配，另有 9 项来自定向补检。候选数不等于精读数。

## 哪些已有工作改变了方案？

1. 最初考虑用插值清除尖峰。变压器数据清洗专利表明，异常识别与修复已经是成熟方向。
2. 第 3 轮找到了 Akane。它已设置清洗成本，不能将限制修改次数作为独立创新。COMET 也已经考虑下游任务和清洗顺序。
3. 第 4 轮的 ForecastCF 和 ConTex 说明，改变历史输入观察未来预测也有先例。于是把差异缩到单次预测内的快速计算和排序标准。
4. 保留一条可检验的假设。在相同候选与修改次数下，通过响应列和编码差计算解码后的影响，是否比按读数偏差排序更能降低预测漂移？

## 文献与专利对照

| 方法或公开文本 | 已经解决的部分 | 本项目的区别与限制 | 线索来源 |
|---|---|---|---|
| [LatentTSF](https://arxiv.org/abs/2602.00297) | 作者逐时刻编码并在隐空间预测。论文第 5.7 节还测试了高斯噪声和随机缺失。 | 保留作者的编码器和预测器，在预测时另行选择需要修复的历史时刻。 | 第 1、6 轮 |
| [DLinear](https://arxiv.org/abs/2205.13504) | 基于趋势与剩余分量的两条线性映射提供了可分解的预测结构。 | 共享时间权重是计算增量的条件。线性分解本身属于已有方法。 | 定向补检 |
| [RobustTSF](https://arxiv.org/abs/2402.02032) | 研究受异常污染的训练集，分析损失与样本鲁棒性。 | 这里固定模型参数，只处理推理输入。 | 定向补检 |
| [robLSTM](https://arxiv.org/abs/2612.07475) | 将稳健标准化、Huber 损失和基于一步预测的迭代清洗结合。 | 本实验不交替训练与清洗。需要承认利用预测进行清洗已有先例。 | 定向补检 |
| [MTCSC](https://arxiv.org/abs/2411.01214) | 用多变量速度约束和尽量少改动的目标处理错误。 | 尽量少改动已有人研究。这里的 K 是外部给定的硬上限。 | 定向补检 |
| [Akane](https://doi.org/10.1145/3654993) | 以有限清洗成本为条件，降低时间序列的困惑度，并讨论预算选择。 | 已有明确的成本约束。区别在于按下游预测变化选点。 | 第 3 轮 |
| [COMET](https://www.openproceedings.org/2025/conf/edbt/paper-152.pdf) | 根据清洗成本及其对机器学习性能的影响，逐步推荐优先清洗的特征。 | 成本与下游任务相结合也已有工作。这里对单个历史窗口的一小时做闭式更新。 | 定向补检 |
| [TimeInf](https://arxiv.org/abs/2407.15247) | 利用影响函数评估时间点对预测的贡献，并用于异常检测。 | 本项目直接替换候选读数并计算模型输出变化，不对训练过程求影响函数。 | 定向补检 |
| [ForecastCF](https://arxiv.org/abs/2310.08137) | 用梯度寻找能够将预测带入指定目标区间的输入扰动。 | 本实验没有期望的未来区间。替换值由相邻历史读数确定，首先比较各次替换对输出的影响。 | 第 4 轮 |
| [ConTex](https://arxiv.org/abs/2606.18049) | 学习可跨样本复用的干预策略，用于生成预测反事实。 | 这里不训练干预策略，直接使用已训练模型的时间响应。 | 第 4 轮 |
| [CN111522804A](https://patents.google.com/patent/CN111522804A/zh) | 按关联规则与密度聚类区分传感器异常和设备状态异常，再进行小波神经网络修正。 | 本实验只对合成尖峰验证响应。不能认定真实告警是传感器错误。 | 定向补检 |
| [CN113591401B](https://patents.google.com/patent/CN113591401B/zh) | 对变压器信号分解，识别残差异常，再用支持向量回归重构。 | 两者都处理变压器数据。本文分解的是预测器时间响应，候选用历史相邻点插值。 | 定向补检 |
| [CN121636481A](https://patents.google.com/patent/CN121636481A/zh) | 把清洗成本和分析模型放在一起，为输入数据输出多套策略和模型方案。 | 本项目只有一套固定预测器。成本体现为每个历史窗口最多改动 K 个值。 | 定向补检 |

Google Patents 中英文补检词包括“变压器 状态监测 异常数据 清洗”“成本 分析模型 数据清洗”“时间序列 反事实 预测 修复 排序”及“sensor spike data correction forecast impact”。对照以公开摘要与方法描述为主，未做逐项权利要求判定。

## 可检验的区别

本次检查的组合为“修复预算、单点反事实、共享时间矩阵的外积更新、解码后排序”。
在上述已核对资料中，未发现单份材料同时描述全部环节。尚未标注的细节可能存在于全文或其他专利中，不能据此断言全球首创或足以授权。

当 K 相同，分别对比幅度、时间权重、隐状态变化与解码后影响。无修改和不限次数的全修复只作参考。用真实未来计算预测误差，用未额外污染时的同模型输出计算预测漂移。详情见[实验报告](../report.md)。

## Agent 怎么决定下一步？

先逐个覆盖研究方向。同等检索次数下，优先补查命中量较少的方向。每轮记录选择前的候选数与新增题名。接口报错与零返回分开计数。下表由检索日志生成。

| 轮次 | 目标 | 此前命中 | 查询词 | arXiv | Crossref | 新增 |
|---:|---|---:|---|---:|---:|---:|
| 1 | 潜状态预测 | 0 | latent time series forecasting | 16 | 16 | 27 |
| 2 | 线性预测器 | 0 | DLinear time series forecasting | 16 | 16 | 20 |
| 3 | 修复预算 | 0 | budget constrained data cleaning time series | 16 | 16 | 31 |
| 4 | 反事实影响 | 5 | counterfactual time series forecasting | 16 | 16 | 24 |
| 5 | 时序修复 | 13 | time series data repair outliers | 0 | 16 | 14 |
| 6 | 潜状态预测 | 6 | LatentTSF latent states forecasting | 1 | 16 | 12 |
| 7 | 修复预算 | 18 | data repair budget downstream machine learning | 16 | 16 | 32 |
| 8 | 线性预测器 | 20 | DLinear time series forecasting explanation | 1 | 16 | 2 |

## 还要优先复核哪些文献？

从尚未进入对照表的候选中，按命中方向数量降序排列。关键词仅表示检索线索，不能证明作者采用了对应技术。

- [Beyond MSE: Ordinal Cross-Entropy for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2511.10200)。命中线性预测器、时序修复、反事实影响。
- [A Self-supervised Approach to Hierarchical Forecasting with Applications to Groupwise Synthetic Controls](https://arxiv.org/abs/1906.10586)。命中线性预测器、反事实影响。
- [Challenges of Explainability in Continual Learning for Time Series Forecasting](https://arxiv.org/abs/2607.19382)。命中线性预测器、反事实影响。
- [Lightweight Wrappers for Adapting Time Series Foundation Models to Regional Drought Forecasting](https://arxiv.org/abs/2607.17511)。命中反事实影响、修复预算。
- [MSMixer: Learned Multi-Scale Temporal Mixing with Complementary Linear Shortcut for Long-Term Time Series Forecasting](https://arxiv.org/abs/2605.02689)。命中线性预测器、反事实影响。

[检索计划](plan.json) · [运行快照](snapshot.json) · [逐篇核读记录](review.json) · [生成程序](report.py)

生成方式为检索程序自动规划、调用接口、归并和统计，再结合逐篇核读记录生成综述。技术判断取自核读记录。算法不会把未命中的关键词解释成不存在相关工作。
