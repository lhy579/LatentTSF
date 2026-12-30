# 文献检索 Agent

这个程序把 [台大机器学习 2026 春季 HW2](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php) 的 Agent 实践思路用于本课的文献检索。它使用**基于规则的规划器**。默认不使用付费模型，也不会将本地数据集或班级登记表上传到检索服务。

## 从项目根目录运行

只需 Python 3.11 标准库。用保存的真实检索记录重新生成课程综述，适合答辩现场演示。

```bash
python -m research_agent.report
python -m unittest -v research_agent.test_agent
```

重新联网检索并写入独立文件。两次执行之间，接口返回的记录可能变化。

```bash
python -m research_agent.search
python -m research_agent.report --snapshot research_agent/latest.json --out research_agent/latest.md
```

## 怎么跟 Agent 一起找创新点

1. 先改 [plan.json](plan.json)。写出问题、候选机制、技术方向和各方向的备选查询词。对照相邻技术，刻意找可能否定自己设想的文献。
2. 运行 `search`。程序优先去没有检索过的方向，次数相同时优先去已有线索较少的方向。它将问题转换成 arXiv 和 Crossref 的检索参数，读取题名及可用摘要，再按规范化题名合并。成功返回 0 篇和访问错误有不同的日志。达到轮数上限或没有新词后停止。
3. 查看 [snapshot.json](snapshot.json) 里的 `trace` 和 `records`。其中 `steps` 是命中轮次，`matches` 是命中的词，单个匹配词不足以证明文章真的有这项方法。只保存检索元数据、关键词和来源，不保存摘要全文。
4. 打开候选原文，再按相关术语定向补查专利及近邻论文。把经核实的内容写进 [review.json](review.json) 的 `notes`，依次是简称、网址、公开内容、区别和已核实具备的特征。空数组只表示还未标上该特征。将取舍和具体实验写进 `steps` 和 `tests`。换项目时需同时更换这份记录。
5. 运行 `report`。程序按 URL 对齐检索与核读结果，对比已标注特征。如出现一条包含全部特征的记录，会提示重新核实方案。没有核读记录时会保持未决。还会列出跨方向的候选作为下一轮复核清单。

## 怎么核验

在这次 [综述](report.md) 中，先检查第 3 轮找到的 Akane 和第 4 轮找到的 ForecastCF。前者已有清洗成本约束，后者已有预测反事实方法。再结合定向补检的 COMET，查看为什么将问题改成了“如何用已有模型的时间响应，快速判断改一处读数对 96 小时预测的影响”。这是检索结果推动方案变化的具体例子。

自动部分包括工具选择后的查询规划、联网调用、去重、方向覆盖统计、冲突检查和 Markdown 汇编。论文核读、专利补检和实验方案判断由研究者完成。程序没有替代全文检索与专家判断的能力。
