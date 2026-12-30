"""Generate the review from a search snapshot and explicit human-readable evidence notes."""
import argparse
import json
from pathlib import Path
from .search import HERE


def cell(value):
    return str(value).replace("|", "／").replace("\n"," ")


def render(data, review):
    plan, trace, records = data["plan"], data["trace"], data["records"]
    if plan["project"] != review.get("project"):
        raise ValueError("Review and search describe different projects")
    observed = {a["url"]:a for a in records}
    counts = [n for t in trace for n in t["sources"].values()]
    fetched = sum(v for v in counts if isinstance(v,int))
    failures = sum(not isinstance(v,int) for v in counts)
    notes = review.get("notes",[])
    features = set(review.get("features",[]))
    full = [n[0] for n in notes if features and features.issubset(n[4])]
    matched = sum(n[1] in observed for n in notes)
    lead = [f"# {plan['project']} 相关进展综述", "", "## 研究问题", "", plan["topic"], "", plan["idea"], "",
            f"检索日期为 {data['date']}。Agent 进行了 {len(trace)} 轮检索，从 arXiv 和 Crossref 返回的 {fetched} 条记录中按规范化题名合并出 {len(records)} 条候选。接口失败 {failures} 次。题名合并可能遗漏改名版本，也可能合并同名条目。",
            "",f"下文逐项对照 {len(notes)} 项资料，其中 {matched} 项的链接与检索快照直接匹配，另有 {len(notes)-matched} 项来自定向补检。候选数不等于精读数。", "",
            "## 哪些已有工作改变了方案？",""]
    lead += [f"{i}. {s}" for i,s in enumerate(review.get("steps",[]),1)]
    lead += ["","## 文献与专利对照","","| 方法或公开文本 | 已经解决的部分 | 本项目的区别与限制 | 线索来源 |","|---|---|---|---|"]
    for label,url,method,gap,_ in notes:
        src = "第 "+"、".join(map(str,observed[url]["steps"]))+" 轮" if url in observed else "定向补检"
        lead.append(f"| [{cell(label)}]({url}) | {cell(method)} | {cell(gap)} | {src} |")
    lead += ["",review.get("patent",""),"","## 可检验的区别","","本次检查的组合为“"+"、".join(review.get("features",[]))+"”。"]
    if full:
        lead += ["已标出完整重合的资料，需要修改方案或进一步核实："+"、".join(full)+"。"]
    elif notes and features:
        lead += ["在上述已核对资料中，未发现单份材料同时描述全部环节。尚未标注的细节可能存在于全文或其他专利中，不能据此断言全球首创或足以授权。"]
    else:
        lead += ["尚未补齐对照记录，暂不判断重合程度。"]
    lead += ["",review.get("tests",""),"","## Agent 怎么决定下一步？","",
             "先逐个覆盖研究方向。同等检索次数下，优先补查命中量较少的方向。每轮记录选择前的候选数与新增题名。接口报错与零返回分开计数。下表由检索日志生成。","",
             "| 轮次 | 目标 | 此前命中 | 查询词 | arXiv | Crossref | 新增 |","|---:|---|---:|---|---:|---:|---:|"]
    for t in trace:
        s = t["sources"]
        lead.append(f"| {t['step']} | {t['gap']} | {t['before']} | {cell(t['query'])} | {cell(s['arxiv'])} | {cell(s['crossref'])} | {t['added']} |")
    lead += ["","## 还要优先复核哪些文献？","",
             "从尚未进入对照表的候选中，按命中方向数量降序排列。关键词仅表示检索线索，不能证明作者采用了对应技术。",""]
    exclude = {n[1] for n in notes}
    pending = [r for r in records if len(r["matches"]) >= 2 and r["url"] not in exclude]
    for r in pending[:5]:
        lead.append("- [{}]({})。命中{}。".format(cell(r["title"]),r["url"],"、".join(r["matches"])))
    if not pending:
        lead += ["本轮未留下命中两个或更多方向的候选，可扩充关键词后再查。"]
    lead += ["","[检索计划](plan.json) · [运行快照](snapshot.json) · [逐篇核读记录](review.json) · [生成程序](report.py)",
             "","生成方式为检索程序自动规划、调用接口、归并和统计，再结合逐篇核读记录生成综述。技术判断取自核读记录。算法不会把未命中的关键词解释成不存在相关工作。"]
    return "\n".join(lead)+"\n"


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--snapshot",type=Path,default=HERE/"snapshot.json")
    p.add_argument("--review",type=Path,default=HERE/"review.json")
    p.add_argument("--out",type=Path,default=HERE/"report.md")
    args=p.parse_args()
    data=json.loads(args.snapshot.read_text(encoding="utf-8"))
    review=json.loads(args.review.read_text(encoding="utf-8"))
    result=render(data,review)
    args.out.write_text(result,encoding="utf-8")
    print(result.split("## 哪些")[0])
