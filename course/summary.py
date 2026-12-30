"""Generate an offline experiment view directly from the run files."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean
from .train import ROOT


def csv_rows(folder,name):
    with (folder/name).open(encoding="utf-8",newline="") as handle:
        return list(csv.DictReader(handle))


def build(folder):
    base = csv_rows(folder,"baselines.csv")
    robust = csv_rows(folder,"robustness.csv")
    bench = json.loads((folder/"benchmark.json").read_text(encoding="utf-8"))
    if len(base)!=12 or len(robust)!=168:
        raise ValueError("This view needs the complete 2-dataset, 3-seed run")
    names = ("ETTh1","ETTh2")
    def avg(rows,field,**filters):
        values=[float(r[field]) for r in rows if all(r[k]==v for k,v in filters.items())]
        if len(values)!=3:
            raise ValueError(filters)
        return mean(values)
    def table(header, rows):
        return "<table><thead><tr>"+"".join("<th>"+s+"</th>" for s in header)+"</tr></thead><tbody>"+"".join(
            "<tr>"+"".join("<td>"+s+"</td>" for s in row)+"</tr>" for row in rows)+"</tbody></table>"
    def page(num,title,subtitle,body,foot):
        return f'<section id="s{num}"><div class="top">LatentTSF　 /　 变压器传感器预测实验<span>CPU　 /　 {num:02d}</span></div><h1>{title}</h1><p>{subtitle}</p>{body}<footer>{foot}</footer></section>'
    rows=[]
    for ds in names:
        a,b=[avg(base,"mse",dataset=ds,mode=m) for m in ("raw","latent")]
        c,d=[avg(base,"mae",dataset=ds,mode=m) for m in ("raw","latent")]
        rows.append([ds,f"{a:.6f}",f"{b:.6f}",f"{(1-b/a):.2%}",f"{c:.6f}",f"{d:.6f}"])
    table1=table(["数据集","直接预测 MSE","隐状态 MSE","MSE 降幅","直接预测 MAE","隐状态 MAE"],rows)
    log = (folder/"training.log").read_text(encoding="utf-8").splitlines()
    details = "\n".join(s for s in log if s.startswith("TEST") or s.startswith("PyTorch"))
    first=page(1,"两组数据上，隐状态预测的平均误差更小",
        "用 720 小时预测后续 96 小时。每组 2,785 个测试窗口，7 个通道。表中对种子 42、43、44 取平均。",
        table1+"<h2>训练程序输出中的测试结果</h2><pre>"+escape(details)+"</pre>",
        "数据来自 baselines.csv 与 training.log。MSE 与 MAE 均在按训练集标准化后的空间计算。")
    rows=[]
    for label,scene in (("4σ","weak"),("8σ","strong"),("混合","mixed")):
        for ds in names:
            def v(m,key):
                return avg(robust,key,dataset=ds,scenario=scene,method=m)
            x,y=[v(m,"drift") for m in ("amplitude","impact")]
            a,b=[v(m,"mse") for m in ("amplitude","impact")]
            rows.append([ds+"　"+label,f"{x:.7f}",f"{y:.7f}",f"{(1-y/x):.2%}",f"{a:.6f}",f"{b:.6f}",f"{(1-b/a):.2%}"])
    table2=table(["数据与扰动","幅度法漂移","影响法漂移","漂移降幅","幅度法 MSE","影响法 MSE","MSE 降幅"],rows)
    table3=table(["数据集","候选数","批量重跑","增量计算","分数最大绝对差","前四名"],[
        [r["dataset"],str(r["candidates"]),f"{r['rerun_ms']:.3f} ms",f"{r['update_ms']:.3f} ms",
         f"{r['max_abs_diff']:.2e}","一致" if r["top4_equal"] else "不一致"] for r in bench])
    second=page(2,"只修 4 个点，预测会改变多少？",
        "每个历史窗口加入 12 处人工尖峰。漂移的参照是同一模型未额外污染时的输出，MSE 的参照是真实未来。",
        table2+"<h2>12 个候选的评分耗时</h2>"+table3,
        "数据来自 robustness.csv 与 benchmark.json。计时为单线程 CPU、种子 42 的首窗口，预热 10 次后记录 100 次中位数。")
    trace=(folder/"agent.log").read_text(encoding="utf-8").splitlines()
    logs=[json.loads(a) for a in trace if a.strip()]
    tab=table(["检索方向","检索词","arXiv","Crossref","新增题名"],[[str(a['step'])+'　'+a["gap"],escape(a["query"]),str(a["sources"]["arxiv"]),str(a["sources"]["crossref"]),str(a["added"])] for a in logs])
    tests=(folder/"tests.log").read_text(encoding='utf-8').strip()
    third=page(3,"文献检索与回归测试",
        f"程序按未覆盖方向和候选数量安排查询。共检索 {len(logs)} 轮，合并后得到 {sum(i['added'] for i in logs)} 条候选。",
        tab+"<h2>单元测试实际输出</h2><pre class='small'>"+escape(tests)+"</pre>",
        "原始记录见 agent.log 与 tests.log。文献与专利的逐项对照见 research_agent/report.md。")
    return """<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><title>LatentTSF 实验结果</title>
<style>*{box-sizing:border-box}body{margin:0;background:#ecf2f4;color:#112e41;font:18px 'Microsoft YaHei',sans-serif}
section{margin:0 auto 25px;width:min(1320px,100%);padding:35px 50px 28px;background:white;page-break-after:always}
.top,footer{font-size:16px;color:#526779}.top{font-weight:bold;color:#09756c}.top span{float:right}
h1{font-size:35px;margin:13px 0}p{line-height:1.6;margin:0 0 22px}table{font:18px 'Microsoft YaHei',sans-serif;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:11px 13px;text-align:right;border-bottom:1px solid #d6e3e8}
th{color:#fff;background:#10344b;font-size:17px}td:first-child,th:first-child{text-align:left}td:nth-child(4){font-weight:bold;color:#006f65}
tr:nth-child(even){background:#eff7f7}h2{font-size:22px;margin:22px 0 12px}pre{padding:22px 30px;color:#f0fffd;font:18px/1.48 Consolas,monospace;background:#112f42;overflow:auto;margin:0}
.small{font-size:16px;line-height:1.35}#s3 td,#s3 th{font-size:15px;padding:7px 11px}#s3 td:nth-child(2),#s3 th:nth-child(2){text-align:left}
footer{margin-top:18px;line-height:1.5}section:target{display:block}body:has(:target) section:not(:target){display:none}
@media(max-width:920px){section{overflow:auto;padding:1rem}td,th{white-space:nowrap}h1{font-size:26px}.top span{display:none}}
</style>""" + first+second+third+"</html>\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dir",type=Path,default=ROOT/"evidence")
    folder=p.parse_args().dir
    (folder/"run.html").write_text(build(folder),encoding="utf-8")
    print("Saved",folder/"run.html")
