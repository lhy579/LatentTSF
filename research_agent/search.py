"""Closed-loop retrieval with observable actions. No API key or LLM required."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent


def clean(text):
    return re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", text)).strip()


def fetch(url):
    req = Request(url, headers={"User-Agent": "LatentTSF-course-literature-reader/1.0"})
    with urlopen(req, timeout=18) as stream:
        return stream.read()


def arxiv(query):
    parts = re.findall(r"[a-zA-Z0-9]+", query.lower())
    core = [w for w in parts if w not in ("time","series","forecasting","data","observations")]
    clause = 'all:"time series" AND ' if "time series" in query else ""
    expr = clause + " AND ".join("all:"+w for w in core[:2])
    if "forecasting" in parts and "forecasting" not in expr:
        expr += " AND all:forecasting"
    url = "https://export.arxiv.org/api/query?" + urlencode(
        dict(search_query=expr or "ti:forecasting", max_results=16, sortBy="relevance"))
    root = ET.fromstring(fetch(url))
    for e in root.findall("{*}entry"):
        uid = e.findtext("{*}id","").split("/abs/")[-1]
        if not re.match(r"\d{4}\.\d{4,5}", uid):
            continue
        link = "https://arxiv.org/abs/" + re.sub(r"v\d+$", "", uid)
        yield clean(e.findtext("{*}title","")), e.findtext("{*}published","")[:4], link, clean(e.findtext("{*}summary",""))


def crossref(query):
    url = "https://api.crossref.org/works?" + urlencode(
        {"query.title":query, "rows":16, "select":"title,DOI,issued,abstract"})
    for i in json.loads(fetch(url))["message"]["items"]:
        if i.get("title") and i.get("DOI"):
            year = str(i.get("issued",{}).get("date-parts",[[""]])[0][0])
            yield clean(i["title"][0]), year, "https://doi.org/"+i["DOI"], clean(i.get("abstract",""))


def choose(config, docs, tried):
    """Explore all facets first, then spend remaining actions on sparse evidence."""
    used = [g for g,q in config["queries"] if q in tried]
    def need(item):
        group = item[0]
        hits = sum(group in d["matches"] for d in docs.values())
        return (used.count(group), hits)
    choices = [v for v in config["queries"] if v[1] not in tried]
    return min(choices, key=need) if choices else None


def observe(docs, record, groups, source, step):
    title, year, url, summary = record
    key = re.sub("[^a-z0-9]","",title.lower())
    if not key:
        return
    text = (title+" "+summary).lower()
    matches = {g:[w for w in words if w in text] for g,words in groups.items()}
    item = docs.setdefault(key,dict(title=title,year=year,url=url,matches={},sources=[],steps=[]))
    for g,terms in matches.items():
        if terms:
            item["matches"][g] = sorted(set(item["matches"].get(g,[])+terms))
    if source not in item["sources"]:
        item["sources"].append(source)
    if step not in item["steps"]:
        item["steps"].append(step)


def search(config, out):
    docs, tried, trace = {}, [], []
    last = 0
    for step in range(1,config["rounds"]+1):
        action = choose(config,docs,tried)
        if not action:
            break
        group, query = action
        tried.append(query)
        log = dict(step=step, gap=group, before=sum(group in d["matches"] for d in docs.values()),
                   query=query, sources={})
        size = len(docs)
        for tool in (arxiv,crossref):
            if tool is arxiv:
                time.sleep(max(0,3.1-(time.monotonic()-last)))
                last = time.monotonic()
            try:
                batch = list(tool(query))
                log["sources"][tool.__name__] = len(batch)
                for row in batch:
                    observe(docs,row,config["groups"],tool.__name__,step)
            except (OSError, ValueError, KeyError, ET.ParseError) as exc:
                log["sources"][tool.__name__] = str(exc)[:120]
        log["added"] = len(docs)-size
        trace.append(log)
        print(json.dumps(log,ensure_ascii=False), flush=True)
        if docs:
            snapshot = dict(date=dt.date.today().isoformat(),plan=config,trace=trace,
                            records=sorted(docs.values(),key=lambda a:(-len(a["matches"]),a["title"])))
            out.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if not docs:
        raise RuntimeError("No live evidence. Check network or replay the included snapshot.")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--plan",type=Path,default=HERE/"plan.json")
    p.add_argument("--out",type=Path,default=HERE/"latest.json")
    a=p.parse_args()
    search(json.loads(a.plan.read_text(encoding="utf-8")),a.out)
