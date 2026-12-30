import unittest
from .search import choose, observe
from .report import render


class AgentTest(unittest.TestCase):
    def test_choose_responds_to_actual_coverage(self):
        plan={"queries":[["A","q1"],["B","q2"],["C","q3"],["C","q4"]]}
        docs={"paper":{"matches":{"B":["time"]}}}
        self.assertEqual(choose(plan,docs,["q1"]),["C","q3"])
        self.assertEqual(choose(plan,{},["q1"]),["B","q2"])

    def test_title_merge_keeps_source_and_terms(self):
        docs={}
        g={"A":["repair"],"B":["budget"]}
        observe(docs,("Study: Repair",2026,"https://a",""),g,"arxiv",1)
        observe(docs,("study repair",2026,"https://b","Budget"),g,"crossref",2)
        self.assertEqual(len(docs),1)
        self.assertEqual(set(docs["studyrepair"]["matches"]),{"A","B"})
        self.assertEqual(docs["studyrepair"]["steps"],[1,2])

    def test_overlap_and_errors(self):
        plan={"project":"X","idea":"idea","topic":"test"}
        step={"step":1,"gap":"A","before":0,"query":"query","added":0,
              "sources":{"arxiv":"timeout","crossref":0}}
        snap={"plan":plan,"trace":[step],"records":[],"date":"2026-12-30"}
        rev={"project":"X","features":["A"],"notes":[["match","https://a","method","gap",["A"]]]}
        txt=render(snap,rev)
        self.assertIn("接口失败 1 次",txt)
        self.assertIn("完整重合",txt)
        rev["notes"]=[]
        self.assertIn("暂不判断",render(snap,rev))
