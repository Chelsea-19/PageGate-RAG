import unittest
from types import SimpleNamespace as Obj
from pagegate.adaptive import AdaptiveRouter, scored_documents, llama_nodes

class TestGate(unittest.TestCase):
    def test_calls(self):
        docs = [(Obj(metadata=dict(doc_id="d", page_id=i)), s) for i,s in [(1,2),(2,1)]]
        nodes = Obj(retrieve=lambda q: [Obj(node=d, score=s) for d,s in docs])
        for retrieve in (scored_documents(lambda q: docs), llama_nodes(nodes)):
            calls = []
            def score(query, keys):
                calls.append(query)
                return [1,2]
            for b in (0,1):
                out = AdaptiveRouter(retrieve, score, reference=[1], budget=b).search("q")
                self.assertEqual(out["status"], "ok")
                self.assertEqual(len(calls), b)

