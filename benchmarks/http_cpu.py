"""Run from repository root with python -m benchmarks.http_cpu MODEL_DIR."""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from sklearn.feature_extraction.text import TfidfVectorizer
from pagegate.adaptive import AdaptiveRouter, TextCrossEncoder
from pagegate import PageCandidate, normalize_page_key, compute_stage1_margin


def main(path):
    torch.set_num_threads(1)
    texts = ["return policy refund deadline", "delivery cost tracking shipping", "billing invoice payment card",
             "cancel a subscription", "change account password", "update billing address", "refund for late delivery",
             "export invoice history", "order cancellation deadline", "reset password by email"]
    docs = {normalize_page_key("help", n): t for n, t in enumerate(texts)}
    vec = TfidfVectorizer()
    matrix = vec.fit_transform(texts)

    def retrieve(q):
        scores = (matrix @ vec.transform([q]).T).toarray().ravel()
        return sorted((PageCandidate(k, float(x)) for k, x in zip(docs, scores)),
                      key=lambda p: -p.stage1_score)[:4]

    model = TextCrossEncoder(path, docs)
    calibration = ["policy", "shipping", "late refund", "address", "billing payment", "invoice",
                   "email password", "deadline", "delivery cost", "account"]
    ref = [compute_stage1_margin(retrieve(q)) for q in calibration]
    queries = ["late delivery", "invoice payment", "password", "refund", "shipping tracking",
               "cancel subscription", "order deadline", "change address", "invoice export", "delivery"]
    app = FastAPI()
    routers = {str(b): AdaptiveRouter(retrieve, model, reference=ref, budget=b) for b in (0, 0.2, 1)}

    @app.post("/search")
    def search(payload: dict):
        return routers[payload["budget"]].search(payload["q"])

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("Server exited")
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]

    def run(q):
        start = time.perf_counter()
        request = Request(f"http://127.0.0.1:{port}/search", json.dumps(dict(q=q, budget=b)).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=30) as response:
            item = json.load(response)
        assert item["status"] == "ok", item
        return (time.perf_counter() - start) * 1000, item["rerank_triggered"]

    rows = []
    try:
        for b in routers:
            for q in queries:
                run(q)
            for concurrency in (1, 4):
                with ThreadPoolExecutor(concurrency) as pool:
                    start = time.perf_counter()
                    elapsed, calls = zip(*pool.map(run, queries * 5))
                    seconds = time.perf_counter() - start
                rows.append(dict(budget=float(b), concurrency=concurrency, n=len(calls), calls=sum(calls),
                                 p50_ms=round(float(np.median(elapsed)), 2),
                                 p95_ms=round(float(np.percentile(elapsed, 95)), 2),
                                 qps=round(len(calls) / seconds, 2)))
    finally:
        server.should_exit = True
        thread.join(5)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])

