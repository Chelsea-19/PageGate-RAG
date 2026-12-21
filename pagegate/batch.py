"""Replay a margin gate with cached page scores and count actual second-stage requests."""
import argparse
import json
import math
import sys

from .schema import normalize_page_key
from .service import handle_rerank_request
from .router import RoutingConfig, MarginGatedRouter


def check(data):
    threshold = finite(data["threshold"])
    rows = data["candidates"]
    if threshold < 0 or not isinstance(rows, list) or not rows:
        raise ValueError("invalid gate")
    scores = {}
    for row in rows:
        doc, page = row["doc_id"], row["page_id"]
        if not isinstance(doc, str) or not doc.strip() or type(page) is not int or page < 0:
            raise ValueError("invalid page")
        if normalize_page_key(doc, page) in scores:
            raise ValueError("duplicate page")
        finite(row["stage1_score"])
        scores[normalize_page_key(doc, page)] = finite(row["stage2_score"])
    calls = []

    def rerank(query, keys):
        calls.append(len(keys))
        return [scores[k] for k in keys]

    gate = MarginGatedRouter(RoutingConfig(margin_threshold=threshold))
    result = handle_rerank_request(data, router=gate, stage2_score_fn=rerank)
    return {"stage2_calls": len(calls), "pages_scored": sum(calls), "decision": result}


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=argparse.FileType("r", encoding="utf-8-sig"), default=sys.stdin)
    args = parser.parse_args()
    failed = False
    count = 0
    for count, line in enumerate(args.file, 1):
        try:
            data = json.loads(line, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)
            if not isinstance(data, dict):
                raise ValueError("expected object")
            result = check(data)
            print(json.dumps({"line": count, "result": result}, allow_nan=False))
        except (KeyError, ValueError, TypeError, IndexError, OverflowError, RecursionError):
            failed = True
            print(json.dumps({"line": count, "error": "invalid_input"}))
    return int(failed or not count)


if __name__ == "__main__":
    sys.exit(main())

