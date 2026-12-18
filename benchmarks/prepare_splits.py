"""Document-disjoint calibration / held-out split builder with leakage verification and SHA-256 manifests."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import random
import re
from typing import Any, Mapping, Sequence


def _norm_query(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _sha256_obj(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_document_disjoint_split(
    records: Sequence[Mapping[str, Any]],
    *,
    calibration_doc_fraction: float = 0.35,
    seed: int = 2026,
    excluded_qids: set[str] | None = None,
    excluded_doc_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Split queries strictly by (domain, doc_id) so no document, page, or duplicate query crosses splits."""
    if not (0.05 <= calibration_doc_fraction <= 0.8):
        raise ValueError("calibration_doc_fraction must be in [0.05, 0.8]")

    excl_q = excluded_qids or set()
    excl_d = excluded_doc_ids or set()

    # Deduplicate normalized query strings across the entire candidate pool first.
    seen_queries: set[str] = set()
    filtered: list[dict[str, Any]] = []
    for row in records:
        qid = str(row["qid"])
        doc_id = str(row["doc_id"])
        qnorm = _norm_query(str(row["query"]))
        if qid in excl_q or doc_id in excl_d or not qnorm or qnorm in seen_queries:
            continue
        seen_queries.add(qnorm)
        filtered.append(dict(row))

    by_domain_docs: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in filtered:
        by_domain_docs[str(row["domain"])][str(row["doc_id"])].append(row)

    rng = random.Random(seed)
    calibration_rows: list[dict[str, Any]] = []
    heldout_rows: list[dict[str, Any]] = []
    domain_counts: dict[str, dict[str, int]] = {}

    for domain in sorted(by_domain_docs):
        doc_ids = sorted(by_domain_docs[domain].keys())
        rng.shuffle(doc_ids)
        n_cal_docs = max(1, round(len(doc_ids) * calibration_doc_fraction))
        if len(doc_ids) >= 2 and n_cal_docs >= len(doc_ids):
            n_cal_docs = len(doc_ids) - 1
        cal_doc_set = set(doc_ids[:n_cal_docs])
        c_rows, h_rows = [], []
        for d in doc_ids:
            if d in cal_doc_set:
                c_rows.extend(by_domain_docs[domain][d])
            else:
                h_rows.extend(by_domain_docs[domain][d])
        calibration_rows.extend(c_rows)
        heldout_rows.extend(h_rows)
        domain_counts[domain] = {
            "calibration_docs": len(cal_doc_set),
            "heldout_docs": len(doc_ids) - len(cal_doc_set),
            "calibration_queries": len(c_rows),
            "heldout_queries": len(h_rows),
        }

    # Explicit zero-leakage assertions.
    cal_docs = {str(r["doc_id"]) for r in calibration_rows}
    held_docs = {str(r["doc_id"]) for r in heldout_rows}
    cal_pages = {(str(r["doc_id"]), str(p)) for r in calibration_rows for p in r.get("gold_page_ids", [])}
    held_pages = {(str(r["doc_id"]), str(p)) for r in heldout_rows for p in r.get("gold_page_ids", [])}
    cal_qs = {_norm_query(str(r["query"])) for r in calibration_rows}
    held_qs = {_norm_query(str(r["query"])) for r in heldout_rows}

    if cal_docs & held_docs:
        raise AssertionError("Document leakage detected between calibration and held-out test")
    if cal_pages & held_pages:
        raise AssertionError("Page leakage detected between calibration and held-out test")
    if cal_qs & held_qs:
        raise AssertionError("Duplicate query leakage detected between calibration and held-out test")

    manifest = {
        "seed": seed,
        "calibration_doc_fraction": calibration_doc_fraction,
        "leakage_verified": True,
        "shared_docs": 0,
        "shared_gold_pages": 0,
        "shared_normalized_queries": 0,
        "n_calibration_queries": len(calibration_rows),
        "n_heldout_queries": len(heldout_rows),
        "n_calibration_docs": len(cal_docs),
        "n_heldout_docs": len(held_docs),
        "domains": domain_counts,
        "calibration_qids_sha256": _sha256_obj(sorted(str(r["qid"]) for r in calibration_rows)),
        "heldout_qids_sha256": _sha256_obj(sorted(str(r["qid"]) for r in heldout_rows)),
        "calibration_docs_sha256": _sha256_obj(sorted(cal_docs)),
        "heldout_docs_sha256": _sha256_obj(sorted(held_docs)),
    }
    return {
        "calibration": calibration_rows,
        "heldout_test": heldout_rows,
        "manifest": manifest,
    }
