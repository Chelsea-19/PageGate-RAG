"""Strict joint (doc_id, page_id) schemas and snapshot fingerprinting for multimodal RAG."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, Sequence


@dataclass(frozen=True)
class PageKey:
    doc_id: str
    page_id: str

    def as_tuple(self) -> tuple[str, str]:
        return (self.doc_id, self.page_id)


def normalize_page_key(doc_id: str, page_id: str | int) -> PageKey:
    """Strip only trailing .pdf (case-insensitive) and stringify page_id."""
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(f"Invalid doc_id: {doc_id!r}")
    if type(page_id) not in (str, int) or not str(page_id).strip():
        raise ValueError(f"Invalid page_id: {page_id!r}")
    return PageKey(
        doc_id=re.sub(r"\.pdf$", "", doc_id.strip(), flags=re.IGNORECASE),
        page_id=str(page_id).strip(),
    )


@dataclass(frozen=True)
class PageCandidate:
    key: PageKey
    stage1_score: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.stage1_score):
            raise ValueError("stage1_score must be finite")


@dataclass(frozen=True)
class QuerySnapshot:
    qid: str
    domain: str
    query: str
    gold_pages: frozenset[PageKey]
    candidates: tuple[PageCandidate, ...]

    def frozen_prefix(self, limit: int) -> tuple[PageCandidate, ...]:
        if limit < 1:
            raise ValueError("limit must be positive")
        return self.candidates[:limit]

    def prefix_token(self, limit: int) -> str:
        shown = [c.key.as_tuple() for c in self.frozen_prefix(limit)]
        blob = json.dumps([self.qid, self.query, shown], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "QuerySnapshot":
        qid = str(row["qid"]).strip()
        if not qid:
            raise ValueError("Missing qid")
        doc_default = str(row["doc_id"])
        gold = frozenset(normalize_page_key(doc_default, pid) for pid in row.get("gold_page_ids", []))
        seen: set[PageKey] = set()
        cands: list[PageCandidate] = []
        for item in row.get("candidates", []):
            key = normalize_page_key(str(item["doc_id"]), item["page_id"])
            if key in seen:
                raise ValueError(f"Duplicate candidate page {key} in query {qid}")
            seen.add(key)
            cands.append(PageCandidate(key=key, stage1_score=float(item["stage1_score"])))
        return cls(
            qid=qid,
            domain=str(row.get("domain", "general")),
            query=str(row["query"]),
            gold_pages=gold,
            candidates=tuple(cands),
        )
