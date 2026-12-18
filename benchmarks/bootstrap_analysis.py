"""Document-clustered paired bootstrap 95% confidence intervals across routing policies."""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Any, Mapping, Sequence


def paired_doc_clustered_bootstrap(
    per_query_a: Sequence[Mapping[str, Any]],
    per_query_b: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "strict_ndcg10",
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute document-clustered 95% bootstrap CI for mean(B - A) on matched query IDs."""
    map_a = {str(r["qid"]): r for r in per_query_a}
    map_b = {str(r["qid"]): r for r in per_query_b}
    if not map_a or map_a.keys() != map_b.keys():
        raise ValueError("Paired bootstrap requires non-empty identical query ID sets")

    clusters: dict[str, list[float]] = defaultdict(list)
    diffs: list[float] = []
    for qid in sorted(map_a):
        d = float(map_b[qid][metric_key]) - float(map_a[qid][metric_key])
        doc_id = str(map_a[qid]["doc_id"])
        clusters[doc_id].append(d)
        diffs.append(d)

    cluster_list = list(clusters.values())
    rng = random.Random(seed)
    boots: list[float] = []
    n_cl = len(cluster_list)
    for _ in range(n_boot):
        total = 0.0
        count = 0
        for _ in range(n_cl):
            grp = cluster_list[rng.randrange(n_cl)]
            total += sum(grp)
            count += len(grp)
        boots.append(total / count)
    boots.sort()

    mean_delta = sum(diffs) / len(diffs)
    ci_low = boots[int(0.025 * len(boots))]
    ci_high = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    return {
        "metric": metric_key,
        "n_queries": len(diffs),
        "n_documents": n_cl,
        "n_boot": n_boot,
        "mean_delta_b_minus_a": round(mean_delta, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
        "improved_queries": sum(1 for d in diffs if d > 1e-9),
        "regressed_queries": sum(1 for d in diffs if d < -1e-9),
        "tied_queries": sum(1 for d in diffs if abs(d) <= 1e-9),
    }
