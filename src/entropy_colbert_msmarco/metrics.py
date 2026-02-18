from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple


def _dcg(relevances: Sequence[int]) -> float:
    return sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(relevances))


def per_query_metrics(ranked_pids: Sequence[str], relevant: Set[str], ks: Iterable[int]) -> Dict[str, float]:
    out: Dict[str, float] = {}

    first_hit_rank = None
    for idx, pid in enumerate(ranked_pids[:10], start=1):
        if pid in relevant:
            first_hit_rank = idx
            break
    out["mrr@10"] = 0.0 if first_hit_rank is None else 1.0 / first_hit_rank

    k10 = 10
    rels_at_10 = [1 if pid in relevant else 0 for pid in ranked_pids[:k10]]
    dcg10 = _dcg(rels_at_10)
    ideal10 = _dcg([1] * min(len(relevant), k10))
    out["ndcg@10"] = 0.0 if ideal10 == 0 else dcg10 / ideal10

    for k in ks:
        if k in (10,):
            continue
        hits = sum(1 for pid in ranked_pids[:k] if pid in relevant)
        out[f"recall@{k}"] = 0.0 if len(relevant) == 0 else hits / len(relevant)

    return out


def aggregate_metrics(per_query: Mapping[str, Mapping[str, float]]) -> Dict[str, float]:
    if not per_query:
        return {}
    keys = list(next(iter(per_query.values())).keys())
    out = {}
    for k in keys:
        out[k] = sum(v[k] for v in per_query.values()) / len(per_query)
    return out


def paired_bootstrap_delta_ci(
    per_query_a: Mapping[str, float],
    per_query_b: Mapping[str, float],
    n_samples: int,
    seed: int,
) -> Dict[str, float]:
    shared = sorted(set(per_query_a.keys()) & set(per_query_b.keys()))
    if not shared:
        return {"delta_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    rng = random.Random(seed)
    deltas: List[float] = []
    n = len(shared)
    for _ in range(n_samples):
        sample = [shared[rng.randrange(n)] for _ in range(n)]
        a = sum(per_query_a[q] for q in sample) / n
        b = sum(per_query_b[q] for q in sample) / n
        deltas.append(a - b)

    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas))]
    mean = sum(deltas) / len(deltas)
    return {"delta_mean": mean, "ci_low": lo, "ci_high": hi}
