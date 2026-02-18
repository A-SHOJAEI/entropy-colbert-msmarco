from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


def render_report(results: Dict[str, Any]) -> str:
    lines = []
    lines.append("# Entropy-Guided Late-Interaction Retrieval Report")
    lines.append("")
    lines.append(f"Generated at UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Systems")
    lines.append("")
    lines.append("| System | Role | MRR@10 | NDCG@10 | Recall@100 | Recall@1000 | P95 Latency b1 (ms) | P95 Latency b32 (ms) | Throughput (q/s) | Index Size (GB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for system_id, payload in results.get("systems", {}).items():
        m = payload.get("metrics", {})
        l = payload.get("latency", {})
        lines.append(
            "| {sid} | {role} | {mrr:.4f} | {ndcg:.4f} | {r100:.4f} | {r1000:.4f} | {p1:.2f} | {p32:.2f} | {qps:.2f} | {idx:.4f} |".format(
                sid=system_id,
                role=payload.get("role", "n/a"),
                mrr=m.get("mrr@10", 0.0),
                ndcg=m.get("ndcg@10", 0.0),
                r100=m.get("recall@100", 0.0),
                r1000=m.get("recall@1000", 0.0),
                p1=l.get("p95_ms_batch_1", 0.0),
                p32=l.get("p95_ms_batch_32", 0.0),
                qps=payload.get("throughput_qps", 0.0),
                idx=payload.get("index_size_gb", 0.0),
            )
        )

    lines.append("")
    lines.append("## Baselines and Ablations")
    lines.append("")
    for system_id, payload in results.get("systems", {}).items():
        lines.append(f"- **{system_id}**: {payload.get('description', '')}")

    lines.append("")
    lines.append("## Paired Bootstrap (MRR@10 Delta vs Main)")
    lines.append("")
    for name, sig in results.get("significance", {}).items():
        lines.append(
            f"- {name}: delta_mean={sig.get('delta_mean', 0.0):.4f}, "
            f"95% CI [{sig.get('ci_low', 0.0):.4f}, {sig.get('ci_high', 0.0):.4f}]"
        )

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Metrics computed on dev qrels against each system's ranked list.")
    lines.append("- Latency is reported as per-query p95 for batch sizes 1 and 32.")
    lines.append("- Confirm MS MARCO license constraints before non-research usage.")
    return "\n".join(lines) + "\n"


def write_report(path: str | Path, results: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_report(results), encoding="utf-8")
