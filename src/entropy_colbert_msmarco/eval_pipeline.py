from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import numpy as np
import torch

from .config import dump_json
from .data_pipeline import load_manifest
from .io_utils import file_size_gb, tsv_reader
from .metrics import aggregate_metrics, paired_bootstrap_delta_ci, per_query_metrics
from .models import BiEncoderModel, ColBERTModel, EncoderSpec, make_encoder
from .reporting import write_report
from .reproducibility import set_global_seed
from .train_pipeline import load_checkpoint


def _pick_device(cfg: Dict[str, Any]) -> torch.device:
    requested = cfg["training"]["device"].lower()
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _percentile_ms(values_ms: Sequence[float], percentile: float) -> float:
    if not values_ms:
        return 0.0
    return float(np.percentile(np.asarray(values_ms), percentile))


def _load_eval_data(manifest: Dict[str, Any], max_candidates: int) -> Tuple[Dict[str, str], Dict[str, Set[str]], Dict[str, List[Dict[str, Any]]]]:
    queries: Dict[str, str] = {}
    qrels: Dict[str, Set[str]] = defaultdict(set)
    candidates: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for row in tsv_reader(manifest["dev_queries_path"]):
        if len(row) >= 2:
            queries[row[0]] = row[1]

    for row in tsv_reader(manifest["qrels_dev_path"]):
        if len(row) < 4:
            continue
        qid, _, pid, rel = row[0], row[1], row[2], row[3]
        try:
            if int(rel) > 0:
                qrels[qid].add(pid)
        except ValueError:
            continue

    for row in tsv_reader(manifest["dev_candidates_path"]):
        if len(row) < 2:
            continue
        qid = row[0]
        pid = row[1]
        query_text = row[2] if len(row) >= 3 else queries.get(qid, "")
        doc_text = row[3] if len(row) >= 4 else ""
        rank = int(row[4]) if len(row) >= 5 and row[4].isdigit() else len(candidates[qid]) + 1
        score = float(row[5]) if len(row) >= 6 else float(max(0, 1000 - rank))
        if qid not in queries and query_text:
            queries[qid] = query_text
        candidates[qid].append(
            {
                "pid": pid,
                "doc_text": doc_text,
                "rank": rank,
                "score": score,
            }
        )

    for qid in list(candidates.keys()):
        candidates[qid] = sorted(candidates[qid], key=lambda x: x["rank"])[:max_candidates]

    return queries, qrels, candidates


def _build_rankings_and_metrics(
    rankings: Dict[str, List[str]],
    qrels: Dict[str, Set[str]],
    ks: Iterable[int],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    per_q: Dict[str, Dict[str, float]] = {}
    for qid, rel in qrels.items():
        ranked = rankings.get(qid, [])
        per_q[qid] = per_query_metrics(ranked, rel, ks=ks)
    return aggregate_metrics(per_q), per_q


def _evaluate_bm25(
    queries: Dict[str, str],
    qrels: Dict[str, Set[str]],
    candidates: Dict[str, List[Dict[str, Any]]],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    rankings = {qid: [c["pid"] for c in cand] for qid, cand in candidates.items()}

    ks = [10, 100, 1000]
    metrics, per_q = _build_rankings_and_metrics(rankings, qrels, ks)

    latency_cfg = cfg["evaluation"]
    num_q = min(int(latency_cfg["latency_num_queries"]), len(queries))
    batch_sizes = latency_cfg["latency_batch_sizes"]
    bench_qids = list(queries.keys())[:num_q]

    latency = {}
    throughput_qps = 0.0
    for bs in batch_sizes:
        times = []
        t_start = time.perf_counter()
        for i in range(0, len(bench_qids), bs):
            batch = bench_qids[i : i + bs]
            t0 = time.perf_counter()
            _ = [rankings.get(qid, []) for qid in batch]
            elapsed = (time.perf_counter() - t0) * 1000.0
            per_q_ms = elapsed / max(len(batch), 1)
            times.extend([per_q_ms] * len(batch))
        total = time.perf_counter() - t_start
        latency[f"p95_ms_batch_{bs}"] = _percentile_ms(times, 95)
        if bs == 32:
            throughput_qps = len(bench_qids) / max(total, 1e-9)

    return {
        "metrics": metrics,
        "per_query": per_q,
        "latency": latency,
        "throughput_qps": throughput_qps,
    }


def _encode_doc_embeddings_dpr(
    model: BiEncoderModel,
    pid_to_text: Dict[str, str],
    max_doc_length: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[List[str], torch.Tensor]:
    pids = list(pid_to_text.keys())
    chunks: List[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(pids), batch_size):
            p_batch = pids[i : i + batch_size]
            texts = [pid_to_text[pid] for pid in p_batch]
            emb = model.encode_docs(texts, max_length=max_doc_length, device=device)
            chunks.append(emb.detach().cpu())
    if not chunks:
        return [], torch.empty((0, 1), dtype=torch.float32)
    return pids, torch.cat(chunks, dim=0)


def _evaluate_dpr(
    system_id: str,
    checkpoint_path: Path,
    queries: Dict[str, str],
    qrels: Dict[str, Set[str]],
    candidates: Dict[str, List[Dict[str, Any]]],
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    payload = load_checkpoint(checkpoint_path, device=device)
    enc_cfg = payload["encoder"]
    spec = EncoderSpec(
        encoder_type=enc_cfg["type"],
        model_name=enc_cfg["model_name"],
        hash_vocab_size=int(enc_cfg["hash_vocab_size"]),
        hash_embedding_dim=int(enc_cfg["hash_embedding_dim"]),
    )
    model = BiEncoderModel(make_encoder(spec), make_encoder(spec)).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    max_query_len = int(cfg["training"]["max_query_length"])
    max_doc_len = int(cfg["training"]["max_doc_length"])
    eval_batch_size = int(cfg["evaluation"]["batch_size"])

    pid_to_text: Dict[str, str] = {}
    for cand in candidates.values():
        for x in cand:
            pid_to_text[x["pid"]] = x["doc_text"] or x["pid"]

    pids, doc_emb = _encode_doc_embeddings_dpr(
        model=model,
        pid_to_text=pid_to_text,
        max_doc_length=max_doc_len,
        batch_size=eval_batch_size,
        device=device,
    )
    pid_to_idx = {pid: i for i, pid in enumerate(pids)}

    indexes_dir = Path(cfg["paths"]["artifacts_dir"]) / "indexes"
    indexes_dir.mkdir(parents=True, exist_ok=True)
    index_path = indexes_dir / f"{system_id}_dpr_index.pt"
    torch.save({"pids": pids, "embeddings": doc_emb.half()}, index_path)

    rankings: Dict[str, List[str]] = {}
    with torch.no_grad():
        for qid, query_text in queries.items():
            cand = candidates.get(qid, [])
            if not cand:
                rankings[qid] = []
                continue
            q = model.encode_queries([query_text], max_length=max_query_len, device=device).detach().cpu()[0]
            cand_pids = [x["pid"] for x in cand]
            filtered_pids = [pid for pid in cand_pids if pid in pid_to_idx]
            cand_idx = [pid_to_idx[pid] for pid in filtered_pids]
            if not cand_idx:
                rankings[qid] = cand_pids
                continue
            mat = doc_emb[cand_idx]
            scores = torch.mv(mat, q)
            order = torch.argsort(scores, descending=True).tolist()
            ranked_known = [filtered_pids[i] for i in order]
            unknown = [pid for pid in cand_pids if pid not in pid_to_idx]
            rankings[qid] = ranked_known + unknown

    ks = [10, 100, 1000]
    metrics, per_q = _build_rankings_and_metrics(rankings, qrels, ks)

    latency = {}
    throughput_qps = 0.0
    latency_num_queries = min(int(cfg["evaluation"]["latency_num_queries"]), len(queries))
    bench_items = list(queries.items())[:latency_num_queries]

    for bs in cfg["evaluation"]["latency_batch_sizes"]:
        per_query_ms = []
        t_start = time.perf_counter()
        with torch.no_grad():
            for i in range(0, len(bench_items), bs):
                batch = bench_items[i : i + bs]
                q_texts = [x[1] for x in batch]
                qids = [x[0] for x in batch]
                t0 = time.perf_counter()
                q_emb = model.encode_queries(q_texts, max_length=max_query_len, device=device).detach().cpu()
                for j, qid in enumerate(qids):
                    cand = candidates.get(qid, [])
                    cand_idx = [pid_to_idx[x["pid"]] for x in cand if x["pid"] in pid_to_idx]
                    if cand_idx:
                        _ = torch.mv(doc_emb[cand_idx], q_emb[j])
                elapsed = (time.perf_counter() - t0) * 1000.0
                per_query_ms.extend([elapsed / max(len(batch), 1)] * len(batch))
        total_time = time.perf_counter() - t_start
        latency[f"p95_ms_batch_{bs}"] = _percentile_ms(per_query_ms, 95)
        if bs == 32:
            throughput_qps = len(bench_items) / max(total_time, 1e-9)

    return {
        "metrics": metrics,
        "per_query": per_q,
        "latency": latency,
        "throughput_qps": throughput_qps,
        "index_size_gb": file_size_gb(index_path),
        "checkpoint": str(checkpoint_path),
    }


def _rank_colbert_query(
    model: ColBERTModel,
    query_text: str,
    cand_docs: List[Dict[str, Any]],
    max_query_len: int,
    max_doc_len: int,
    eval_batch_size: int,
    device: torch.device,
    pruning_ratio: float,
) -> List[Tuple[str, float]]:
    with torch.no_grad():
        q_tok, q_mask = model.encode_queries([query_text], max_length=max_query_len, device=device, pruning_ratio=pruning_ratio)
        q_tok = q_tok[0]
        q_mask = q_mask[0]

        scored: List[Tuple[str, float]] = []
        for i in range(0, len(cand_docs), eval_batch_size):
            chunk = cand_docs[i : i + eval_batch_size]
            texts = [x["doc_text"] or x["pid"] for x in chunk]
            d_tok, d_mask = model.encode_docs(texts, max_length=max_doc_len, device=device)
            scores = model.score_query_to_docs(q_tok, q_mask, d_tok, d_mask).detach().cpu().tolist()
            for j, x in enumerate(chunk):
                scored.append((x["pid"], float(scores[j])))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def _estimate_colbert_index_size_gb(candidates: Dict[str, List[Dict[str, Any]]], cfg: Dict[str, Any]) -> float:
    unique_docs = {}
    for cands in candidates.values():
        for c in cands:
            unique_docs[c["pid"]] = c["doc_text"]

    max_doc_len = int(cfg["training"]["max_doc_length"])
    dim = int(cfg["training"]["colbert"]["projection_dim"])
    avg_tokens = 0.0
    for txt in unique_docs.values():
        t = len((txt or "").split())
        avg_tokens += min(max_doc_len, max(1, t))
    if unique_docs:
        avg_tokens /= len(unique_docs)

    # fp16 estimate
    size_bytes = len(unique_docs) * avg_tokens * dim * 2
    return float(size_bytes / (1024**3))


def _evaluate_colbert(
    system_id: str,
    checkpoint_path: Path,
    exp_cfg: Dict[str, Any],
    queries: Dict[str, str],
    qrels: Dict[str, Set[str]],
    candidates: Dict[str, List[Dict[str, Any]]],
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    payload = load_checkpoint(checkpoint_path, device=device)
    enc_cfg = payload["encoder"]
    spec = EncoderSpec(
        encoder_type=enc_cfg["type"],
        model_name=enc_cfg["model_name"],
        hash_vocab_size=int(enc_cfg["hash_vocab_size"]),
        hash_embedding_dim=int(enc_cfg["hash_embedding_dim"]),
    )

    projection_dim = int(cfg["training"]["colbert"]["projection_dim"])
    model = ColBERTModel(make_encoder(spec), projection_dim=projection_dim).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    max_query_len = int(cfg["training"]["max_query_length"])
    max_doc_len = int(cfg["training"]["max_doc_length"])
    eval_batch_size = int(cfg["evaluation"]["batch_size"])

    pruning_ratio = float(cfg["training"]["colbert"]["query_pruning_ratio"])
    if not bool(exp_cfg.get("query_token_pruning", True)):
        pruning_ratio = 1.0

    rankings: Dict[str, List[str]] = {}
    for qid, query_text in queries.items():
        scored = _rank_colbert_query(
            model=model,
            query_text=query_text,
            cand_docs=candidates.get(qid, []),
            max_query_len=max_query_len,
            max_doc_len=max_doc_len,
            eval_batch_size=eval_batch_size,
            device=device,
            pruning_ratio=pruning_ratio,
        )
        rankings[qid] = [pid for pid, _ in scored]

    ks = [10, 100, 1000]
    metrics, per_q = _build_rankings_and_metrics(rankings, qrels, ks)

    latency = {}
    throughput_qps = 0.0
    latency_num_queries = min(int(cfg["evaluation"]["latency_num_queries"]), len(queries))
    bench_items = list(queries.items())[:latency_num_queries]
    for bs in cfg["evaluation"]["latency_batch_sizes"]:
        per_query_ms = []
        t_start = time.perf_counter()
        for i in range(0, len(bench_items), bs):
            batch = bench_items[i : i + bs]
            t0 = time.perf_counter()
            for qid, query_text in batch:
                _ = _rank_colbert_query(
                    model=model,
                    query_text=query_text,
                    cand_docs=candidates.get(qid, []),
                    max_query_len=max_query_len,
                    max_doc_len=max_doc_len,
                    eval_batch_size=eval_batch_size,
                    device=device,
                    pruning_ratio=pruning_ratio,
                )
            elapsed = (time.perf_counter() - t0) * 1000.0
            per_query_ms.extend([elapsed / max(len(batch), 1)] * len(batch))
        total_time = time.perf_counter() - t_start
        latency[f"p95_ms_batch_{bs}"] = _percentile_ms(per_query_ms, 95)
        if bs == 32:
            throughput_qps = len(bench_items) / max(total_time, 1e-9)

    index_size_gb = _estimate_colbert_index_size_gb(candidates, cfg)
    index_meta_path = Path(cfg["paths"]["artifacts_dir"]) / "indexes" / f"{system_id}_colbert_index_estimate.json"
    index_meta_path.parent.mkdir(parents=True, exist_ok=True)
    index_meta_path.write_text(json.dumps({"index_size_gb": index_size_gb}, indent=2), encoding="utf-8")

    return {
        "metrics": metrics,
        "per_query": per_q,
        "latency": latency,
        "throughput_qps": throughput_qps,
        "index_size_gb": index_size_gb,
        "checkpoint": str(checkpoint_path),
    }


def run_eval_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    set_global_seed(int(cfg["seed"]), bool(cfg["deterministic"]))
    device = _pick_device(cfg)

    manifest = load_manifest(cfg)
    max_candidates = int(cfg["evaluation"]["max_candidates_per_query"])
    queries, qrels, candidates = _load_eval_data(manifest, max_candidates=max_candidates)

    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    ckpt_dir = artifacts_dir / "checkpoints"

    results: Dict[str, Any] = {
        "project": cfg["project"],
        "data_mode": manifest.get("mode", "unknown"),
        "device": str(device),
        "systems": {},
        "significance": {},
    }

    for exp in cfg["experiments"]["systems"]:
        sid = exp["id"]
        model_type = exp["model_type"]
        base_payload = {
            "role": exp.get("role", "unknown"),
            "description": exp.get("description", ""),
            "model_type": model_type,
        }

        if model_type == "bm25":
            out = _evaluate_bm25(queries, qrels, candidates, cfg)
            out["index_size_gb"] = file_size_gb(manifest["dev_candidates_path"])
            results["systems"][sid] = {**base_payload, **out}
            continue

        ckpt_path = ckpt_dir / f"{sid}.pt"
        if not ckpt_path.exists():
            results["systems"][sid] = {
                **base_payload,
                "status": "missing_checkpoint",
                "checkpoint": str(ckpt_path),
            }
            continue

        if model_type == "dpr":
            out = _evaluate_dpr(sid, ckpt_path, queries, qrels, candidates, cfg, device)
        elif model_type == "colbert":
            out = _evaluate_colbert(sid, ckpt_path, exp, queries, qrels, candidates, cfg, device)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        results["systems"][sid] = {**base_payload, **out}

    main_id = "colbert_entropy_curriculum_token_pruning"
    bm25_id = "bm25_baseline"
    dpr_id = "dpr_biencoder_baseline"

    if main_id in results["systems"] and "per_query" in results["systems"][main_id]:
        main_mrr = {qid: v["mrr@10"] for qid, v in results["systems"][main_id]["per_query"].items()}
        samples = int(cfg["evaluation"]["bootstrap_samples"])
        seed = int(cfg["seed"])

        if dpr_id in results["systems"] and "per_query" in results["systems"][dpr_id]:
            dpr_mrr = {qid: v["mrr@10"] for qid, v in results["systems"][dpr_id]["per_query"].items()}
            results["significance"][f"{main_id}_minus_{dpr_id}"] = paired_bootstrap_delta_ci(
                main_mrr, dpr_mrr, n_samples=samples, seed=seed
            )

        if bm25_id in results["systems"] and "per_query" in results["systems"][bm25_id]:
            bm25_mrr = {qid: v["mrr@10"] for qid, v in results["systems"][bm25_id]["per_query"].items()}
            results["significance"][f"{main_id}_minus_{bm25_id}"] = paired_bootstrap_delta_ci(
                main_mrr, bm25_mrr, n_samples=samples, seed=seed + 1
            )

    # Keep results machine-readable but compact.
    for sid in list(results["systems"].keys()):
        if "per_query" in results["systems"][sid]:
            results["systems"][sid]["per_query_metrics"] = results["systems"][sid].pop("per_query")

    results_path = Path(cfg["evaluation"]["results_path"])
    report_path = Path(cfg["evaluation"]["report_path"])
    dump_json(results, results_path)
    write_report(report_path, results)

    return {
        "results_path": str(results_path),
        "report_path": str(report_path),
        "num_systems": len(results["systems"]),
    }


def run_report_only(cfg: Dict[str, Any]) -> Dict[str, Any]:
    results_path = Path(cfg["evaluation"]["results_path"])
    if not results_path.exists():
        raise FileNotFoundError(f"Missing results file: {results_path}. Run eval first.")
    with results_path.open("r", encoding="utf-8") as f:
        results = json.load(f)
    report_path = Path(cfg["evaluation"]["report_path"])
    write_report(report_path, results)
    return {"report_path": str(report_path)}
