from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import dump_json
from .data_pipeline import load_manifest
from .models import BiEncoderModel, ColBERTModel, encoder_spec_from_config, make_encoder
from .reproducibility import set_global_seed


def _pick_device(cfg: Dict[str, Any]) -> torch.device:
    requested = cfg["training"]["device"].lower()
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _query_entropy(text: str) -> float:
    toks = text.lower().split()
    if len(toks) <= 1:
        return 0.0
    counts = {}
    for t in toks:
        counts[t] = counts.get(t, 0) + 1
    probs = [c / len(toks) for c in counts.values()]
    ent = -sum(p * math.log(p + 1e-12) for p in probs)
    return float(ent / math.log(len(toks)))


def _iter_triple_batches(
    triples_path: str,
    batch_size: int,
    seed: int,
    epoch: int,
    shuffle_buffer: int = 4096,
) -> Iterator[Tuple[List[str], List[str], List[str]]]:
    rng = random.Random(seed + epoch)
    stream: List[Tuple[str, str, str]] = []

    def emit_batch(buf: List[Tuple[str, str, str]]) -> Iterator[Tuple[List[str], List[str], List[str]]]:
        batch: List[Tuple[str, str, str]] = []
        for item in buf:
            batch.append(item)
            if len(batch) == batch_size:
                q = [x[0] for x in batch]
                p = [x[1] for x in batch]
                n = [x[2] for x in batch]
                yield q, p, n
                batch = []
        if batch:
            q = [x[0] for x in batch]
            p = [x[1] for x in batch]
            n = [x[2] for x in batch]
            yield q, p, n

    with Path(triples_path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            stream.append((parts[0], parts[1], parts[2]))
            if len(stream) >= shuffle_buffer:
                rng.shuffle(stream)
                popped = stream[: batch_size * (len(stream) // batch_size)]
                stream = stream[len(popped) :]
                for b in emit_batch(popped):
                    yield b

    rng.shuffle(stream)
    for b in emit_batch(stream):
        yield b


def _train_dpr_epoch(
    model: BiEncoderModel,
    optimizer: torch.optim.Optimizer,
    triples_path: str,
    cfg: Dict[str, Any],
    epoch: int,
    device: torch.device,
) -> Dict[str, float]:
    batch_size = int(cfg["training"]["batch_size"])
    max_query_len = int(cfg["training"]["max_query_length"])
    max_doc_len = int(cfg["training"]["max_doc_length"])
    temperature = float(cfg["training"]["dpr"]["temperature"])
    log_every = int(cfg["training"].get("log_every_steps", 100))

    model.train()
    total_loss = 0.0
    steps = 0

    for q_text, p_text, n_text in _iter_triple_batches(
        triples_path,
        batch_size=batch_size,
        seed=int(cfg["seed"]),
        epoch=epoch,
    ):
        optimizer.zero_grad(set_to_none=True)
        q = model.encode_queries(q_text, max_length=max_query_len, device=device)
        pos = model.encode_docs(p_text, max_length=max_doc_len, device=device)
        neg = model.encode_docs(n_text, max_length=max_doc_len, device=device)

        docs = torch.cat([pos, neg], dim=0)
        logits = torch.matmul(q, docs.T) / temperature
        labels = torch.arange(q.shape[0], device=device)
        loss = F.cross_entropy(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        steps += 1
        if steps % log_every == 0:
            print(f"[dpr] epoch={epoch} step={steps} loss={loss.item():.4f}")

    return {"train_loss": total_loss / max(steps, 1), "steps": float(steps)}


def _mine_hard_negatives_from_batch(
    query_repr: torch.Tensor,
    pos_repr: torch.Tensor,
) -> List[int]:
    sim = torch.matmul(query_repr, pos_repr.T)
    bsz = sim.shape[0]
    sim.fill_diagonal_(-1e4)
    idx = torch.argmax(sim, dim=1)
    if bsz == 1:
        return [0]
    return idx.tolist()


def _train_colbert_epoch(
    model: ColBERTModel,
    optimizer: torch.optim.Optimizer,
    triples_path: str,
    cfg: Dict[str, Any],
    epoch: int,
    device: torch.device,
    entropy_guided_curriculum: bool,
    query_token_pruning: bool,
) -> Dict[str, float]:
    train_cfg = cfg["training"]
    colbert_cfg = train_cfg["colbert"]

    batch_size = int(train_cfg["batch_size"])
    max_query_len = int(train_cfg["max_query_length"])
    max_doc_len = int(train_cfg["max_doc_length"])
    log_every = int(train_cfg.get("log_every_steps", 100))
    total_epochs = int(train_cfg["epochs"])

    warmup = int(colbert_cfg["curriculum_warmup_epochs"])
    hard_negative_prob_max = float(colbert_cfg["hard_negative_prob_max"])
    entropy_center = float(colbert_cfg["entropy_center"])
    pruning_ratio = float(colbert_cfg["query_pruning_ratio"]) if query_token_pruning else 1.0

    model.train()
    steps = 0
    total_loss = 0.0
    used_hard = 0
    total_samples = 0

    epoch_progress = 0.0
    if total_epochs > warmup:
        epoch_progress = max(0.0, (epoch - warmup + 1) / max(1, total_epochs - warmup))
    base_hard_prob = min(hard_negative_prob_max, epoch_progress * hard_negative_prob_max)

    for q_text, p_text, n_easy_text in _iter_triple_batches(
        triples_path,
        batch_size=batch_size,
        seed=int(cfg["seed"]),
        epoch=epoch,
    ):
        optimizer.zero_grad(set_to_none=True)

        q_tok, q_mask = model.encode_queries(
            q_text,
            max_length=max_query_len,
            device=device,
            pruning_ratio=pruning_ratio,
        )
        p_tok, p_mask = model.encode_docs(p_text, max_length=max_doc_len, device=device)

        q_pool = F.normalize((q_tok * q_mask.unsqueeze(-1)).sum(dim=1) / q_mask.sum(dim=1, keepdim=True).clamp_min(1.0), dim=-1)
        p_pool = F.normalize((p_tok * p_mask.unsqueeze(-1)).sum(dim=1) / p_mask.sum(dim=1, keepdim=True).clamp_min(1.0), dim=-1)
        hard_idx = _mine_hard_negatives_from_batch(q_pool, p_pool)

        chosen_neg_text: List[str] = []
        for i, query in enumerate(q_text):
            ent = _query_entropy(query)
            if entropy_guided_curriculum:
                ent_scale = 0.5 + (ent - entropy_center)
                p_hard = float(np.clip(base_hard_prob * ent_scale, 0.0, hard_negative_prob_max))
            else:
                p_hard = 0.5
            use_hard = random.random() < p_hard and len(p_text) > 1
            if use_hard:
                chosen_neg_text.append(p_text[hard_idx[i]])
                used_hard += 1
            else:
                chosen_neg_text.append(n_easy_text[i])
            total_samples += 1

        n_tok, n_mask = model.encode_docs(chosen_neg_text, max_length=max_doc_len, device=device)

        pos_scores = model.score_pairs(q_tok, q_mask, p_tok, p_mask)
        neg_scores = model.score_pairs(q_tok, q_mask, n_tok, n_mask)
        loss = -F.logsigmoid(pos_scores - neg_scores).mean()

        loss.backward()
        optimizer.step()

        steps += 1
        total_loss += float(loss.item())
        if steps % log_every == 0:
            print(f"[colbert] epoch={epoch} step={steps} loss={loss.item():.4f} hard_frac={used_hard/max(total_samples,1):.3f}")

    return {
        "train_loss": total_loss / max(steps, 1),
        "steps": float(steps),
        "hard_negative_fraction": used_hard / max(total_samples, 1),
        "query_token_pruning_enabled": 1.0 if query_token_pruning else 0.0,
        "entropy_guided_curriculum": 1.0 if entropy_guided_curriculum else 0.0,
    }


def _save_checkpoint(
    model: nn.Module,
    ckpt_path: Path,
    model_type: str,
    experiment: Dict[str, Any],
    cfg: Dict[str, Any],
    train_metrics: Dict[str, Any],
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": model_type,
        "experiment": experiment,
        "encoder": cfg["encoder"],
        "training": cfg["training"],
        "state_dict": model.state_dict(),
        "train_metrics": train_metrics,
    }
    torch.save(payload, ckpt_path)


def run_train_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    manifest = load_manifest(cfg)
    triples_path = manifest["train_triples_path"]

    set_global_seed(int(cfg["seed"]), bool(cfg["deterministic"]))
    device = _pick_device(cfg)

    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    ckpt_dir = artifacts_dir / "checkpoints"
    metrics_dir = artifacts_dir / "train_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    encoder_spec = encoder_spec_from_config(cfg)

    run_summaries: Dict[str, Any] = {}
    for exp in cfg["experiments"]["systems"]:
        system_id = exp["id"]
        model_type = exp["model_type"]

        if model_type == "bm25":
            run_summaries[system_id] = {
                "status": "skipped",
                "reason": "No training needed for BM25 baseline.",
            }
            continue

        if model_type == "dpr":
            model = BiEncoderModel(make_encoder(encoder_spec), make_encoder(encoder_spec)).to(device)
        elif model_type == "colbert":
            proj_dim = int(cfg["training"]["colbert"]["projection_dim"])
            model = ColBERTModel(make_encoder(encoder_spec), projection_dim=proj_dim).to(device)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["training"]["learning_rate"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
        )

        epochs = int(cfg["training"]["epochs"])
        epoch_metrics: List[Dict[str, float]] = []
        print(f"Starting training: {system_id} on device={device}")

        for epoch in range(1, epochs + 1):
            if model_type == "dpr":
                m = _train_dpr_epoch(model, optimizer, triples_path, cfg, epoch, device)
            else:
                m = _train_colbert_epoch(
                    model=model,
                    optimizer=optimizer,
                    triples_path=triples_path,
                    cfg=cfg,
                    epoch=epoch,
                    device=device,
                    entropy_guided_curriculum=bool(exp.get("entropy_guided_curriculum", True)),
                    query_token_pruning=bool(exp.get("query_token_pruning", True)),
                )
            m["epoch"] = float(epoch)
            epoch_metrics.append(m)

            if epoch % int(cfg["training"].get("save_every_epochs", 1)) == 0:
                _save_checkpoint(
                    model=model,
                    ckpt_path=ckpt_dir / f"{system_id}.pt",
                    model_type=model_type,
                    experiment=exp,
                    cfg=cfg,
                    train_metrics={"epoch_metrics": epoch_metrics},
                )

        final_metrics = epoch_metrics[-1] if epoch_metrics else {}
        run_summary = {
            "status": "trained",
            "checkpoint": str(ckpt_dir / f"{system_id}.pt"),
            "final_train_metrics": final_metrics,
        }
        run_summaries[system_id] = run_summary
        dump_json(run_summary, metrics_dir / f"{system_id}.json")

    out_path = artifacts_dir / "train_summary.json"
    dump_json({"device": str(device), "runs": run_summaries}, out_path)
    return {"device": str(device), "runs": run_summaries, "summary_path": str(out_path)}


def load_checkpoint(ckpt_path: str | Path, device: torch.device) -> Dict[str, Any]:
    return torch.load(ckpt_path, map_location=device)
