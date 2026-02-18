from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


TOKEN_RE = re.compile(r"[a-z0-9]+")


def _simple_tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def _stable_token_id(token: str, vocab_size: int) -> int:
    h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).hexdigest()
    return 1 + (int(h, 16) % (vocab_size - 1))


class HashTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def tokenize(self, texts: List[str], max_length: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_ids = []
        batch_mask = []
        for text in texts:
            tokens = _simple_tokenize(text)[:max_length]
            ids = [_stable_token_id(t, self.vocab_size) for t in tokens]
            mask = [1] * len(ids)
            if len(ids) < max_length:
                pad_len = max_length - len(ids)
                ids.extend([0] * pad_len)
                mask.extend([0] * pad_len)
            batch_ids.append(ids)
            batch_mask.append(mask)

        input_ids = torch.tensor(batch_ids, dtype=torch.long, device=device)
        attention_mask = torch.tensor(batch_mask, dtype=torch.float32, device=device)
        return input_ids, attention_mask

    def encode_tokens(self, texts: List[str], max_length: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        input_ids, attention_mask = self.tokenize(texts, max_length, device)
        tok = self.embedding(input_ids)
        tok = self.layer_norm(tok)
        return tok, attention_mask

    @staticmethod
    def pooled(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        masked = token_embeddings * attention_mask.unsqueeze(-1)
        denom = attention_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return masked.sum(dim=1) / denom


class TransformerTextEncoder(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

    @property
    def hidden_dim(self) -> int:
        return int(self.model.config.hidden_size)

    def encode_tokens(self, texts: List[str], max_length: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = self.tokenizer(
            texts,
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        batch = {k: v.to(device) for k, v in batch.items()}
        out = self.model(**batch)
        token_embeddings = out.last_hidden_state
        attention_mask = batch["attention_mask"].float()
        return token_embeddings, attention_mask

    @staticmethod
    def pooled(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        masked = token_embeddings * attention_mask.unsqueeze(-1)
        denom = attention_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return masked.sum(dim=1) / denom


@dataclass
class EncoderSpec:
    encoder_type: str
    model_name: str
    hash_vocab_size: int
    hash_embedding_dim: int


class BiEncoderModel(nn.Module):
    def __init__(self, query_encoder: nn.Module, doc_encoder: nn.Module):
        super().__init__()
        self.query_encoder = query_encoder
        self.doc_encoder = doc_encoder

    def encode_queries(self, texts: List[str], max_length: int, device: torch.device) -> torch.Tensor:
        q_tok, q_mask = self.query_encoder.encode_tokens(texts, max_length=max_length, device=device)
        q = self.query_encoder.pooled(q_tok, q_mask)
        return F.normalize(q, dim=-1)

    def encode_docs(self, texts: List[str], max_length: int, device: torch.device) -> torch.Tensor:
        d_tok, d_mask = self.doc_encoder.encode_tokens(texts, max_length=max_length, device=device)
        d = self.doc_encoder.pooled(d_tok, d_mask)
        return F.normalize(d, dim=-1)


class ColBERTModel(nn.Module):
    def __init__(self, encoder: nn.Module, projection_dim: int):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.hidden_dim
        self.proj = nn.Linear(hidden, projection_dim, bias=False)

    def _encode(
        self,
        texts: List[str],
        max_length: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tok, mask = self.encoder.encode_tokens(texts, max_length=max_length, device=device)
        proj = self.proj(tok)
        proj = F.normalize(proj, dim=-1)
        return proj, mask

    @staticmethod
    def _prune_query_tokens(
        query_tok: torch.Tensor,
        query_mask: torch.Tensor,
        ratio: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if ratio >= 1.0:
            return query_tok, query_mask

        bsz, max_len, dim = query_tok.shape
        keep = max(1, int(max_len * ratio))
        out_tok = []
        out_mask = []

        norms = torch.norm(query_tok, dim=-1)
        for i in range(bsz):
            valid_idx = torch.where(query_mask[i] > 0)[0]
            if valid_idx.numel() == 0:
                idx = torch.tensor([0], device=query_tok.device)
            else:
                candidate = norms[i, valid_idx]
                topk = min(keep, valid_idx.numel())
                _, rel = torch.topk(candidate, k=topk)
                idx = valid_idx[rel]
            tok_i = query_tok[i, idx]
            mask_i = torch.ones(tok_i.shape[0], device=query_tok.device)
            if tok_i.shape[0] < keep:
                pad = keep - tok_i.shape[0]
                tok_i = F.pad(tok_i, (0, 0, 0, pad))
                mask_i = F.pad(mask_i, (0, pad))
            out_tok.append(tok_i)
            out_mask.append(mask_i)

        return torch.stack(out_tok, dim=0), torch.stack(out_mask, dim=0)

    def encode_queries(
        self,
        texts: List[str],
        max_length: int,
        device: torch.device,
        pruning_ratio: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_tok, q_mask = self._encode(texts, max_length=max_length, device=device)
        return self._prune_query_tokens(q_tok, q_mask, pruning_ratio)

    def encode_docs(self, texts: List[str], max_length: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._encode(texts, max_length=max_length, device=device)

    @staticmethod
    def score_pairs(
        q_tok: torch.Tensor,
        q_mask: torch.Tensor,
        d_tok: torch.Tensor,
        d_mask: torch.Tensor,
    ) -> torch.Tensor:
        # q_tok: [B, Q, D], d_tok: [B, K, D]
        sim = torch.einsum("bqd,bkd->bqk", q_tok, d_tok)
        d_valid = d_mask.unsqueeze(1).bool()
        sim = sim.masked_fill(~d_valid, -1e4)
        best = sim.max(dim=-1).values
        best = best * q_mask
        score = best.sum(dim=-1) / q_mask.sum(dim=-1).clamp_min(1.0)
        return score

    @staticmethod
    def score_query_to_docs(
        q_tok: torch.Tensor,
        q_mask: torch.Tensor,
        d_tok: torch.Tensor,
        d_mask: torch.Tensor,
    ) -> torch.Tensor:
        # q_tok: [Q, D], d_tok: [N, K, D]
        sim = torch.einsum("qd,nkd->nqk", q_tok, d_tok)
        d_valid = d_mask.unsqueeze(1).bool()
        sim = sim.masked_fill(~d_valid, -1e4)
        best = sim.max(dim=-1).values
        best = best * q_mask.unsqueeze(0)
        return best.sum(dim=-1) / q_mask.sum().clamp_min(1.0)


def make_encoder(spec: EncoderSpec) -> nn.Module:
    if spec.encoder_type == "hash":
        return HashTextEncoder(vocab_size=spec.hash_vocab_size, hidden_dim=spec.hash_embedding_dim)
    if spec.encoder_type == "transformer":
        return TransformerTextEncoder(model_name=spec.model_name)
    raise ValueError(f"Unsupported encoder type: {spec.encoder_type}")


def encoder_spec_from_config(cfg: Dict[str, Any]) -> EncoderSpec:
    enc = cfg["encoder"]
    return EncoderSpec(
        encoder_type=enc["type"],
        model_name=enc["model_name"],
        hash_vocab_size=int(enc["hash_vocab_size"]),
        hash_embedding_dim=int(enc["hash_embedding_dim"]),
    )
