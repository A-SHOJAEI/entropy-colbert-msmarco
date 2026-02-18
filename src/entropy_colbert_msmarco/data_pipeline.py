from __future__ import annotations

import json
import os
import random
import re
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests
from tqdm import tqdm

from .config import dump_json
from .io_utils import ensure_dir, sha256sum, stable_hash, tsv_reader, tsv_writer


CHECKSUM_RE = re.compile(r"\b([a-fA-F0-9]{32,64})\b")


def _discover_checksum(url: str, timeout_s: int) -> Optional[str]:
    candidates = [f"{url}.sha256", f"{url}.sha1", f"{url}.md5"]
    for c_url in candidates:
        try:
            resp = requests.get(c_url, timeout=timeout_s)
            if resp.status_code != 200:
                continue
            match = CHECKSUM_RE.search(resp.text)
            if not match:
                continue
            checksum = match.group(1).lower()
            if len(checksum) == 64:
                return checksum
        except requests.RequestException:
            continue
    return None


def _download_file(url: str, out_path: Path, timeout_s: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout_s) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", "0"))
        with out_path.open("wb") as f:
            pbar = tqdm(total=total if total > 0 else None, unit="B", unit_scale=True, desc=out_path.name)
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                pbar.update(len(chunk))
            pbar.close()


def _download_and_verify(url: str, raw_dir: Path, expected_sha256: Optional[str], timeout_s: int) -> Dict[str, Any]:
    filename = Path(url).name
    dst = raw_dir / filename

    if not dst.exists():
        _download_file(url, dst, timeout_s=timeout_s)

    actual_sha256 = sha256sum(dst)
    auto_sha256 = _discover_checksum(url, timeout_s=5)

    checksum_ok = True
    checksum_source = "none"
    if expected_sha256:
        checksum_ok = actual_sha256 == expected_sha256.lower()
        checksum_source = "config"
    elif auto_sha256:
        checksum_ok = actual_sha256 == auto_sha256
        checksum_source = "companion_url"

    if not checksum_ok:
        # Retry once in case of a partial/corrupted prior download.
        dst.unlink(missing_ok=True)
        _download_file(url, dst, timeout_s=timeout_s)
        actual_sha256 = sha256sum(dst)
        if expected_sha256:
            checksum_ok = actual_sha256 == expected_sha256.lower()
        elif auto_sha256:
            checksum_ok = actual_sha256 == auto_sha256
        if not checksum_ok:
            raise ValueError(
                f"Checksum mismatch for {filename}: actual={actual_sha256}, expected={expected_sha256 or auto_sha256}"
            )

    return {
        "url": url,
        "file": str(dst),
        "sha256": actual_sha256,
        "checksum_source": checksum_source,
        "checksum_verified": checksum_source != "none",
        "size_bytes": dst.stat().st_size,
    }


def _extract_if_archive(path: Path, dest_dir: Path) -> Optional[str]:
    if not path.name.endswith((".tar.gz", ".tgz", ".tar")):
        return None
    target = dest_dir / path.name.replace(".tar.gz", "").replace(".tgz", "").replace(".tar", "")
    if target.exists() and any(target.iterdir()):
        return str(target)
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:*") as tar:
        tar.extractall(target)
    return str(target)


def _find_first(root: Path, names: Iterable[str]) -> Optional[Path]:
    wanted = set(names)
    for p in root.rglob("*"):
        if p.is_file() and p.name in wanted:
            return p
    return None


def _deterministic_reservoir_sample(src: Path, dst: Path, k: int, seed: int) -> int:
    rng = random.Random(seed)
    reservoir: List[str] = []
    total = 0
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            row = "\t".join(parts[:3])
            if total < k:
                reservoir.append(row)
            else:
                j = rng.randint(0, total)
                if j < k:
                    reservoir[j] = row
            total += 1

    if k < len(reservoir):
        reservoir = reservoir[:k]

    reservoir.sort(key=stable_hash)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as out:
        for row in reservoir:
            out.write(row + "\n")
    return min(k, len(reservoir))


def _build_synthetic_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    processed = Path(cfg["paths"]["processed_dir"])
    synth_cfg = cfg["data"]["synthetic"]

    num_docs = int(synth_cfg["num_docs"])
    num_queries = int(synth_cfg["num_queries"])
    docs_per_query = int(synth_cfg["docs_per_query"])
    train_triples = int(synth_cfg["train_triples"])
    seed = int(cfg["seed"])
    rng = random.Random(seed)

    docs_path = processed / "docs.tsv"
    queries_path = processed / "dev_queries.tsv"
    qrels_path = processed / "qrels.dev.tsv"
    candidates_path = processed / "dev_candidates.tsv"
    triples_path = processed / "train_triples.tsv"

    topics = [
        "climate", "biology", "history", "space", "economics", "medicine", "physics", "literature"
    ]
    doc_rows = []
    for i in range(num_docs):
        topic = topics[i % len(topics)]
        doc_rows.append([f"d{i}", f"{topic} document {i} includes facts about {topic} and research context {i%17}."])
    tsv_writer(docs_path, doc_rows)

    query_rows = []
    qrels_rows = []
    cand_rows = []
    for qi in range(num_queries):
        topic = topics[qi % len(topics)]
        qid = f"q{qi}"
        query_text = f"{topic} research facts"
        query_rows.append([qid, query_text])

        relevant = [f"d{(qi + j * len(topics)) % num_docs}" for j in range(3)]
        for pid in relevant:
            qrels_rows.append([qid, "0", pid, "1"])

        sampled = list(dict.fromkeys(relevant + [f"d{rng.randrange(num_docs)}" for _ in range(docs_per_query)]))[:docs_per_query]
        for rank, pid in enumerate(sampled, start=1):
            doc_text = doc_rows[int(pid[1:])][1]
            score = float(docs_per_query - rank)
            cand_rows.append([qid, pid, query_text, doc_text, str(rank), f"{score:.4f}"])

    tsv_writer(queries_path, query_rows)
    tsv_writer(qrels_path, qrels_rows)
    tsv_writer(candidates_path, cand_rows)

    triples = []
    for _ in range(train_triples):
        qi = rng.randrange(num_queries)
        qid = f"q{qi}"
        query_text = query_rows[qi][1]
        pos_pid = qrels_rows[(qi * 3) % len(qrels_rows)][2]
        neg_pid = f"d{rng.randrange(num_docs)}"
        if neg_pid == pos_pid:
            neg_pid = f"d{(int(neg_pid[1:]) + 1) % num_docs}"
        pos_text = doc_rows[int(pos_pid[1:])][1]
        neg_text = doc_rows[int(neg_pid[1:])][1]
        triples.append([query_text, pos_text, neg_text])
    tsv_writer(triples_path, triples)

    manifest = {
        "mode": "synthetic",
        "docs_path": str(docs_path),
        "dev_queries_path": str(queries_path),
        "qrels_dev_path": str(qrels_path),
        "dev_candidates_path": str(candidates_path),
        "train_triples_path": str(triples_path),
        "counts": {
            "docs": num_docs,
            "queries": num_queries,
            "candidates": len(cand_rows),
            "triples": len(triples),
        },
    }
    dump_json(manifest, processed / "manifest.json")
    return manifest


def _prepare_msmarco(cfg: Dict[str, Any]) -> Dict[str, Any]:
    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])

    dl_cfg = cfg["data"]["download"]
    checksums = dl_cfg.get("checksums", {})
    timeout_s = int(dl_cfg.get("timeout_s", 60))

    verification_records = []
    extracted_dirs: List[Path] = []

    for url in dl_cfg["urls"]:
        filename = Path(url).name
        expected_sha = checksums.get(filename)
        rec = _download_and_verify(url, raw_dir, expected_sha, timeout_s)
        verification_records.append(rec)
        ex = _extract_if_archive(Path(rec["file"]), raw_dir / "extracted")
        if ex:
            extracted_dirs.append(Path(ex))

    if not extracted_dirs:
        extracted_dirs = [raw_dir]

    search_roots = [raw_dir] + extracted_dirs

    def find_file(names: List[str]) -> Path:
        for root in search_roots:
            p = _find_first(root, names)
            if p is not None:
                return p
        raise FileNotFoundError(f"Could not find any of: {names}")

    triples_src = find_file(["triples.train.small.tsv", "triples.train.small"])
    qrels_dev_src = find_file(["qrels.dev.tsv"])
    queries_dev_src = find_file(["queries.dev.tsv", "msmarco-test2019-queries.tsv"])
    top1000_src = find_file(["top1000.dev", "top1000.dev.tsv"])

    subset_size = int(cfg["data"]["msmarco"]["triples_subset_size"])
    subset_seed = int(cfg["data"]["msmarco"]["triples_sample_seed"])

    triples_dst = processed_dir / "train_triples.subset.tsv"
    sampled = _deterministic_reservoir_sample(triples_src, triples_dst, subset_size, subset_seed)

    queries_map: Dict[str, str] = {}
    for row in tsv_reader(queries_dev_src):
        if len(row) >= 2:
            queries_map[row[0]] = row[1]

    # Parse top1000 file into canonical columns:
    # qid, pid, query_text, doc_text, rank, score
    candidates_dst = processed_dir / "dev_candidates.tsv"
    qid_rank = defaultdict(int)
    candidate_rows = []
    missing_doc_text = 0
    for row in tsv_reader(top1000_src):
        if len(row) >= 4:
            qid, pid, query_text, doc_text = row[0], row[1], row[2], row[3]
        elif len(row) >= 2:
            qid, pid = row[0], row[1]
            query_text = queries_map.get(qid, "")
            doc_text = ""
            missing_doc_text += 1
        else:
            continue

        qid_rank[qid] += 1
        rank = qid_rank[qid]
        score = row[4] if len(row) >= 5 else str(max(0, 1000 - rank))
        candidate_rows.append([qid, pid, query_text, doc_text, str(rank), score])

    tsv_writer(candidates_dst, candidate_rows)

    queries_dst = processed_dir / "dev_queries.tsv"
    tsv_writer(queries_dst, queries_map.items())

    qrels_dst = processed_dir / "qrels.dev.tsv"
    qrels_rows = [row[:4] for row in tsv_reader(qrels_dev_src) if len(row) >= 4]
    tsv_writer(qrels_dst, qrels_rows)

    verification_path = artifacts_dir / "data_verification.json"
    dump_json(
        {
            "downloads": verification_records,
            "triples_source": str(triples_src),
            "triples_subset_path": str(triples_dst),
            "triples_subset_size": sampled,
            "top1000_source": str(top1000_src),
            "missing_doc_text_rows": missing_doc_text,
        },
        verification_path,
    )

    manifest = {
        "mode": "msmarco",
        "dev_queries_path": str(queries_dst),
        "qrels_dev_path": str(qrels_dst),
        "dev_candidates_path": str(candidates_dst),
        "train_triples_path": str(triples_dst),
        "counts": {
            "queries": len(queries_map),
            "qrels": len(qrels_rows),
            "candidates": len(candidate_rows),
            "triples_subset": sampled,
        },
        "verification_path": str(verification_path),
    }
    dump_json(manifest, processed_dir / "manifest.json")
    return manifest


def run_data_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    mode = cfg["data"]["mode"].strip().lower()
    if mode == "synthetic":
        return _build_synthetic_dataset(cfg)
    if mode == "msmarco":
        return _prepare_msmarco(cfg)
    raise ValueError(f"Unsupported data.mode: {mode}")


def load_manifest(cfg: Dict[str, Any]) -> Dict[str, Any]:
    manifest_path = Path(cfg["paths"]["processed_dir"]) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Data manifest not found at {manifest_path}. Run data pipeline first."
        )
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)
