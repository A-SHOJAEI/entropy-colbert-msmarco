# Entropy-Guided Late-Interaction Retrieval on MS MARCO

Implementation of entropy-guided ColBERT retrieval on MS MARCO. This project studies whether an **entropy-guided hard-negative curriculum** combined with **query-time token pruning** improves ColBERT-style late-interaction retrieval relative to BM25 and DPR bi-encoder baselines.

## Architecture

- **ColBERT late interaction** with MaxSim scoring over token embeddings (`src/entropy_colbert_msmarco/models.py`)
- **Entropy-guided curriculum** modulates hard-negative sampling probability by normalized query entropy and a curriculum schedule during training (`src/entropy_colbert_msmarco/train_pipeline.py`)
- **Query token pruning** retains only top-norm query tokens at inference time (`query_pruning_ratio` in config)
- **DPR baseline** pooled dual-encoder with in-batch softmax contrastive loss
- **BM25 baseline** first-stage sparse retrieval

### Experimental Systems

| System ID | Role | Description |
|---|---|---|
| `colbert_entropy_curriculum_token_pruning` | main | ColBERT + entropy curriculum + query pruning |
| `ablation_uniform_negative_sampling` | ablation | ColBERT without entropy curriculum |
| `ablation_no_token_pruning` | ablation | ColBERT without query pruning |
| `dpr_biencoder_baseline` | baseline | Vanilla DPR bi-encoder |
| `bm25_baseline` | baseline | BM25 sparse retrieval |

### Evaluation

The evaluation pipeline (`src/entropy_colbert_msmarco/eval_pipeline.py`) reranks per-query candidate sets (up to 1000 candidates) and computes:
- MRR@10, NDCG@10, Recall@100, Recall@1000
- p95 latency (batch sizes 1 and 32), throughput
- Paired bootstrap confidence intervals between systems

## Getting Started

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended for practical training runtime)
- ~25 GB disk space for MS MARCO data

### Setup

```bash
make setup
```

This creates a virtual environment and installs dependencies from `requirements.txt`.

### Download and Prepare MS MARCO Data

```bash
make data CONFIG=configs/full.yaml
```

This downloads the official MS MARCO passage ranking dataset:
- `collectionandqueries.tar.gz` (collection + queries)
- `qrels.train.tsv` / `qrels.dev.tsv` (relevance judgments)
- `triples.train.small.tar.gz` (training triples)
- `top1000.dev.tar.gz` (dev candidate sets)

The data pipeline verifies checksums, extracts archives, and builds a deterministic training subset via seeded reservoir sampling.

### Train

```bash
make train CONFIG=configs/full.yaml
```

Trains all configured systems (DPR baseline, ColBERT variants). Training uses `bert-base-uncased` as the encoder backbone.

### Evaluate

```bash
make eval CONFIG=configs/full.yaml
```

### Generate Report

```bash
make report CONFIG=configs/full.yaml
```

### Run Everything End-to-End

```bash
make all CONFIG=configs/full.yaml
```

Results are written to `artifacts/results.json` and `artifacts/report.md`.

## Configuration

The full configuration is in `configs/full.yaml`. Key parameters:

| Section | Parameter | Default | Description |
|---|---|---|---|
| `data.mode` | — | `msmarco` | Data source (`msmarco` for real data) |
| `data.msmarco.triples_subset_size` | — | `5000000` | Number of training triples to sample |
| `training.device` | — | `cuda` | Training device |
| `training.epochs` | — | `2` | Training epochs |
| `training.batch_size` | — | `16` | Batch size |
| `training.learning_rate` | — | `2e-5` | Learning rate |
| `training.colbert.projection_dim` | — | `128` | ColBERT token embedding dimension |
| `training.colbert.query_pruning_ratio` | — | `0.5` | Fraction of query tokens to keep |
| `training.colbert.entropy_center` | — | `0.6` | Entropy curriculum center parameter |
| `training.colbert.hard_negative_prob_max` | — | `0.9` | Maximum hard-negative sampling probability |
| `encoder.type` | — | `transformer` | Encoder backbone type |
| `encoder.model_name` | — | `bert-base-uncased` | Pretrained model |
| `evaluation.max_candidates_per_query` | — | `1000` | Candidates per query for reranking |
| `evaluation.bootstrap_samples` | — | `1000` | Bootstrap iterations for significance |

## Project Structure

```
├── configs/
│   └── full.yaml              # Full MS MARCO configuration
├── scripts/
│   └── bootstrap_venv.sh      # Environment bootstrap script
├── src/
│   └── entropy_colbert_msmarco/
│       ├── cli.py             # Command-line interface
│       ├── config.py          # Configuration loading
│       ├── data_pipeline.py   # Data download, processing, triple sampling
│       ├── eval_pipeline.py   # Evaluation and metrics computation
│       ├── io_utils.py        # I/O utilities
│       ├── metrics.py         # MRR, NDCG, Recall metrics
│       ├── models.py          # ColBERT, DPR model implementations
│       ├── reporting.py       # Report generation
│       ├── reproducibility.py # Seed and determinism utilities
│       └── train_pipeline.py  # Training loops and curriculum logic
├── Makefile
├── requirements.txt
└── README.md
```

## License

MIT
