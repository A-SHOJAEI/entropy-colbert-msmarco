from __future__ import annotations

import argparse
import json

from .config import load_config
from .data_pipeline import run_data_pipeline
from .eval_pipeline import run_eval_pipeline, run_report_only
from .train_pipeline import run_train_pipeline


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entropy-guided ColBERT MS MARCO project")
    parser.add_argument("command", choices=["data", "train", "eval", "report"])
    parser.add_argument("--config", required=True, help="Path to config YAML")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)

    if args.command == "data":
        result = run_data_pipeline(cfg)
    elif args.command == "train":
        result = run_train_pipeline(cfg)
    elif args.command == "eval":
        result = run_eval_pipeline(cfg)
    elif args.command == "report":
        result = run_report_only(cfg)
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
