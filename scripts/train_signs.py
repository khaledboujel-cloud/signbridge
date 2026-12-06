#!/usr/bin/env python
"""Train the isolated-sign model on a prepared LSFB feature cache."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from signbridge.config import load_config
from signbridge.training import train_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path("configs/signs_lsfb.yaml"))
    parser.add_argument("--output", type=Path, default=Path("models/signs_lsfb.pt"))
    parser.add_argument("--log", type=Path, default=Path("reports/train_log.json"))
    parser.add_argument("--summary", type=Path, default=Path("reports/train_summary.json"))
    parser.add_argument("--baseline", action="store_true", help="train the flattened MLP ablation")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    train = config.train
    if args.seed is not None:
        train = replace(train, seed=args.seed)
    if args.epochs is not None:
        train = replace(train, epochs=args.epochs)
    if args.baseline:
        train = replace(train, baseline=True)
    config = replace(config, train=train)
    summary = train_model(
        config,
        output=args.output,
        log_path=args.log,
        model_name="baseline" if config.train.baseline else "transformer",
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"checkpoint: {args.output}")
    print(f"summary: {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
