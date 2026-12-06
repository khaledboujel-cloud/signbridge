#!/usr/bin/env python
"""Evaluate a checkpoint on the official LSFB signer-disjoint test folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from signbridge.config import load_config
from signbridge.evaluation import evaluate_checkpoint, render_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path("configs/signs_lsfb.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/signs_lsfb.pt"))
    parser.add_argument("--out", type=Path, default=Path("reports/eval_signs.json"))
    parser.add_argument("--markdown", type=Path, default=Path("reports/eval_signs.md"))
    parser.add_argument("--no-robustness", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    report = evaluate_checkpoint(
        args.checkpoint,
        config,
        split="test",
        robustness=not args.no_robustness,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"json: {args.out}")
    print(f"markdown: {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
