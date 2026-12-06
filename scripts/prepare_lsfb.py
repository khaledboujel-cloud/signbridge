#!/usr/bin/env python
"""Precompute normalized LSFB-ISOL feature caches."""

from __future__ import annotations

import argparse
from pathlib import Path

from signbridge.data.lsfb import build_cache, load_labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/lsfb"))
    parser.add_argument("--labels", type=Path, default=Path("configs/labels_lsfb30.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/lsfb/features"))
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--no-z", action="store_true")
    args = parser.parse_args()
    labels = load_labels(args.labels)
    build_cache(
        args.root,
        labels,
        args.cache,
        seq_len=args.seq_len,
        use_z=not args.no_z,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
