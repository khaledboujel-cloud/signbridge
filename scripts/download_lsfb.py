#!/usr/bin/env python
"""Download a small, label-defined subset of LSFB-ISOL poses.

The official downloader can fetch the whole 10 GB pose corpus; this script
fetches only the three landmark sets needed by SignBridge for the classes in
``configs/labels_lsfb30.json``. Files are written atomically and existing
files are skipped, so an interrupted download can be restarted safely.

The dataset is CC BY-NC-SA 4.0. Read ``docs/data.md`` and the official terms
before passing ``--accept-license``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://lsfb.info.unamur.be/static/datasets/lsfb_v2/isol"
LANDMARKS = ("pose", "left_hand", "right_hand")
SPLIT_FOLDS = {"train": (3, 4), "val": (2,), "test": (0, 1)}
PROGRESS_EVERY = 200


def read_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_labels(path: Path) -> list[str]:
    payload = read_json(path)
    labels = payload["classes"] if isinstance(payload, dict) else payload
    if not isinstance(labels, list) or not labels:
        raise SystemExit("labels file must contain a non-empty 'classes' list")
    if len(set(labels)) != len(labels):
        raise SystemExit("labels contain duplicates")
    return [str(label) for label in labels]


def load_instances(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fold_ids(root: Path, split: str) -> set[str]:
    ids: set[str] = set()
    for fold in SPLIT_FOLDS[split]:
        ids.update(read_json(root / "metadata" / "splits" / f"fold_{fold}.json"))
    return ids


def destination_for(root: Path, landmark: str, instance_id: str) -> Path:
    return root / "poses" / landmark / f"{instance_id}.npy"


def download_one(url: str, destination: Path, timeout: float = 40.0) -> bool:
    if destination.is_file() and destination.stat().st_size > 0:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=timeout)
            if response.status_code == 404:
                raise RuntimeError("404")
            response.raise_for_status()
            temporary.write_bytes(response.content)
            os.replace(temporary, destination)
            return True
        except Exception:
            temporary.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(1.5**attempt)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/lsfb"))
    parser.add_argument("--labels", type=Path, default=Path("configs/labels_lsfb30.json"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips (smoke test)")
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help="confirm you have read and accept CC BY-NC-SA 4.0",
    )
    args = parser.parse_args()

    if not args.accept_license:
        raise SystemExit(
            "Refusing to download without --accept-license.\n"
            "LSFB-ISOL is CC BY-NC-SA 4.0: attribution, non-commercial use, "
            "share-alike. Read docs/data.md and the official terms first."
        )

    root: Path = args.root
    labels = load_labels(args.labels)
    label_set = set(labels)
    instances = load_instances(root / "instances.csv")
    split_ids = {split: fold_ids(root, split) for split in SPLIT_FOLDS}
    records: list[dict[str, str]] = []
    for instance in instances:
        if instance["sign"] not in label_set:
            continue
        for split, ids in split_ids.items():
            if instance["id"] in ids:
                records.append({**instance, "split": split})
                break
    records.sort(key=lambda item: item["id"])
    if args.limit:
        records = records[: args.limit]
    if not records:
        raise SystemExit("no matching clips; check labels and metadata")

    jobs = [
        (
            f"{BASE}/poses/{landmark}/{record['id']}.npy",
            destination_for(root, landmark, record["id"]),
        )
        for record in records
        for landmark in LANDMARKS
    ]
    downloaded = 0
    failed: list[str] = []
    lock = threading.Lock()

    def run(job):
        url, destination = job
        try:
            return destination, download_one(url, destination), None
        except Exception as exc:
            return destination, False, f"{url}: {exc}"

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            _destination, changed, error = future.result()
            with lock:
                if error:
                    failed.append(error)
                elif changed:
                    downloaded += 1
            if index % PROGRESS_EVERY == 0 or index == len(futures):
                print(f"{index}/{len(futures)} files checked; downloaded={downloaded}", flush=True)

    manifest = {
        "dataset": "LSFB-ISOL",
        "variant": "LSFB (Belgian French Sign Language), not LSF France",
        "source": BASE,
        "license": "CC BY-NC-SA 4.0",
        "labels_file": str(args.labels),
        "classes": labels,
        "splits": {
            split: len([r for r in records if r["split"] == split]) for split in SPLIT_FOLDS
        },
        "landmarks": list(LANDMARKS),
        "clips": len(records),
        "downloaded_files": downloaded,
        "failed": failed,
    }
    (root / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: manifest[k] for k in ("classes", "splits", "clips", "failed")}, indent=2))
    if failed:
        print("Some files failed. Re-run the same command to resume.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
