"""Command line entry point for SignBridge."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from signbridge import __version__
from signbridge.config import ConfigError, load_config
from signbridge.data.lsfb import LSFBDataset, build_cache, load_labels
from signbridge.evaluation import evaluate_checkpoint, render_markdown
from signbridge.training import train_model

EXIT_OK = 0
EXIT_ERROR = 1


def _cmd_download(args: argparse.Namespace) -> int:
    script = Path(__file__).resolve().parents[2] / "scripts" / "download_lsfb.py"
    command = [
        sys.executable,
        str(script),
        "--root",
        str(args.root),
        "--labels",
        str(args.labels),
        "--workers",
        str(args.workers),
    ]
    if args.limit:
        command += ["--limit", str(args.limit)]
    if args.accept_license:
        command.append("--accept-license")
    return subprocess.call(command)


def _cmd_prepare(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    manifest = build_cache(
        config.data.root,
        load_labels(config.data.labels),
        config.data.cache,
        seq_len=config.data.seq_len,
        use_z=config.data.use_z,
    )
    print(json.dumps(manifest["splits"], indent=2))
    print(f"cache: {config.data.cache}")
    return EXIT_OK


def _cmd_train(args: argparse.Namespace) -> int:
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
    return EXIT_OK


def _cmd_evaluate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    report = evaluate_checkpoint(
        args.checkpoint,
        config,
        split=args.split,
        robustness=not args.no_robustness,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"json: {args.out}")
    print(f"markdown: {args.markdown}")
    return EXIT_OK


def _cmd_demo(args: argparse.Namespace) -> int:
    from signbridge.demo.webcam import run_demo

    return run_demo(
        checkpoint=args.checkpoint,
        mode=args.mode,
        camera=args.camera,
        video=args.video,
        task_model=args.task_model,
        tts=args.tts,
        left_handed=args.left_handed,
        save=args.save,
        max_frames=args.max_frames,
        show_window=not args.no_window,
    )


def _cmd_doctor(args: argparse.Namespace) -> int:
    print(f"signbridge {__version__}")
    print(f"python {sys.version.split()[0]}")
    config = None
    try:
        config = load_config(args.config)
        print(f"config: valid ({config.fingerprint[:12]})")
    except ConfigError as exc:
        print(f"config: invalid ({exc})")
    print(f"alphabet asset: {Path('assets/alphabet/letters.json').is_file()}")
    print(f"holistic task: {Path('models/holistic_landmarker.task').is_file()}")
    for label, path in (
        ("data instances", Path("data/lsfb/instances.csv")),
        ("feature cache", Path("data/lsfb/features/manifest.json")),
        ("sign checkpoint", Path("models/signs_lsfb.pt")),
    ):
        print(f"{label}: {path.is_file()} ({path})")
    if config is not None and config.data.cache.is_dir():
        for split in ("train", "val", "test"):
            try:
                dataset = LSFBDataset(config.data.cache, split)
                print(f"cache {split}: {len(dataset)} clips")
            except Exception as exc:
                print(f"cache {split}: unavailable ({exc})")
    try:
        import cv2

        print(f"opencv: {cv2.__version__}")
    except ImportError:
        print("opencv: missing")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="signbridge",
        description="LSFB alphabet and isolated-sign recognition with honest evaluation.",
    )
    parser.add_argument("--version", action="version", version=f"signbridge {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser("download", help="download selected LSFB-ISOL pose clips")
    download.add_argument("--root", type=Path, default=Path("data/lsfb"))
    download.add_argument("--labels", type=Path, default=Path("configs/labels_lsfb30.json"))
    download.add_argument("--workers", type=int, default=16)
    download.add_argument("--limit", type=int, default=0)
    download.add_argument("--accept-license", action="store_true")
    download.set_defaults(func=_cmd_download)

    prepare = sub.add_parser("prepare", help="build normalized feature caches")
    prepare.add_argument("-c", "--config", type=Path, default=Path("configs/signs_lsfb.yaml"))
    prepare.set_defaults(func=_cmd_prepare)

    train = sub.add_parser("train", help="train the isolated-sign model")
    train.add_argument("-c", "--config", type=Path, default=Path("configs/signs_lsfb.yaml"))
    train.add_argument("--output", type=Path, default=Path("models/signs_lsfb.pt"))
    train.add_argument("--log", type=Path, default=Path("reports/train_log.json"))
    train.add_argument("--summary", type=Path, default=Path("reports/train_summary.json"))
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--baseline", action="store_true")
    train.set_defaults(func=_cmd_train)

    evaluate = sub.add_parser("evaluate", help="evaluate on official signer-disjoint test folds")
    evaluate.add_argument("-c", "--config", type=Path, default=Path("configs/signs_lsfb.yaml"))
    evaluate.add_argument("--checkpoint", type=Path, default=Path("models/signs_lsfb.pt"))
    evaluate.add_argument("--split", choices=["val", "test"], default="test")
    evaluate.add_argument("--out", type=Path, default=Path("reports/eval_signs.json"))
    evaluate.add_argument("--markdown", type=Path, default=Path("reports/eval_signs.md"))
    evaluate.add_argument("--no-robustness", action="store_true")
    evaluate.set_defaults(func=_cmd_evaluate)

    demo = sub.add_parser("demo", help="run the OpenCV webcam demo")
    demo.add_argument("--checkpoint", type=Path, default=Path("models/signs_lsfb.pt"))
    demo.add_argument("--mode", choices=["alphabet", "signs"], default="alphabet")
    demo.add_argument("--camera", type=int, default=0)
    demo.add_argument("--video", type=Path, default=None)
    demo.add_argument("--task-model", type=Path, default=Path("models/holistic_landmarker.task"))
    demo.add_argument("--tts", action="store_true")
    demo.add_argument("--left-handed", action="store_true")
    demo.add_argument("--save", type=Path, default=None)
    demo.add_argument("--max-frames", type=int, default=0)
    demo.add_argument("--no-window", action="store_true")
    demo.set_defaults(func=_cmd_demo)

    doctor = sub.add_parser("doctor", help="check assets, cache and config")
    doctor.add_argument("-c", "--config", type=Path, default=Path("configs/signs_lsfb.yaml"))
    doctor.set_defaults(func=_cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
