"""Held-out-signer evaluation and deterministic robustness probes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from signbridge.config import SignConfig
from signbridge.data.lsfb import LSFBDataset, load_cache
from signbridge.keypoints import augment_features
from signbridge.metrics import summarize, topk_accuracy
from signbridge.models import build_model
from signbridge.training import collect_logits


def load_checkpoint(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "signbridge-checkpoint-v1":
        raise ValueError(f"{path} is not a SignBridge checkpoint")
    return payload


def load_model_from_checkpoint(
    checkpoint: dict[str, Any],
    config: SignConfig | None = None,
) -> torch.nn.Module:
    from signbridge.config import ModelConfig

    model_config = (
        config.model if config is not None else ModelConfig(**checkpoint["config"]["model"])
    )
    model = build_model(
        checkpoint["model_name"],
        int(checkpoint["input_dim"]),
        int(checkpoint["seq_len"]),
        len(checkpoint["labels"]),
        model_config,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_arrays(
    model: torch.nn.Module,
    features: np.ndarray,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(features, dtype=np.float32))
    loader = DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=False)
    outputs: list[np.ndarray] = []
    for (batch,) in loader:
        outputs.append(torch.softmax(model(batch), dim=1).numpy())
    return np.concatenate(outputs) if outputs else np.zeros((0, 0), dtype=np.float32)


def _augmented(features: np.ndarray, seed: int, **kwargs) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack(
        [augment_features(item.astype(np.float32), rng, **kwargs) for item in features],
        axis=0,
    )


def evaluate_checkpoint(
    checkpoint_path: Path,
    config: SignConfig,
    *,
    split: str = "test",
    robustness: bool = True,
) -> dict[str, Any]:
    checkpoint = load_checkpoint(checkpoint_path)
    model = load_model_from_checkpoint(checkpoint, config)
    labels = [str(label) for label in checkpoint["labels"]]
    dataset = LSFBDataset(config.data.cache, split, use_z=config.data.use_z)
    targets, probabilities = collect_logits(
        model,
        DataLoader(dataset, batch_size=config.train.batch_size, shuffle=False),
        torch.device("cpu"),
    )
    summary = summarize(targets, probabilities, labels)

    signer_scores: dict[str, float] = {}
    for signer in sorted(set(dataset.signer.tolist())):
        mask = dataset.signer == signer
        signer_scores[str(signer)] = round(topk_accuracy(targets[mask], probabilities[mask], 1), 4)
    summary["signers"] = {
        "n": len(signer_scores),
        "top1_by_signer": signer_scores,
        "worst": sorted(signer_scores.items(), key=lambda item: item[1])[:10],
        "best": sorted(signer_scores.items(), key=lambda item: item[1], reverse=True)[:10],
    }
    summary["split"] = split
    summary["dataset"] = "LSFB-ISOL"
    summary["variant"] = "LSFB (Belgian French Sign Language), not LSF France"
    summary["checkpoint"] = str(checkpoint_path)

    if robustness:
        payload = load_cache(config.data.cache, split)
        features = payload["x"].astype(np.float32)
        base = predict_arrays(model, features)
        probes = {
            "clean": features,
            "rotation_10deg": _augmented(
                features, 101, rotation_deg=10.0, scale_range=0, noise_std=0, speed_range=(1.0, 1.0)
            ),
            "scale_10pct": _augmented(
                features, 102, rotation_deg=0, scale_range=0.10, noise_std=0, speed_range=(1.0, 1.0)
            ),
            "noise_0.02": _augmented(
                features, 103, rotation_deg=0, scale_range=0, noise_std=0.02, speed_range=(1.0, 1.0)
            ),
            "speed_0.85x": _augmented(
                features, 104, rotation_deg=0, scale_range=0, noise_std=0, speed_range=(0.85, 0.85)
            ),
        }
        summary["robustness"] = {
            name: round(
                topk_accuracy(
                    targets, base if name == "clean" else predict_arrays(model, values), 1
                ),
                4,
            )
            for name, values in probes.items()
        }
        summary["robustness_note"] = (
            "Synthetic, label-preserving perturbations of held-out signer clips; "
            "not a substitute for a new camera/signers/lighting study."
        )
    return summary


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Held-out evaluation",
        "",
        f"- Dataset: **{report['dataset']}** ({report['variant']})",
        f"- Split: `{report['split']}` (official signer-disjoint folds)",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Clips: `{report['n']}` across `{report['signers']['n']}` signers",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Top-1 | {report['top1']:.1%} |",
        f"| Top-5 | {report['top5']:.1%} |",
        f"| Macro F1 | {report['macro_f1']:.3f} |",
        "",
        "## Per-class results",
        "",
        "| Label | Support | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["per_class"]:
        lines.append(
            f"| {row['label']} | {row['support']} | {row['precision']:.2f} | "
            f"{row['recall']:.2f} | {row['f1']:.2f} |"
        )
    confusion = np.asarray(report.get("confusion", []), dtype=np.int64)
    if confusion.ndim == 2 and confusion.shape[0] == len(report["per_class"]):
        pairs = [
            (
                int(confusion[i, j]),
                str(report["per_class"][i]["label"]),
                str(report["per_class"][j]["label"]),
            )
            for i in range(confusion.shape[0])
            for j in range(confusion.shape[1])
            if i != j and confusion[i, j] > 0
        ]
        pairs.sort(reverse=True)
        lines += [
            "",
            "## Top confusions",
            "",
            "| Target | Predicted as | Count |",
            "| --- | --- | ---: |",
        ]
        for count, target, predicted in pairs[:8]:
            lines.append(f"| {target} | {predicted} | {count} |")
    lines += ["", "## Signer spread", ""]
    worst = report["signers"]["worst"]
    lines.append(
        "Worst held-out signers: " + ", ".join(f"`{signer}` {score:.1%}" for signer, score in worst)
    )
    if "robustness" in report:
        lines += [
            "",
            "## Synthetic robustness probes",
            "",
            "| Probe | Top-1 |",
            "| --- | ---: |",
        ]
        for name, score in report["robustness"].items():
            lines.append(f"| {name} | {score:.1%} |")
        lines += ["", report["robustness_note"]]
    lines += [
        "",
        "> This is a 30-class LSFB isolated-sign benchmark, not a general LSF",
        "> translator. It is not evidence of sentence translation, continuous",
        "> signing, or suitability for medical, legal or critical use.",
        "",
    ]
    return "\n".join(lines)
