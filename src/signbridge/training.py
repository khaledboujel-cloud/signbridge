"""Training loop for isolated LSFB signs."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from signbridge.config import SignConfig
from signbridge.data.lsfb import LSFBDataset, class_counts, load_labels
from signbridge.keypoints import feature_dim
from signbridge.metrics import summarize
from signbridge.models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))


def _loader(dataset: LSFBDataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
        pin_memory=False,
    )


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for features, labels in loader:
        logits = model(features.to(device))
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        targets.append(labels.numpy())
    return np.concatenate(targets), np.concatenate(probabilities)


def _evaluate(
    model: nn.Module,
    dataset: LSFBDataset,
    batch_size: int,
    device: torch.device,
    labels: list[str],
) -> dict[str, object]:
    targets, probabilities = collect_logits(model, _loader(dataset, batch_size, False), device)
    return summarize(targets, probabilities, labels)


def train_model(
    config: SignConfig,
    *,
    output: Path,
    log_path: Path | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    set_seed(config.train.seed)
    torch.set_num_threads(config.train.num_threads)
    device = torch.device("cpu")
    labels = load_labels(config.data.labels)
    input_dim = feature_dim(config.data.use_z)
    train_dataset = LSFBDataset(
        config.data.cache,
        "train",
        augment=True,
        seed=config.train.seed,
        use_z=config.data.use_z,
    )
    val_dataset = LSFBDataset(config.data.cache, "val", use_z=config.data.use_z)
    name = model_name or ("baseline" if config.train.baseline else "transformer")
    model = build_model(name, input_dim, config.data.seq_len, len(labels), config.model)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.train.label_smoothing)
    train_loader = _loader(train_dataset, config.train.batch_size, True)
    counts = class_counts(config.data.cache, "train", len(labels))
    history: list[dict[str, Any]] = []
    best_accuracy = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    stale = 0
    output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.train.epochs + 1):
        train_dataset.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        seen = 0
        correct = 0
        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = loss_fn(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * targets.size(0)
            seen += targets.size(0)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
        val = _evaluate(model, val_dataset, config.train.batch_size, device, labels)
        row = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(seen, 1), 5),
            "train_top1": round(correct / max(seen, 1), 4),
            "val_top1": val["top1"],
            "val_top5": val["top5"],
            "val_macro_f1": val["macro_f1"],
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if float(val["top1"]) > best_accuracy:
            best_accuracy = float(val["top1"])
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= config.train.patience:
                print(f"early stopping at epoch {epoch}", flush=True)
                break

    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    checkpoint = {
        "format": "signbridge-checkpoint-v1",
        "version": "0.1.0",
        "dataset": "LSFB-ISOL",
        "variant": "LSFB (Belgian French Sign Language), not LSF France",
        "license": "CC BY-NC-SA 4.0 (model trained on LSFB-ISOL)",
        "labels": labels,
        "model_name": name,
        "input_dim": input_dim,
        "seq_len": config.data.seq_len,
        "use_z": config.data.use_z,
        "config": config.as_dict(),
        "config_fingerprint": config.fingerprint,
        "class_counts": counts.tolist(),
        "best_epoch": best_epoch,
        "best_val_top1": best_accuracy,
        "state_dict": best_state,
    }
    torch.save(checkpoint, output)
    return {
        "checkpoint": str(output),
        "model_name": name,
        "labels": labels,
        "best_epoch": best_epoch,
        "best_val_top1": best_accuracy,
        "history": history,
        "class_counts": counts.tolist(),
        "config": config.as_dict(),
    }
