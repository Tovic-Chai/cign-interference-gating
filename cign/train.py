"""Training loop for transductive node classification."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score


@dataclass
class TrainConfig:
    epochs: int = 200
    lr: float = 0.01
    weight_decay: float = 5e-4
    phase_reg_weight: float = 0.0   # weight of the phase-smoothness penalty (CIGN only)
    gate_warmup_epochs: int = 0     # if > 0, ramp the gate strength from 0 to 1 over this many epochs
    verbose: bool = False
    log_every: int = 50


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch global RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    """Map ``"cpu"``, ``"cuda"`` or ``"auto"`` to a torch device."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def accuracy(model: nn.Module, data, mask: torch.Tensor) -> float:
    """Accuracy of ``model`` on the nodes selected by ``mask`` (eval mode)."""
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index)[mask].argmax(dim=-1)
    return float((pred == data.y[mask]).sum().item()) / int(mask.sum().item())


def _masked_scores(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, with_f1: bool = False):
    pred = logits[mask].argmax(dim=-1).cpu().numpy()
    true = y[mask].cpu().numpy()
    acc = float((pred == true).mean())
    f1 = float(f1_score(true, pred, average="macro", zero_division=0)) if with_f1 else None
    return acc, f1


def train_model(model: nn.Module, data, cfg: TrainConfig) -> dict:
    """Full-batch training with Adam on ``data.train_mask``.

    If ``data`` has validation and test masks, the test accuracy and macro-F1
    are recorded at the epoch with the highest validation accuracy (first
    such epoch on ties).

    For models with ``set_gate_alpha`` (CIGN), the gate strength is ramped as
    ``alpha(t) = min(1, (t + 1) / gate_warmup_epochs)``; for models with
    ``regularizer`` the phase-smoothness penalty is added with weight
    ``phase_reg_weight``.

    Returns a dict with ``final_train_acc``, ``best_val_acc``,
    ``best_test_acc`` and ``best_test_f1``.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    has_split = getattr(data, "val_mask", None) is not None and getattr(data, "test_mask", None) is not None

    best_val, best_test_acc, best_test_f1 = -1.0, 0.0, 0.0
    train_acc = 0.0

    for epoch in range(cfg.epochs):
        if cfg.gate_warmup_epochs > 0 and hasattr(model, "set_gate_alpha"):
            model.set_gate_alpha(min(1.0, (epoch + 1) / cfg.gate_warmup_epochs))

        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        if cfg.phase_reg_weight > 0 and hasattr(model, "regularizer"):
            loss = loss + cfg.phase_reg_weight * model.regularizer(data.x, data.edge_index)
        loss.backward()
        optimizer.step()

        # Evaluate the updated weights.
        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
        train_acc, _ = _masked_scores(logits, data.y, data.train_mask)

        if has_split:
            val_acc, _ = _masked_scores(logits, data.y, data.val_mask)
            if val_acc > best_val:
                best_val = val_acc
                best_test_acc, best_test_f1 = _masked_scores(logits, data.y, data.test_mask, with_f1=True)

        if cfg.verbose and (epoch + 1) % cfg.log_every == 0:
            msg = f"  [{type(model).__name__}] epoch {epoch + 1:4d}  loss={loss.item():.4f}  train_acc={train_acc:.3f}"
            if has_split:
                msg += f"  val_acc={val_acc:.3f}"
            print(msg)

    return {
        "final_train_acc": train_acc,
        "best_val_acc": best_val,
        "best_test_acc": best_test_acc,
        "best_test_f1": best_test_f1,
    }
