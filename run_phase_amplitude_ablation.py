"""Phase vs. amplitude lesion experiment (paper Section 4.2, Figure 1).

For each seed:
  1. build the two-class signal/noise graph (80 targets, 5 signal and
     5 noise neighbours each);
  2. train a two-layer CIGN on it;
  3. lesion the trained complex weights in two ways and measure accuracy on
     the 80 labelled target nodes:
       * amplitude destroyed: |W| set to a per-layer constant, arg(W) kept;
       * phase destroyed:     |W| kept, arg(W) redrawn from Uniform[0, 2*pi).

Usage:
    python run_phase_amplitude_ablation.py
    python run_phase_amplitude_ablation.py --seeds 0 1 --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cign import (  # noqa: E402
    CIGN, SignalNoiseConfig, TrainConfig, accuracy, lesion_complex_weights,
    resolve_device, set_seed, signal_noise_graph, train_model,
)

# condition name -> lesion mode
CONDITIONS = {"original": "none", "amplitude_destroyed": "amplitude", "phase_destroyed": "phase"}
GRAPH = dict(num_targets=80, num_classes=2, feature_dim=8, k_signal=5, k_noise=5, signal_strength=1.0)
MIN_TRAIN_ACC = 0.7
MAX_ATTEMPTS = 3


def train_base_model(data, seed: int, hidden: int, epochs: int, device):
    """Train CIGN; retrain with seed + 100 * k if the final training accuracy
    is below ``MIN_TRAIN_ACC`` (at most ``MAX_ATTEMPTS`` attempts). A lesion is
    only informative relative to a base model that has fitted the task."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        set_seed(seed + 100 * (attempt - 1))
        model = CIGN(GRAPH["feature_dim"], hidden, GRAPH["num_classes"]).to(device)
        cfg = TrainConfig(epochs=epochs, lr=0.01, weight_decay=5e-4,
                          phase_reg_weight=0.001, gate_warmup_epochs=50)
        final_train_acc = train_model(model, data, cfg)["final_train_acc"]
        if final_train_acc >= MIN_TRAIN_ACC:
            break
    else:
        print(f"  warning: train accuracy {final_train_acc:.3f} < {MIN_TRAIN_ACC} after {MAX_ATTEMPTS} attempts")
    return model, attempt, final_train_acc


def plot(summary: dict, n_seeds: int, path: Path) -> None:
    names = list(CONDITIONS)
    means = [summary[n]["mean"] for n in names]
    stds = [summary[n]["std"] for n in names]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bars = ax.bar(["original", "amplitude destroyed\n(phase kept)", "phase destroyed\n(amplitude kept)"],
                  means, yerr=stds, capsize=5, color=["C0", "C2", "C3"])
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, 0.03, f"{m:.3f}", ha="center", color="white", fontsize=10)
    ax.axhline(0.5, color="gray", ls="--", lw=1, label="chance (0.5)")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy on target nodes")
    ax.set_title(f"Phase vs. amplitude lesion (signal/noise graph, {n_seeds} seeds)", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--threads", type=int, default=4,
                        help="CPU threads for PyTorch (the graphs are tiny; more threads are slower)")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    per_seed = []
    for seed in args.seeds:
        data = signal_noise_graph(SignalNoiseConfig(seed=seed, **GRAPH)).to(device)
        model, attempts, train_acc = train_base_model(data, seed, args.hidden, args.epochs, device)
        scores = {name: accuracy(lesion_complex_weights(model, mode, seed=seed), data, data.train_mask)
                  for name, mode in CONDITIONS.items()}
        per_seed.append({"seed": seed, "attempts": attempts, "final_train_acc": train_acc, **scores})
        print(f"seed {seed}: " + "  ".join(f"{k}={v:.4f}" for k, v in scores.items())
              + f"  (attempts={attempts})")

    summary = {}
    for name in CONDITIONS:
        vals = np.array([r[name] for r in per_seed])
        summary[name] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "per_seed": vals.tolist(),
        }

    config = {"graph": GRAPH, "seeds": args.seeds, "epochs": args.epochs, "hidden": args.hidden,
              "lr": 0.01, "weight_decay": 5e-4, "phase_reg_weight": 0.001, "gate_warmup_epochs": 50,
              "min_train_acc": MIN_TRAIN_ACC, "max_attempts": MAX_ATTEMPTS, "device": str(device),
              "evaluated_on": "the 80 labelled target nodes (these are also the training nodes)"}
    with open(args.out_dir / "phase_amplitude_ablation.json", "w", encoding="utf-8") as f:
        json.dump({"config": config, "summary": summary, "per_seed": per_seed}, f, indent=2)

    with open(args.out_dir / "phase_amplitude_ablation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "acc_mean", "acc_std"] + [f"seed_{s}" for s in args.seeds])
        for name in CONDITIONS:
            s = summary[name]
            writer.writerow([name, f"{s['mean']:.4f}", f"{s['std']:.4f}"] + [f"{v:.4f}" for v in s["per_seed"]])

    plot(summary, len(args.seeds), args.out_dir / "phase_amplitude_ablation.png")

    print("\nsummary (mean +/- std over seeds)")
    for name in CONDITIONS:
        print(f"  {name:<20s} {summary[name]['mean']:.4f} +/- {summary[name]['std']:.4f}")
    print(f"done in {time.time() - start:.1f}s; outputs in {args.out_dir.name}/")


if __name__ == "__main__":
    main()
