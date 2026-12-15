"""Directed-flow benchmark on DSBM graphs (paper Sections 4.3-4.4, Table 1, Figure 2).

For each flow strength and seed, a 3-cluster, 300-node DSBM graph is built in
which only edge direction separates the clusters. GCN, GAT (both on the
symmetrised graph), RealCosGated, CIGN and MagNet are trained for 200 epochs;
the test accuracy at the epoch with the best validation accuracy is reported.

Usage:
    python run_dsbm_benchmark.py                      # full sweep, 5 flows x 5 seeds
    python run_dsbm_benchmark.py --flows 0.95         # one flow value
    python run_dsbm_benchmark.py --device cuda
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
    CIGN, GAT, GCN, MagNet, RealCosGated, TrainConfig, count_params, dsbm_graph,
    resolve_device, set_seed, train_model,
)

NUM_NODES = 300
NUM_CLUSTERS = 3
P_EDGE = 0.3
FEATURE_DIM = 16
STYLE = {  # colour, marker
    "GCN": ("gray", "^"), "GAT": ("darkgray", "v"), "RealCosGated": ("C4", "D"),
    "MagNet": ("C2", "s"), "CIGN": ("C0", "o"),
}


def build_models(hidden: int) -> dict:
    # Construction order matters for reproducibility: it fixes how the seeded
    # RNG is consumed by the weight initialisers.
    return {
        "GCN": GCN(FEATURE_DIM, hidden, NUM_CLUSTERS),
        "GAT": GAT(FEATURE_DIM, hidden, NUM_CLUSTERS, heads=4),
        "RealCosGated": RealCosGated(FEATURE_DIM, hidden, NUM_CLUSTERS, num_nodes=NUM_NODES),
        "CIGN": CIGN(FEATURE_DIM, hidden, NUM_CLUSTERS),
        "MagNet": MagNet(FEATURE_DIM, hidden, NUM_CLUSTERS, K=1, q=0.25),
    }


def run_seed(seed: int, flow: float, hidden: int, epochs: int, device) -> dict:
    set_seed(seed)
    data = dsbm_graph(num_nodes=NUM_NODES, num_clusters=NUM_CLUSTERS, p=P_EDGE,
                      flow_strength=flow, feature_dim=FEATURE_DIM, seed=seed).to(device)
    results = {}
    for name, model in build_models(hidden).items():
        model = model.to(device)
        if name == "CIGN":
            cfg = TrainConfig(epochs=epochs, lr=0.01, weight_decay=5e-4,
                              phase_reg_weight=0.001, gate_warmup_epochs=50)
        else:
            cfg = TrainConfig(epochs=epochs, lr=0.01, weight_decay=5e-4)
        out = train_model(model, data, cfg)
        results[name] = {"test_acc": out["best_test_acc"], "test_f1": out["best_test_f1"],
                         "params": count_params(model)}
    return results


def aggregate(per_seed: list) -> dict:
    summary = {}
    for name in per_seed[0]:
        accs = np.array([r[name]["test_acc"] for r in per_seed])
        f1s = np.array([r[name]["test_f1"] for r in per_seed])
        ddof = 1 if len(accs) > 1 else 0
        summary[name] = {
            "acc_mean": float(accs.mean()), "acc_std": float(accs.std(ddof=ddof)),
            "f1_mean": float(f1s.mean()), "f1_std": float(f1s.std(ddof=ddof)),
            "params": per_seed[0][name]["params"], "per_seed_acc": accs.tolist(),
        }
    return summary


def plot(results: dict, flows: list, n_seeds: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for name, (colour, marker) in STYLE.items():
        means = [results[str(f)][name]["acc_mean"] for f in flows]
        stds = [results[str(f)][name]["acc_std"] for f in flows]
        ax.errorbar(flows, means, yerr=stds, label=name, color=colour, marker=marker, capsize=3,
                    lw=2 if name == "CIGN" else 1.3, markersize=6)
    ax.axhline(1.0 / NUM_CLUSTERS, color="red", ls="--", lw=1, label="chance (0.333)")
    ax.set_xlabel("flow strength (direction asymmetry)")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(flows)
    ax.set_title(f"DSBM benchmark (N={NUM_NODES}, K={NUM_CLUSTERS}, {n_seeds} seeds)", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flows", type=float, nargs="+", default=[0.55, 0.65, 0.75, 0.85, 0.95])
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

    results = {}
    for flow in args.flows:
        per_seed = []
        for seed in args.seeds:
            r = run_seed(seed, flow, args.hidden, args.epochs, device)
            per_seed.append(r)
            print(f"flow {flow:.2f} seed {seed}: " + "  ".join(f"{k}={v['test_acc']:.3f}" for k, v in r.items()))
        results[str(flow)] = aggregate(per_seed)
        print(f"flow {flow:.2f} mean: " + "  ".join(f"{k}={v['acc_mean']:.3f}" for k, v in results[str(flow)].items()))

    config = {"num_nodes": NUM_NODES, "num_clusters": NUM_CLUSTERS, "p_edge": P_EDGE,
              "feature_dim": FEATURE_DIM, "flows": args.flows, "seeds": args.seeds,
              "epochs": args.epochs, "hidden": args.hidden, "lr": 0.01, "weight_decay": 5e-4,
              "cign_phase_reg_weight": 0.001, "cign_gate_warmup_epochs": 50,
              "model_selection": "test accuracy at the epoch with the best validation accuracy",
              "device": str(device)}
    with open(args.out_dir / "dsbm_benchmark.json", "w", encoding="utf-8") as f:
        json.dump({"config": config, "results": results}, f, indent=2)

    with open(args.out_dir / "dsbm_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["flow", "model", "acc_mean", "acc_std", "f1_mean", "f1_std", "params"]
                        + [f"seed_{s}" for s in args.seeds])
        for flow in args.flows:
            for name, s in results[str(flow)].items():
                writer.writerow([flow, name, f"{s['acc_mean']:.4f}", f"{s['acc_std']:.4f}",
                                 f"{s['f1_mean']:.4f}", f"{s['f1_std']:.4f}", s["params"]]
                                + [f"{v:.4f}" for v in s["per_seed_acc"]])

    plot(results, args.flows, len(args.seeds), args.out_dir / "dsbm_benchmark.png")

    names = list(STYLE)
    print("\nmean test accuracy over seeds")
    print("flow  " + "".join(f"{n:>14s}" for n in names))
    for flow in args.flows:
        print(f"{flow:.2f}  " + "".join(f"{results[str(flow)][n]['acc_mean']:>14.3f}" for n in names))
    print(f"done in {time.time() - start:.1f}s; outputs in {args.out_dir.name}/")


if __name__ == "__main__":
    main()
