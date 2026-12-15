"""Synthetic graphs.

* :func:`signal_noise_graph` - each labelled target node receives directed
  edges from ``k_signal`` neighbours whose features encode its class and from
  ``k_noise`` neighbours with random features. Used for the phase/amplitude
  lesion experiment.
* :func:`dsbm_graph` - a directed stochastic block model in which only the
  direction of edges carries cluster information. Used for the benchmark.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data


@dataclass
class SignalNoiseConfig:
    num_targets: int = 80
    num_classes: int = 2
    feature_dim: int = 8
    k_signal: int = 5
    k_noise: int = 5
    signal_strength: float = 1.0
    seed: int = 0


def signal_noise_graph(cfg: SignalNoiseConfig) -> Data:
    """Directed signal/noise graph.

    Node layout (``N = num_targets * (1 + k_signal + k_noise)``):
      * nodes ``[0, num_targets)`` are targets; they have zero features and a
        class label drawn uniformly at random;
      * the next ``num_targets * k_signal`` nodes are signal neighbours with
        features ``prototype[label of their target] + 0.1 * noise``, where
        each class prototype is a random unit vector times ``signal_strength``;
      * the last ``num_targets * k_noise`` nodes are noise neighbours with
        i.i.d. standard normal features.

    Edges point from every signal/noise neighbour to its target. Only targets
    are labelled (``y = -1`` elsewhere) and ``train_mask`` marks all targets.
    """
    rng = np.random.default_rng(cfg.seed)

    prototypes = rng.standard_normal((cfg.num_classes, cfg.feature_dim))
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
    prototypes *= cfg.signal_strength

    target_ids = np.arange(cfg.num_targets)
    target_labels = rng.integers(low=0, high=cfg.num_classes, size=cfg.num_targets)
    target_features = np.zeros((cfg.num_targets, cfg.feature_dim))

    n_signal = cfg.num_targets * cfg.k_signal
    signal_ids = cfg.num_targets + np.arange(n_signal)
    signal_owner = np.repeat(target_ids, cfg.k_signal)
    signal_features = np.zeros((n_signal, cfg.feature_dim))
    for s in range(n_signal):
        proto = prototypes[target_labels[signal_owner[s]]]
        signal_features[s] = proto + 0.1 * rng.standard_normal(cfg.feature_dim)

    n_noise = cfg.num_targets * cfg.k_noise
    noise_ids = cfg.num_targets + n_signal + np.arange(n_noise)
    noise_owner = np.repeat(target_ids, cfg.k_noise)
    noise_features = rng.standard_normal((n_noise, cfg.feature_dim))

    edges_src = np.concatenate([signal_ids, noise_ids])
    edges_dst = np.concatenate([signal_owner, noise_owner])

    x = np.concatenate([target_features, signal_features, noise_features], axis=0).astype(np.float32)
    num_nodes = x.shape[0]
    labels = np.full(num_nodes, -1, dtype=np.int64)
    labels[target_ids] = target_labels
    train_mask = np.zeros(num_nodes, dtype=bool)
    train_mask[target_ids] = True

    return Data(
        x=torch.from_numpy(x),
        edge_index=torch.tensor(np.stack([edges_src, edges_dst]), dtype=torch.long),
        y=torch.from_numpy(labels),
        train_mask=torch.from_numpy(train_mask),
    )


def dsbm_graph(
    num_nodes: int = 300,
    num_clusters: int = 3,
    p: float = 0.3,
    flow_strength: float = 0.95,
    feature_dim: int = 16,
    seed: int = 0,
) -> Data:
    """Directed stochastic block model where only edge direction is informative.

    Built with ``DSBM`` from ``torch-geometric-signed-directed``. The meta-graph
    ``F`` is cyclic::

        F[k, k]             = 0.5
        F[k, (k+1) % K]     = flow_strength
        F[(k+1) % K, k]     = 1 - flow_strength
        all other entries   = 0.5

    so ``F[i, j] + F[j, i] = 1`` for every pair: the undirected edge density is
    the same for all cluster pairs and only the direction asymmetry separates
    the clusters. Node features are i.i.d. Gaussian for every cluster. Nodes
    are split 60/20/20 into train/validation/test masks.

    ``DSBM`` draws the node permutation from NumPy's global RNG and the edges
    from Python's global ``random`` module (through networkx). Both are seeded
    here, so the graph is a function of ``seed``.
    """
    from torch_geometric_signed_directed.data import DSBM

    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    F = 0.5 * np.ones((num_clusters, num_clusters))
    for k in range(num_clusters):
        F[k, (k + 1) % num_clusters] = flow_strength
        F[(k + 1) % num_clusters, k] = 1.0 - flow_strength

    adjacency, labels = DSBM(N=num_nodes, K=num_clusters, p=p, F=F, size_ratio=1.0)
    coo = adjacency.tocoo()
    edge_index = torch.tensor(np.stack([coo.row, coo.col]), dtype=torch.long)

    x = torch.from_numpy(rng.standard_normal((num_nodes, feature_dim)).astype(np.float32))
    y = torch.from_numpy(labels.astype(np.int64))

    perm = rng.permutation(num_nodes)
    n_train = int(0.6 * num_nodes)
    n_val = int(0.2 * num_nodes)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[perm[:n_train]] = True
    val_mask[perm[n_train:n_train + n_val]] = True
    test_mask[perm[n_train + n_val:]] = True

    return Data(x=x, edge_index=edge_index, y=y,
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
