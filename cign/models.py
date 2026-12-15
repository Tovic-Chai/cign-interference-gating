"""CIGN and the baselines used in the DSBM benchmark.

Every model takes ``(x, edge_index)`` and returns class scores of shape
``(N, num_classes)``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv
from torch_geometric.utils import to_undirected

from .complex_layers import node_phase
from .conv import CIGNConv, RealCosGatedConv, phase_smoothness_regularizer


class CIGN(nn.Module):
    """Two-layer CIGN node classifier.

    Real input features are lifted to complex numbers with a zero imaginary
    part, passed through two :class:`CIGNConv` layers, and the concatenated
    real and imaginary parts are classified by a real linear layer.
    """

    def __init__(self, in_features: int, hidden_features: int, num_classes: int,
                 gate_alpha: float = 1.0):
        super().__init__()
        self.conv1 = CIGNConv(in_features, hidden_features, gate_alpha=gate_alpha)
        self.conv2 = CIGNConv(hidden_features, hidden_features, gate_alpha=gate_alpha)
        self.classifier = nn.Linear(2 * hidden_features, num_classes)

    def set_gate_alpha(self, alpha: float) -> None:
        """Set the gate strength of every CIGN layer (used by the warmup)."""
        self.conv1.set_gate_alpha(alpha)
        self.conv2.set_gate_alpha(alpha)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        z_real, z_imag = self.conv1(x, torch.zeros_like(x), edge_index)
        z_real, z_imag = self.conv2(z_real, z_imag, edge_index)
        return self.classifier(torch.cat([z_real, z_imag], dim=-1))

    def node_phases(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Per-node representative phase after the first layer."""
        z_real, z_imag = self.conv1(x, torch.zeros_like(x), edge_index)
        return node_phase(z_real, z_imag)

    def regularizer(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Phase-smoothness penalty on the first-layer phases."""
        return phase_smoothness_regularizer(self.node_phases(x, edge_index), edge_index)


class GCN(nn.Module):
    """Two-layer GCN on the symmetrised graph (undirected baseline).

    Without symmetrisation, directed message passing would leak direction
    information through asymmetric in/out neighbourhoods.
    """

    def __init__(self, in_features: int, hidden_features: int, num_classes: int):
        super().__init__()
        self.conv1 = GCNConv(in_features, hidden_features)
        self.conv2 = GCNConv(hidden_features, hidden_features)
        self.classifier = nn.Linear(hidden_features, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        ei = to_undirected(edge_index)
        h = F.relu(self.conv1(x, ei))
        h = F.relu(self.conv2(h, ei))
        return self.classifier(h)


class GAT(nn.Module):
    """Two-layer GAT on the symmetrised graph (undirected baseline)."""

    def __init__(self, in_features: int, hidden_features: int, num_classes: int, heads: int = 4):
        super().__init__()
        self.conv1 = GATConv(in_features, hidden_features, heads=heads, concat=False)
        self.conv2 = GATConv(hidden_features, hidden_features, heads=heads, concat=False)
        self.classifier = nn.Linear(hidden_features, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        ei = to_undirected(edge_index)
        h = F.elu(self.conv1(x, ei))
        h = F.elu(self.conv2(h, ei))
        return self.classifier(h)


class RealCosGated(nn.Module):
    """Real-valued ablation of CIGN: same cos gate, real features.

    The hidden width is doubled to match CIGN's real dimension
    (``hidden`` complex units = ``2 * hidden`` real numbers).
    """

    def __init__(self, in_features: int, hidden_features: int, num_classes: int, num_nodes: int):
        super().__init__()
        self.conv1 = RealCosGatedConv(in_features, 2 * hidden_features, num_nodes)
        self.conv2 = RealCosGatedConv(2 * hidden_features, 2 * hidden_features, num_nodes)
        self.classifier = nn.Linear(2 * hidden_features, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.conv2(self.conv1(x, edge_index), edge_index))


class MagNet(nn.Module):
    """MagNet baseline (static phase encoding of edge direction).

    Thin adapter around ``MagNet_node_classification`` from the
    ``torch-geometric-signed-directed`` package (MIT licence); no MagNet code
    is copied into this repository. The adapter only feeds the real features
    with a zero imaginary part.
    """

    def __init__(self, in_features: int, hidden_features: int, num_classes: int,
                 K: int = 1, q: float = 0.25):
        super().__init__()
        from torch_geometric_signed_directed.nn import MagNet_node_classification

        self.net = MagNet_node_classification(
            num_features=in_features,
            hidden=hidden_features,
            label_dim=num_classes,
            K=K,
            q=q,
            layer=2,
            dropout=0.0,
            trainable_q=False,
            activation=True,
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.net(x, x * 0.0, edge_index)
