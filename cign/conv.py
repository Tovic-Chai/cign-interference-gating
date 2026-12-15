"""Message-passing layers.

CIGN layer (message from node j to node i)::

    g(i, j)  = cos(theta_i - theta_j)
    m_{j->i} = g(i, j) * W z_j
    h_i      = modReLU( sum_{j in N(i)} m_{j->i} + W_self z_i )

``theta_i`` is one phase per node (see :func:`cign.complex_layers.node_phase`).
The gate lies in [-1, +1], so it can express constructive (+1), no (0) and
destructive (-1) interference. It adds no parameters.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .complex_layers import ComplexLinear, ComplexPair, ModReLU, node_phase


def _scatter_add(messages: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    out = torch.zeros(num_nodes, messages.size(-1), dtype=messages.dtype, device=messages.device)
    return out.index_add_(0, dst, messages)


class CIGNConv(nn.Module):
    """One CIGN message-passing layer with cos(delta theta) interference gating.

    Parameters
    ----------
    gate_alpha : float in [0, 1]
        Gate strength: ``gate = (1 - alpha) + alpha * cos(delta theta)``.
        ``alpha = 1`` is the pure interference gate used in the paper;
        ``alpha = 0`` disables gating. Training ramps alpha from 0 to 1
        ("gate warmup", see :class:`cign.train.TrainConfig`).
    """

    def __init__(self, in_features: int, out_features: int, use_self_loop: bool = True,
                 gate_alpha: float = 1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_self_loop = use_self_loop
        # A buffer, not a parameter: it is changed by the warmup schedule only.
        self.register_buffer("gate_alpha", torch.tensor(float(gate_alpha)))

        self.lin_neighbour = ComplexLinear(in_features, out_features)
        if use_self_loop:
            self.lin_self = ComplexLinear(in_features, out_features)
        self.act = ModReLU(out_features)

    def set_gate_alpha(self, alpha: float) -> None:
        self.gate_alpha.fill_(float(alpha))

    def forward(self, z_real: torch.Tensor, z_imag: torch.Tensor,
                edge_index: torch.Tensor) -> ComplexPair:
        theta = node_phase(z_real, z_imag)                      # (N,)
        m_real, m_imag = self.lin_neighbour(z_real, z_imag)     # W z_j for every node

        src, dst = edge_index[0], edge_index[1]
        cos_gate = torch.cos(theta[dst] - theta[src])           # (E,)
        gate = ((1.0 - self.gate_alpha) + self.gate_alpha * cos_gate).unsqueeze(-1)

        num_nodes = m_real.size(0)
        out_real = _scatter_add(gate * m_real[src], dst, num_nodes)
        out_imag = _scatter_add(gate * m_imag[src], dst, num_nodes)

        if self.use_self_loop:
            s_real, s_imag = self.lin_self(z_real, z_imag)
            out_real = out_real + s_real
            out_imag = out_imag + s_imag

        return self.act(out_real, out_imag)


class RealCosGatedConv(nn.Module):
    """Real-valued ablation of the CIGN layer.

    Same cos gate, but the features are real and the phase is a learned
    scalar per node (transductive setting)::

        gate    = cos(s_i - s_j)
        h_i_new = ReLU( sum_j gate * Linear(h_j) + Linear_self(h_i) )

    It tests whether the complex-valued geometry matters, or whether a scalar
    cos gate over real features gives the same benefit.
    """

    def __init__(self, in_features: int, out_features: int, num_nodes: int):
        super().__init__()
        self.lin_neighbour = nn.Linear(in_features, out_features)
        self.lin_self = nn.Linear(in_features, out_features)
        # Upper bound approximately 2*pi; the literal is kept as in the original runs.
        self.node_phase = nn.Parameter(torch.empty(num_nodes).uniform_(0.0, 6.2831853))
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        msg_in = self.lin_neighbour(x)
        src, dst = edge_index[0], edge_index[1]
        gate = torch.cos(self.node_phase[dst] - self.node_phase[src]).unsqueeze(-1)
        out = _scatter_add(gate * msg_in[src], dst, msg_in.size(0))
        return self.act(out + self.lin_self(x))


def phase_smoothness_regularizer(theta: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Mean over edges of ``1 - cos(delta theta)``.

    Penalises large phase gaps along edges, which damps phase oscillation in
    early training.
    """
    src, dst = edge_index[0], edge_index[1]
    return (1.0 - torch.cos(theta[dst] - theta[src])).mean()
