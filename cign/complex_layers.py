"""Complex-valued building blocks.

Complex tensors are represented as a pair ``(z_real, z_imag)`` of real tensors,
so every operation runs on standard PyTorch kernels.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ComplexPair = Tuple[torch.Tensor, torch.Tensor]


class ComplexLinear(nn.Module):
    """Complex linear map ``y = W z + b`` with complex ``W``, ``z`` and ``b``.

    Implemented with two real matrices via
    ``(a + ib)(x + iy) = (ax - by) + i(ay + bx)``.

    Initialisation (as in Deep Complex Networks, ICLR 2018):
      * magnitude ~ Rayleigh(sigma), sigma = 1 / sqrt(in_features)
      * phase     ~ Uniform[0, 2*pi)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.W_real = nn.Parameter(torch.empty(out_features, in_features))
        self.W_imag = nn.Parameter(torch.empty(out_features, in_features))

        if bias:
            self.b_real = nn.Parameter(torch.zeros(out_features))
            self.b_imag = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("b_real", None)
            self.register_parameter("b_imag", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        sigma = 1.0 / math.sqrt(self.in_features)
        # Rayleigh magnitudes by inverse-CDF sampling.
        u = torch.empty(self.out_features, self.in_features).uniform_(0.0, 1.0)
        magnitudes = sigma * torch.sqrt(-2.0 * torch.log(u.clamp_min(1e-12)))
        phases = torch.empty(self.out_features, self.in_features).uniform_(0.0, 2.0 * math.pi)

        with torch.no_grad():
            self.W_real.copy_(magnitudes * torch.cos(phases))
            self.W_imag.copy_(magnitudes * torch.sin(phases))
            if self.b_real is not None:
                self.b_real.zero_()
                self.b_imag.zero_()

    def forward(self, z_real: torch.Tensor, z_imag: torch.Tensor) -> ComplexPair:
        out_real = F.linear(z_real, self.W_real) - F.linear(z_imag, self.W_imag)
        out_imag = F.linear(z_real, self.W_imag) + F.linear(z_imag, self.W_real)
        if self.b_real is not None:
            out_real = out_real + self.b_real
            out_imag = out_imag + self.b_imag
        return out_real, out_imag


class ModReLU(nn.Module):
    """modReLU activation: ``ReLU(|z| + b) * z / |z|``.

    Applies the non-linearity to the magnitude and keeps the phase.
    """

    def __init__(self, num_features: int, eps: float = 1e-6):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(num_features))
        self.eps = eps

    def forward(self, z_real: torch.Tensor, z_imag: torch.Tensor) -> ComplexPair:
        magnitude = torch.sqrt(z_real.pow(2) + z_imag.pow(2) + self.eps)
        scale = F.relu(magnitude + self.b) / magnitude
        return scale * z_real, scale * z_imag


def node_phase(z_real: torch.Tensor, z_imag: torch.Tensor) -> torch.Tensor:
    """One representative phase per node ("sum-then-atan2").

    The complex feature vector of each node is summed and the angle of the sum
    is returned. This avoids the 2*pi wrap-around error of averaging angles.

    Returns a tensor of shape ``(N,)`` with values in ``[-pi, pi]``.
    """
    return torch.atan2(z_imag.sum(dim=-1), z_real.sum(dim=-1))
