"""Amplitude / phase lesions of trained complex weights.

Given a trained model, every :class:`~cign.complex_layers.ComplexLinear`
weight matrix ``W = |W| * exp(i * arg W)`` is altered in one of two ways:

* ``"amplitude"``: ``|W|`` is replaced by one constant per layer (the mean
  magnitude of that layer); ``arg W`` is kept.
* ``"phase"``: ``|W|`` is kept; ``arg W`` is redrawn from Uniform[0, 2*pi).

Biases, the modReLU biases and the real-valued classifier are not altered.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from .complex_layers import ComplexLinear

LESION_MODES = ("none", "amplitude", "phase")


@torch.no_grad()
def lesion_complex_weights(model: nn.Module, mode: str, seed: int = 0) -> nn.Module:
    """Return a lesioned deep copy of ``model``; the input model is not changed.

    ``mode`` is one of ``"none"`` (identity), ``"amplitude"`` or ``"phase"``.
    ``seed`` controls the random phases of the ``"phase"`` lesion; one
    generator is shared by all layers, in module order.
    """
    if mode not in LESION_MODES:
        raise ValueError(f"mode must be one of {LESION_MODES}, got {mode!r}")

    model = copy.deepcopy(model)
    generator = None
    for module in model.modules():
        if not isinstance(module, ComplexLinear):
            continue
        W_real, W_imag = module.W_real.data, module.W_imag.data
        if generator is None:
            generator = torch.Generator(device=W_real.device).manual_seed(seed)

        magnitude = torch.sqrt(W_real.pow(2) + W_imag.pow(2) + 1e-12)
        phase = torch.atan2(W_imag, W_real)

        if mode == "amplitude":
            const = magnitude.mean()
            new_real, new_imag = const * torch.cos(phase), const * torch.sin(phase)
        elif mode == "phase":
            new_phase = torch.empty_like(phase).uniform_(0.0, 2.0 * math.pi, generator=generator)
            new_real, new_imag = magnitude * torch.cos(new_phase), magnitude * torch.sin(new_phase)
        else:
            continue

        module.W_real.data.copy_(new_real)
        module.W_imag.data.copy_(new_imag)
    return model
