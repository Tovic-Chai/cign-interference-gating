"""CIGN: complex-valued graph message passing with interference gating."""
from .complex_layers import ComplexLinear, ModReLU, node_phase
from .conv import CIGNConv, RealCosGatedConv, phase_smoothness_regularizer
from .data import SignalNoiseConfig, dsbm_graph, signal_noise_graph
from .lesion import LESION_MODES, lesion_complex_weights
from .models import CIGN, GAT, GCN, MagNet, RealCosGated
from .train import TrainConfig, accuracy, count_params, resolve_device, set_seed, train_model

__all__ = [
    "ComplexLinear", "ModReLU", "node_phase",
    "CIGNConv", "RealCosGatedConv", "phase_smoothness_regularizer",
    "SignalNoiseConfig", "signal_noise_graph", "dsbm_graph",
    "LESION_MODES", "lesion_complex_weights",
    "CIGN", "GCN", "GAT", "RealCosGated", "MagNet",
    "TrainConfig", "train_model", "accuracy", "count_params", "set_seed", "resolve_device",
]
