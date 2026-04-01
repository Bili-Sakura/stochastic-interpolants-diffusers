"""Model building blocks used by the Diffusers pipeline."""

from __future__ import annotations

from typing import Sequence

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin


def _make_activation(name: str) -> torch.nn.Module:
    if name == "relu":
        return torch.nn.ReLU()
    if name == "elu":
        return torch.nn.ELU()
    if name == "leaky_relu":
        return torch.nn.LeakyReLU()
    if name == "tanh":
        return torch.nn.Tanh()
    if name == "softplus":
        return torch.nn.Softplus()
    if name == "silu":
        return torch.nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


def _as_batch_time(timestep: torch.Tensor | float | int, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if not torch.is_tensor(timestep):
        timestep = torch.tensor(timestep, device=device, dtype=dtype)
    timestep = timestep.to(device=device, dtype=dtype)
    if timestep.ndim == 0:
        timestep = timestep.repeat(batch_size)
    elif timestep.ndim == 1 and timestep.shape[0] == 1:
        timestep = timestep.repeat(batch_size)
    return timestep


class TimeConditionedMLP(ModelMixin, ConfigMixin):
    """
    Small MLP that takes ``(x, t)`` and predicts a vector field of the same shape as ``x``.
    """

    @register_to_config
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
        output_dim: int | None = None,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        output_dim = output_dim or input_dim

        layers: list[torch.nn.Module] = []
        dims = [input_dim + 1, *hidden_dims, output_dim]
        for idx in range(len(dims) - 1):
            layers.append(torch.nn.Linear(dims[idx], dims[idx + 1]))
            if idx < len(dims) - 2:
                layers.append(_make_activation(activation))
        self.net = torch.nn.Sequential(*layers)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor | float | int) -> torch.Tensor:
        if sample.ndim != 2:
            raise ValueError(f"TimeConditionedMLP expects [batch, dim] input, got shape={tuple(sample.shape)}")

        if sample.shape[1] != self.input_dim:
            raise ValueError(f"Expected input dim={self.input_dim}, got dim={sample.shape[1]}")

        t = _as_batch_time(timestep, batch_size=sample.shape[0], device=sample.device, dtype=sample.dtype).unsqueeze(1)
        model_in = torch.cat([t, sample], dim=1)
        return self.net(model_in)


class ScoreFromDenoiser(ModelMixin):
    """Convert a denoiser ``eta(x, t)`` into score ``s(x, t)=eta/gamma``."""

    def __init__(self, denoiser: torch.nn.Module, gamma_fn) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.gamma_fn = gamma_fn

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor | float | int) -> torch.Tensor:
        if not torch.is_tensor(timestep):
            timestep = torch.tensor(timestep, device=sample.device, dtype=sample.dtype)
        timestep = timestep.to(device=sample.device, dtype=sample.dtype)
        if timestep.ndim == 0:
            timestep = timestep.repeat(sample.shape[0])

        gamma = self.gamma_fn(timestep).clamp_min(1e-12)
        while gamma.ndim < sample.ndim:
            gamma = gamma.unsqueeze(-1)
        return self.denoiser(sample, timestep) / gamma


class DriftFromVelocityScore(ModelMixin):
    """Combine velocity and score into drift ``b=v-gg_dot*s``."""

    def __init__(self, velocity_model: torch.nn.Module, score_model: torch.nn.Module, gg_dot_fn) -> None:
        super().__init__()
        self.velocity_model = velocity_model
        self.score_model = score_model
        self.gg_dot_fn = gg_dot_fn

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor | float | int) -> torch.Tensor:
        if not torch.is_tensor(timestep):
            timestep = torch.tensor(timestep, device=sample.device, dtype=sample.dtype)
        timestep = timestep.to(device=sample.device, dtype=sample.dtype)
        if timestep.ndim == 0:
            timestep = timestep.repeat(sample.shape[0])

        gg_dot = self.gg_dot_fn(timestep)
        while gg_dot.ndim < sample.ndim:
            gg_dot = gg_dot.unsqueeze(-1)
        return self.velocity_model(sample, timestep) - gg_dot * self.score_model(sample, timestep)
