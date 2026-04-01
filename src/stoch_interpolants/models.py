from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import BaseOutput

from .fabrics import make_activation


@dataclass
class FieldOutput(BaseOutput):
    sample: torch.Tensor


def _build_mlp(in_dim: int, out_dim: int, hidden_sizes: tuple[int, ...], inner_act: str, final_act: str | None):
    sizes = [in_dim] + list(hidden_sizes) + [out_dim]
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i != len(sizes) - 2:
            act = make_activation(inner_act)
            if act is not None:
                layers.append(act)
        else:
            act = make_activation(final_act)
            if act is not None:
                layers.append(act)
    return nn.Sequential(*layers)


class TimestepFieldWrapper(nn.Module):
    """Adapts [`MLPFieldModel`] to the `(x, t)` call convention used by integrators and losses."""

    def __init__(self, model: MLPFieldModel):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.model(x, timestep=t).sample


class MLPFieldModel(ModelMixin, ConfigMixin):
    """
    MLP velocity / score field with diffusers-style timestep conditioning.

    Forward: `forward(sample, timestep, return_dict=True)` like other diffusers models.
    """

    @register_to_config
    def __init__(
        self,
        data_dim: int,
        hidden_sizes: tuple[int, ...] = (128, 128, 128),
        time_embed_dim: int = 128,
        inner_act: str = "silu",
        final_act: str | None = None,
    ):
        super().__init__()
        self.time_proj = Timesteps(num_channels=time_embed_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_mlp = TimestepEmbedding(in_channels=time_embed_dim, time_embed_dim=time_embed_dim)
        in_size = data_dim + time_embed_dim
        self.mlp = _build_mlp(in_size, data_dim, hidden_sizes, inner_act, final_act)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor | float,
        return_dict: bool = True,
    ) -> FieldOutput | tuple:
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], dtype=torch.float32, device=sample.device)
        elif timestep.dim() == 0:
            timestep = timestep.unsqueeze(0).to(sample.device)
        if timestep.shape[0] == 1 and sample.shape[0] > 1:
            timestep = timestep.expand(sample.shape[0])
        t_emb = self.time_proj(timestep).to(sample.dtype)
        t_emb = self.time_mlp(t_emb)
        flat = sample.reshape(sample.shape[0], -1)
        tx = torch.cat([t_emb, flat], dim=-1)
        out = self.mlp(tx).reshape_as(sample)
        if not return_dict:
            return (out,)
        return FieldOutput(sample=out)
