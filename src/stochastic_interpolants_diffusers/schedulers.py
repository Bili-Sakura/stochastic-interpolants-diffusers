"""Diffusers scheduler implementing SI Euler/Heun updates."""

from __future__ import annotations

from typing import Optional

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin, SchedulerOutput


def _as_batch_time(
    timestep: torch.Tensor | float | int,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if not torch.is_tensor(timestep):
        timestep = torch.tensor(timestep, device=device, dtype=dtype)
    timestep = timestep.to(device=device, dtype=dtype)
    if timestep.ndim == 0:
        timestep = timestep.repeat(batch_size)
    elif timestep.ndim == 1 and timestep.shape[0] == 1:
        timestep = timestep.repeat(batch_size)
    return timestep


class StochasticInterpolantScheduler(SchedulerMixin, ConfigMixin):
    """
    Lightweight scheduler for stochastic interpolant sampling.

    The scheduler supports:
    - deterministic flow updates (ODE-style): ``x <- x + dt * drift``
    - stochastic updates (SDE-style): ``x <- x + dt * drift + sqrt(2 eps dt) * noise``
    """

    @register_to_config
    def __init__(
        self,
        num_inference_steps: int = 100,
        start: float = 0.0,
        end: float = 1.0,
        eps: float = 0.0,
        prediction_type: str = "drift",
    ) -> None:
        self.timesteps = torch.linspace(start, end, num_inference_steps)
        self._step_size = float(end - start) / max(num_inference_steps - 1, 1)

    def set_timesteps(self, num_inference_steps: int, device: Optional[torch.device] = None) -> None:
        self.timesteps = torch.linspace(self.config.start, self.config.end, num_inference_steps, device=device)
        self._step_size = float(self.config.end - self.config.start) / max(num_inference_steps - 1, 1)

    def scale_model_input(self, sample: torch.Tensor, timestep: torch.Tensor | float | int) -> torch.Tensor:
        return sample

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor | float | int,
        sample: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True,
        use_stochasticity: bool = False,
    ) -> SchedulerOutput | tuple[torch.Tensor]:
        dt = self._step_size
        prev_sample = sample + dt * model_output

        if use_stochasticity and self.config.eps > 0:
            t = _as_batch_time(timestep, sample.shape[0], device=sample.device, dtype=sample.dtype)
            _ = t  # keeps API symmetry with model input even when not used directly
            noise = torch.randn(sample.shape, device=sample.device, dtype=sample.dtype, generator=generator)
            prev_sample = prev_sample + torch.sqrt(torch.tensor(2.0 * self.config.eps * dt, device=sample.device, dtype=sample.dtype)) * noise

        if not return_dict:
            return (prev_sample,)
        return SchedulerOutput(prev_sample=prev_sample)
