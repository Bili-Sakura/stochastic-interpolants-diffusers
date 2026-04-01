"""Diffusers pipeline for stochastic interpolant sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import BaseOutput


@dataclass
class StochasticInterpolantPipelineOutput(BaseOutput):
    """Pipeline outputs for stochastic interpolant sampling."""

    samples: torch.Tensor
    trajectory: Optional[torch.Tensor] = None


class StochasticInterpolantPipeline(DiffusionPipeline):
    """
    Diffusers-native pipeline for ODE/SDE rollout with stochastic interpolants.

    The provided model should predict the drift/velocity update for a batch of
    samples conditioned on a scalar timestep.
    """

    model_cpu_offload_seq = "model"

    def __init__(self, model: torch.nn.Module, scheduler) -> None:
        super().__init__()
        self.register_modules(model=model, scheduler=scheduler)

    @torch.no_grad()
    def __call__(
        self,
        batch_size: Optional[int] = None,
        sample_shape: Optional[tuple[int, ...]] = None,
        x_init: Optional[torch.Tensor] = None,
        num_inference_steps: int = 100,
        generator: Optional[torch.Generator] = None,
        stochastic: bool = False,
        method: str = "euler",
        return_trajectory: bool = False,
        return_dict: bool = True,
    ) -> StochasticInterpolantPipelineOutput | tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Run a rollout from ``x_init`` or Gaussian noise.

        Args:
            batch_size: batch size when creating an initial sample internally.
            sample_shape: non-batch shape used with ``batch_size`` when ``x_init`` is omitted.
            x_init: explicit initial sample of shape ``[batch, ...]``.
            num_inference_steps: number of scheduler steps.
            generator: random generator for stochastic sampling.
            stochastic: if ``True``, scheduler adds ``sqrt(2 eps dt)`` noise each step.
            method: ``"euler"`` or ``"heun"``.
            return_trajectory: if ``True``, returns all intermediate states.
            return_dict: standard diffusers output toggle.
        """
        if x_init is None and (batch_size is None or sample_shape is None):
            raise ValueError("Provide either x_init or both (batch_size, sample_shape).")

        device = self._execution_device
        dtype = next(self.model.parameters()).dtype if any(True for _ in self.model.parameters()) else torch.float32

        if x_init is None:
            x = torch.randn((batch_size, *sample_shape), device=device, dtype=dtype, generator=generator)
        else:
            x = x_init.to(device=device, dtype=dtype)

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps
        if timesteps.ndim != 1:
            timesteps = timesteps.flatten()

        trajectory = [x.clone()] if return_trajectory else None

        if method not in {"euler", "heun"}:
            raise ValueError(f"Unsupported method: {method}")

        dt = getattr(self.scheduler, "_step_size", None)
        if dt is None:
            raise ValueError("Scheduler is missing _step_size; use StochasticInterpolantScheduler.")

        for idx, t in enumerate(timesteps[:-1]):
            x_in = self.scheduler.scale_model_input(x, t)
            drift = self.model(x_in, t)

            if method == "heun":
                t_next = timesteps[idx + 1]
                x_predict = x + dt * drift
                drift_next = self.model(x_predict, t_next)
                drift = 0.5 * (drift + drift_next)

            x = self.scheduler.step(
                drift,
                t,
                x,
                generator=generator,
                return_dict=True,
                use_stochasticity=stochastic,
            ).prev_sample

            if trajectory is not None:
                trajectory.append(x.clone())

        traj_tensor = torch.stack(trajectory, dim=0) if trajectory is not None else None

        if not return_dict:
            return x, traj_tensor
        return StochasticInterpolantPipelineOutput(samples=x, trajectory=traj_tensor)
