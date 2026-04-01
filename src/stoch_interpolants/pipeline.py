from __future__ import annotations

from dataclasses import dataclass

import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import BaseOutput

from .core import (
    BFromVS,
    Interpolant,
    MirrorSDEIntegrator,
    PFlowIntegrator,
    SFromEta,
    SDEIntegrator,
    make_loss,
)
from .models import MLPFieldModel, TimestepFieldWrapper


@dataclass
class InterpolantPipelineOutput(BaseOutput):
    samples: torch.Tensor
    log_prob_delta: torch.Tensor | None = None


class InterpolantPipeline(DiffusionPipeline):
    """
    Diffusers-style pipeline for stochastic interpolant training and sampling.

    Components registered as `velocity_model` and optional `score_model` are
    [`MLPFieldModel`]; internally they are wrapped for `(x, t)` calls.
    """

    model_cpu_offload_seq = "velocity_model->score_model"

    _optional_components = ["score_model"]

    def __init__(
        self,
        velocity_model: MLPFieldModel,
        score_model: MLPFieldModel | None = None,
        *,
        path: str = "linear",
        gamma_type: str | None = "brownian",
    ):
        super().__init__()
        self.path = path
        self.gamma_type = gamma_type
        self._interpolant: Interpolant | None = None
        self.register_modules(velocity_model=velocity_model, score_model=score_model)

    @property
    def interpolant(self) -> Interpolant:
        if self._interpolant is None:
            self._interpolant = Interpolant(self.path, self.gamma_type or "brownian")
        return self._interpolant

    @property
    def velocity(self) -> TimestepFieldWrapper:
        return TimestepFieldWrapper(self.velocity_model)

    @property
    def score(self) -> TimestepFieldWrapper | None:
        if self.score_model is None:
            return None
        return TimestepFieldWrapper(self.score_model)

    def training_loss(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        loss_type: str = "v",
        method: str = "shared",
    ) -> torch.Tensor:
        """Single optimization step loss over a batch (uniform random times)."""
        bs = x0.shape[0]
        t = torch.rand(bs, device=x0.device, dtype=x0.dtype)
        loss_fn = make_loss(method, self.interpolant, loss_type)
        field = self._field_for_loss(loss_type)
        return loss_fn(field, x0, x1, t, self.interpolant)

    def _field_for_loss(self, loss_type: str) -> torch.nn.Module:
        if loss_type in ("b", "v", "one-sided-b", "one-sided-v"):
            return self.velocity
        if loss_type in ("s", "eta", "one-sided-s", "one-sided-eta", "mirror"):
            if self.score is None:
                raise ValueError(f"loss_type={loss_type} requires score_model")
            return self.score
        raise ValueError(f"Unknown loss_type {loss_type}")

    @torch.no_grad()
    def sample_probability_flow(
        self,
        x0: torch.Tensor,
        *,
        reverse: bool = False,
        n_step: int = 32,
        method: str = "dopri5",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        mirror: bool = False,
        sample_only: bool = True,
        return_dict: bool = True,
    ) -> InterpolantPipelineOutput | tuple:
        b = self.velocity if not mirror else self.score
        if mirror and self.score is None:
            raise ValueError("mirror=True requires score_model")
        integrator = PFlowIntegrator(
            b=b,
            method=method,
            interpolant=self.interpolant,
            n_step=n_step,
            atol=torch.tensor(atol, device=x0.device, dtype=x0.dtype),
            rtol=torch.tensor(rtol, device=x0.device, dtype=x0.dtype),
            sample_only=sample_only,
            mirror=mirror,
        )
        traj, dlogp = integrator.rollout(x0, reverse=reverse)
        out = traj[-1]
        if not return_dict:
            return (out, dlogp[-1] if not sample_only else None)
        return InterpolantPipelineOutput(samples=out, log_prob_delta=None if sample_only else dlogp[-1])

    @torch.no_grad()
    def sample_sde(
        self,
        x0: torch.Tensor,
        *,
        epsilon: float = 0.1,
        n_step: int = 100,
        n_save: int = 4,
        mirror: bool = False,
        heun: bool = True,
        return_dict: bool = True,
    ) -> InterpolantPipelineOutput | tuple:
        if self.score is None:
            raise ValueError("sample_sde requires score_model")
        eps = torch.tensor(epsilon, device=x0.device, dtype=x0.dtype)
        if mirror:
            integrator = MirrorSDEIntegrator(
                s=self.score,
                eps=eps,
                interpolant=self.interpolant,
                n_save=n_save,
                n_step=n_step,
            )
        else:
            integrator = SDEIntegrator(
                b=self.velocity,
                s=self.score,
                eps=eps,
                interpolant=self.interpolant,
                n_save=n_save,
                n_step=n_step,
            )
        method = "heun" if heun else "euler"
        xs = integrator.rollout_forward(x0, method=method)
        out = xs[-1]
        if not return_dict:
            return (out,)
        return InterpolantPipelineOutput(samples=out)

    def drift_from_velocity_score(self) -> BFromVS:
        """Construct drift b = v - gg_dot * s from separate velocity and score models."""
        if self.score is None:
            raise ValueError("drift_from_velocity_score requires score_model")
        return BFromVS(self.velocity, self.score, self.interpolant.gg_dot)

    def score_from_eta(self, eta: torch.nn.Module) -> SFromEta:
        return SFromEta(eta, self.interpolant.gamma)
