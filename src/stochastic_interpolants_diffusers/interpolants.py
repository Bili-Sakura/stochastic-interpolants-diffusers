"""Interpolant primitives used by the Diffusers pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch

Tensor = torch.Tensor


def make_gamma(gamma_type: Optional[str] = "brownian") -> Tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]]:
    """Create ``gamma(t)``, ``gamma_dot(t)``, and ``gamma(t) * gamma_dot(t)`` callables."""
    if gamma_type == "brownian":
        gamma = lambda t: torch.sqrt(torch.clamp(t * (1 - t), min=1e-12))
        gamma_dot = lambda t: (1 - 2 * t) / (2 * torch.sqrt(torch.clamp(t * (1 - t), min=1e-12)))
        gg_dot = lambda t: 0.5 * (1 - 2 * t)
    elif gamma_type == "bsquared":
        gamma = lambda t: t * (1 - t)
        gamma_dot = lambda t: 1 - 2 * t
        gg_dot = lambda t: gamma(t) * gamma_dot(t)
    elif gamma_type == "sinesquared":
        gamma = lambda t: torch.sin(math.pi * t) ** 2
        gamma_dot = lambda t: 2 * math.pi * torch.sin(math.pi * t) * torch.cos(math.pi * t)
        gg_dot = lambda t: gamma(t) * gamma_dot(t)
    elif gamma_type in ("zero", None):
        gamma = lambda t: torch.zeros_like(t)
        gamma_dot = lambda t: torch.zeros_like(t)
        gg_dot = lambda t: torch.zeros_like(t)
    else:
        raise NotImplementedError(f"Unsupported gamma_type: {gamma_type}")

    return gamma, gamma_dot, gg_dot


def make_interpolant_path(
    path: str = "linear",
    gamma: Optional[Callable[[Tensor], Tensor]] = None,
    gamma_dot: Optional[Callable[[Tensor], Tensor]] = None,
    gg_dot: Optional[Callable[[Tensor], Tensor]] = None,
) -> Tuple[Callable[[Tensor, Tensor, Tensor], Tensor], Callable[[Tensor, Tensor, Tensor], Tensor], Tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor], Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]]]:
    """Create interpolation path ``I_t(x0, x1)`` and its time derivative."""
    if path == "linear":
        a = lambda t: 1 - t
        adot = lambda t: -torch.ones_like(t)
        b = lambda t: t
        bdot = lambda t: torch.ones_like(t)
    elif path == "trig":
        if gamma is None or gg_dot is None:
            raise TypeError("gamma and gg_dot are required for trig interpolant.")
        a = lambda t: torch.sqrt(torch.clamp(1 - gamma(t) ** 2, min=1e-12)) * torch.cos(0.5 * math.pi * t)
        b = lambda t: torch.sqrt(torch.clamp(1 - gamma(t) ** 2, min=1e-12)) * torch.sin(0.5 * math.pi * t)
        adot = lambda t: -gg_dot(t) / torch.sqrt(torch.clamp(1 - gamma(t) ** 2, min=1e-12)) * torch.cos(0.5 * math.pi * t) - 0.5 * math.pi * torch.sqrt(torch.clamp(1 - gamma(t) ** 2, min=1e-12)) * torch.sin(0.5 * math.pi * t)
        bdot = lambda t: -gg_dot(t) / torch.sqrt(torch.clamp(1 - gamma(t) ** 2, min=1e-12)) * torch.sin(0.5 * math.pi * t) + 0.5 * math.pi * torch.sqrt(torch.clamp(1 - gamma(t) ** 2, min=1e-12)) * torch.cos(0.5 * math.pi * t)
    elif path == "one-sided-linear":
        a = lambda t: 1 - t
        adot = lambda t: -torch.ones_like(t)
        b = lambda t: t
        bdot = lambda t: torch.ones_like(t)
    elif path == "one-sided-trig":
        a = lambda t: torch.cos(0.5 * math.pi * t)
        adot = lambda t: -0.5 * math.pi * torch.sin(0.5 * math.pi * t)
        b = lambda t: torch.sin(0.5 * math.pi * t)
        bdot = lambda t: 0.5 * math.pi * torch.cos(0.5 * math.pi * t)
    elif path == "mirror":
        if gamma is None or gamma_dot is None:
            raise TypeError("gamma and gamma_dot are required for mirror interpolant.")
        a = lambda t: gamma(t)
        adot = lambda t: gamma_dot(t)
        b = lambda t: torch.ones_like(t)
        bdot = lambda t: torch.zeros_like(t)
    else:
        raise NotImplementedError(f"Unsupported path: {path}")

    It = lambda t, x0, x1: a(t) * x0 + b(t) * x1
    dtIt = lambda t, x0, x1: adot(t) * x0 + bdot(t) * x1

    return It, dtIt, (a, adot, b, bdot)


def _expand_t_like_x(t: Tensor, x: Tensor) -> Tensor:
    shape = [t.shape[0]] + [1] * (x.ndim - 1)
    return t.reshape(shape)


@dataclass
class Interpolant:
    """Stochastic interpolant ``x_t = I_t(x0, x1) + gamma(t) * z``."""

    path: str = "linear"
    gamma_type: Optional[str] = "brownian"
    gamma: Optional[Callable[[Tensor], Tensor]] = None
    gamma_dot: Optional[Callable[[Tensor], Tensor]] = None
    gg_dot: Optional[Callable[[Tensor], Tensor]] = None

    def __post_init__(self) -> None:
        if self.gamma is None:
            self.gamma, self.gamma_dot, self.gg_dot = make_gamma(self.gamma_type)
        self.It, self.dtIt, (self.a, self.adot, self.b, self.bdot) = make_interpolant_path(
            path=self.path,
            gamma=self.gamma,
            gamma_dot=self.gamma_dot,
            gg_dot=self.gg_dot,
        )

    def calc_xt(self, t: Tensor, x0: Tensor, x1: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        t_view = _expand_t_like_x(t, x0)
        base = self.It(t_view, x0, x1)
        if self.path in {"one-sided-linear", "one-sided-trig", "mirror"}:
            return base, None
        z = torch.randn_like(x0)
        xt = base + _expand_t_like_x(self.gamma(t), x0) * z
        return xt, z

    def calc_antithetic_xts(self, t: Tensor, x0: Tensor, x1: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        t_view = _expand_t_like_x(t, x0)
        if self.path in {"one-sided-linear", "one-sided-trig"}:
            It_p = self.b(t_view) * x1 + self.a(t_view) * x0
            It_m = self.b(t_view) * x1 - self.a(t_view) * x0
            return It_p, It_m, x0

        z = torch.randn_like(x0)
        base = self.It(t_view, x0, x1)
        gam = _expand_t_like_x(self.gamma(t), x0)
        return base + gam * z, base - gam * z, z
