"""Training losses for stochastic interpolant objectives."""

from __future__ import annotations

from typing import Callable

import torch

from .interpolants import Interpolant

Tensor = torch.Tensor


def _expand_t_like_x(t: Tensor, x: Tensor) -> Tensor:
    shape = [t.shape[0]] + [1] * (x.ndim - 1)
    return t.reshape(shape)


def _loss_b(model: torch.nn.Module, x0: Tensor, x1: Tensor, t: Tensor, interpolant: Interpolant) -> Tensor:
    xt_p, xt_m, z = interpolant.calc_antithetic_xts(t, x0, x1)
    dt_it = interpolant.dtIt(_expand_t_like_x(t, x0), x0, x1)
    gamma_dot = _expand_t_like_x(interpolant.gamma_dot(t), x0)
    btp = model(xt_p, t)
    btm = model(xt_m, t)
    loss_p = 0.5 * (btp**2).sum(dim=tuple(range(1, btp.ndim))) - ((dt_it + gamma_dot * z) * btp).sum(dim=tuple(range(1, btp.ndim)))
    loss_m = 0.5 * (btm**2).sum(dim=tuple(range(1, btm.ndim))) - ((dt_it - gamma_dot * z) * btm).sum(dim=tuple(range(1, btm.ndim)))
    return loss_p + loss_m


def _loss_s(model: torch.nn.Module, x0: Tensor, x1: Tensor, t: Tensor, interpolant: Interpolant) -> Tensor:
    xt_p, xt_m, z = interpolant.calc_antithetic_xts(t, x0, x1)
    stp = model(xt_p, t)
    stm = model(xt_m, t)
    gamma = _expand_t_like_x(interpolant.gamma(t).clamp_min(1e-12), x0)
    loss_p = 0.5 * (stp**2).sum(dim=tuple(range(1, stp.ndim))) + ((stp * z) / gamma).sum(dim=tuple(range(1, stp.ndim)))
    loss_m = 0.5 * (stm**2).sum(dim=tuple(range(1, stm.ndim))) - ((stm * z) / gamma).sum(dim=tuple(range(1, stm.ndim)))
    return loss_p + loss_m


def _loss_eta(model: torch.nn.Module, x0: Tensor, x1: Tensor, t: Tensor, interpolant: Interpolant) -> Tensor:
    xt, z = interpolant.calc_xt(t, x0, x1)
    if z is None:
        raise ValueError("eta loss requires stochastic interpolants with Gaussian noise term.")
    eta_t = model(xt, t)
    return 0.5 * (eta_t**2).sum(dim=tuple(range(1, eta_t.ndim))) + (eta_t * z).sum(dim=tuple(range(1, eta_t.ndim)))


def _loss_v(model: torch.nn.Module, x0: Tensor, x1: Tensor, t: Tensor, interpolant: Interpolant) -> Tensor:
    xt, _ = interpolant.calc_xt(t, x0, x1)
    dt_it = interpolant.dtIt(_expand_t_like_x(t, x0), x0, x1)
    v_t = model(xt, t)
    return 0.5 * (v_t**2).sum(dim=tuple(range(1, v_t.ndim))) - (dt_it * v_t).sum(dim=tuple(range(1, v_t.ndim)))


def _loss_one_sided_v(model: torch.nn.Module, x0: Tensor, x1: Tensor, t: Tensor, interpolant: Interpolant) -> Tensor:
    xt, _ = interpolant.calc_xt(t, x0, x1)
    dt_it = interpolant.dtIt(_expand_t_like_x(t, x0), x0, x1)
    v_t = model(xt, t)
    return 0.5 * (v_t**2).sum(dim=tuple(range(1, v_t.ndim))) - (dt_it * v_t).sum(dim=tuple(range(1, v_t.ndim)))


def _loss_one_sided_b(model: torch.nn.Module, x0: Tensor, x1: Tensor, t: Tensor, interpolant: Interpolant) -> Tensor:
    xt, _ = interpolant.calc_xt(t, x0, x1)
    dt_it = interpolant.dtIt(_expand_t_like_x(t, x0), x0, x1)
    b_t = model(xt, t)
    return 0.5 * (b_t**2).sum(dim=tuple(range(1, b_t.ndim))) - (dt_it * b_t).sum(dim=tuple(range(1, b_t.ndim)))


def _loss_one_sided_s(model: torch.nn.Module, x0: Tensor, x1: Tensor, t: Tensor, interpolant: Interpolant) -> Tensor:
    xt_p, xt_m, _ = interpolant.calc_antithetic_xts(t, x0, x1)
    stp = model(xt_p, t)
    stm = model(xt_m, t)
    alpha = _expand_t_like_x(interpolant.a(t).clamp_min(1e-12), x0)
    loss_p = 0.5 * (stp**2).sum(dim=tuple(range(1, stp.ndim))) + ((stp * x0) / alpha).sum(dim=tuple(range(1, stp.ndim)))
    loss_m = 0.5 * (stm**2).sum(dim=tuple(range(1, stm.ndim))) - ((stm * x0) / alpha).sum(dim=tuple(range(1, stm.ndim)))
    return loss_p + loss_m


def _loss_one_sided_eta(model: torch.nn.Module, x0: Tensor, x1: Tensor, t: Tensor, interpolant: Interpolant) -> Tensor:
    xt, _ = interpolant.calc_xt(t, x0, x1)
    eta_t = model(xt, t)
    return 0.5 * (eta_t**2).sum(dim=tuple(range(1, eta_t.ndim))) + (eta_t * x0).sum(dim=tuple(range(1, eta_t.ndim)))


def _loss_mirror(model: torch.nn.Module, x0: Tensor, x1: Tensor, t: Tensor, interpolant: Interpolant) -> Tensor:
    xt, _ = interpolant.calc_xt(t, x0, x1)
    st = model(xt, t)
    gamma = _expand_t_like_x(interpolant.gamma(t).clamp_min(1e-12), x0)
    return 0.5 * (st**2).sum(dim=tuple(range(1, st.ndim))) + ((st * x0) / gamma).sum(dim=tuple(range(1, st.ndim)))


_LOSS_REGISTRY: dict[str, Callable[[torch.nn.Module, Tensor, Tensor, Tensor, Interpolant], Tensor]] = {
    "b": _loss_b,
    "s": _loss_s,
    "eta": _loss_eta,
    "v": _loss_v,
    "one-sided-b": _loss_one_sided_b,
    "one-sided-s": _loss_one_sided_s,
    "one-sided-eta": _loss_one_sided_eta,
    "one-sided-v": _loss_one_sided_v,
    "mirror": _loss_mirror,
}


def make_loss(loss_type: str, interpolant: Interpolant) -> Callable[[torch.nn.Module, Tensor, Tensor, Tensor], Tensor]:
    """Create a batched mean-reduction loss matching the original SI objectives."""
    if loss_type not in _LOSS_REGISTRY:
        raise ValueError(f"Unknown loss_type: {loss_type}. Available={sorted(_LOSS_REGISTRY)}")

    per_sample_loss = _LOSS_REGISTRY[loss_type]

    def loss_fn(model: torch.nn.Module, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        if t.ndim == 0:
            t_batch = t.repeat(x0.shape[0]).to(device=x0.device, dtype=x0.dtype)
        else:
            t_batch = t.to(device=x0.device, dtype=x0.dtype)
        values = per_sample_loss(model, x0, x1, t_batch, interpolant)
        return values.mean()

    return loss_fn
