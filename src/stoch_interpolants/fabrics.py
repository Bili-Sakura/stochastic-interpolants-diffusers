import math

import numpy as np
import torch


class InputWrapper(torch.nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def net_inp(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        inp = torch.cat((t.repeat(x.shape[0]).unsqueeze(1), x), dim=1)
        return inp

    def forward(self, x, t):
        tx = self.net_inp(t, x)
        return self.v(tx)


def make_fc_net(hidden_sizes, in_size, out_size, inner_act, final_act, **config):
    sizes = [in_size] + hidden_sizes + [out_size]
    net = []
    for i in range(len(sizes) - 1):
        net.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
        if i != len(sizes) - 2:
            net.append(make_activation(inner_act))
        else:
            act = make_activation(final_act)
            if act is not None:
                net.append(act)
    v_net = torch.nn.Sequential(*net)
    return InputWrapper(v_net)


def make_It(path="linear", gamma=None, gamma_dot=None, gg_dot=None):
    if path == "linear":
        a = lambda t: (1 - t)
        adot = lambda t: -1.0
        b = lambda t: t
        bdot = lambda t: 1.0
        It = lambda t, x0, x1: a(t) * x0 + b(t) * x1
        dtIt = lambda t, x0, x1: adot(t) * x0 + bdot(t) * x1

    elif path == "trig":
        if gamma is None:
            raise TypeError("Gamma function must be provided for trigonometric interpolant!")
        a = lambda t: torch.sqrt(1 - gamma(t) ** 2) * torch.cos(0.5 * math.pi * t)
        b = lambda t: torch.sqrt(1 - gamma(t) ** 2) * torch.sin(0.5 * math.pi * t)
        adot = (
            lambda t: -gg_dot(t) / torch.sqrt(1 - gamma(t) ** 2) * torch.cos(0.5 * math.pi * t)
            - 0.5 * math.pi * torch.sqrt(1 - gamma(t) ** 2) * torch.sin(0.5 * math.pi * t)
        )
        bdot = (
            lambda t: -gg_dot(t) / torch.sqrt(1 - gamma(t) ** 2) * torch.sin(0.5 * math.pi * t)
            + 0.5 * math.pi * torch.sqrt(1 - gamma(t) ** 2) * torch.cos(0.5 * math.pi * t)
        )
        It = lambda t, x0, x1: a(t) * x0 + b(t) * x1
        dtIt = lambda t, x0, x1: adot(t) * x0 + bdot(t) * x1

    elif path == "encoding-decoding":
        a = lambda t: torch.where(t <= 0.5, torch.cos(math.pi * t) ** 2, torch.tensor(0.0))
        adot = lambda t: torch.where(
            t <= 0.5, -2 * math.pi * torch.cos(math.pi * t) * torch.sin(math.pi * t), torch.tensor(0.0)
        )
        b = lambda t: torch.where(t > 0.5, torch.cos(math.pi * t) ** 2, 0.0)
        bdot = lambda t: torch.where(
            t > 0.5, -2 * math.pi * torch.cos(math.pi * t) * torch.sin(math.pi * t), torch.tensor(0.0)
        )
        It = lambda t, x0, x1: a(t) * x0 + b(t) * x1
        dtIt = lambda t, x0, x1: adot(t) * x0 + bdot(t) * x1

    elif path == "one-sided-linear":
        a = lambda t: (1 - t)
        adot = lambda t: -1.0
        b = lambda t: t
        bdot = lambda t: 1.0
        It = lambda t, x0, x1: a(t) * x0 + b(t) * x1
        dtIt = lambda t, x0, x1: adot(t) * x0 + bdot(t) * x1

    elif path == "one-sided-trig":
        a = lambda t: torch.cos(0.5 * math.pi * t)
        adot = lambda t: -0.5 * math.pi * torch.sin(0.5 * math.pi * t)
        b = lambda t: torch.sin(0.5 * math.pi * t)
        bdot = lambda t: 0.5 * math.pi * torch.cos(0.5 * math.pi * t)
        It = lambda t, x0, x1: a(t) * x0 + b(t) * x1
        dtIt = lambda t, x0, x1: adot(t) * x0 + bdot(t) * x1

    elif path == "mirror":
        if gamma is None:
            raise TypeError("Gamma function must be provided for mirror interpolant!")
        a = lambda t: gamma(t)
        adot = lambda t: gamma_dot(t)
        b = lambda t: torch.tensor(1.0)
        bdot = lambda t: torch.tensor(0.0)
        It = lambda t, x0, x1: b(t) * x1 + a(t) * x0
        dtIt = lambda t, x0, x1: adot(t) * x0

    elif path == "custom":
        return None, None, None

    else:
        raise NotImplementedError("The interpolant you specified is not implemented.")

    return It, dtIt, (a, adot, b, bdot)


def make_gamma(gamma_type="brownian", aval=None):
    if gamma_type == "brownian":
        gamma = lambda t: torch.sqrt(t * (1 - t))
        gamma_dot = lambda t: (1 / (2 * torch.sqrt(t * (1 - t)))) * (1 - 2 * t)
        gg_dot = lambda t: (1 / 2) * (1 - 2 * t)

    elif gamma_type == "a-brownian":
        a = aval if aval is not None else 1.0
        gamma = lambda t: torch.sqrt(a * t * (1 - t))
        gamma_dot = lambda t: (1 / (2 * torch.sqrt(a * t * (1 - t)))) * a * (1 - 2 * t)
        gg_dot = lambda t: (a / 2) * (1 - 2 * t)

    elif gamma_type == "zero":
        gamma = gamma_dot = gg_dot = lambda t: torch.zeros_like(t)

    elif gamma_type == "bsquared":
        gamma = lambda t: t * (1 - t)
        gamma_dot = lambda t: 1 - 2 * t
        gg_dot = lambda t: gamma(t) * gamma_dot(t)

    elif gamma_type == "sinesquared":
        gamma = lambda t: torch.sin(math.pi * t) ** 2
        gamma_dot = lambda t: 2 * math.pi * torch.sin(math.pi * t) * torch.cos(math.pi * t)
        gg_dot = lambda t: gamma(t) * gamma_dot(t)

    elif gamma_type == "sigmoid":
        f = torch.tensor(10.0)
        gamma = (
            lambda t: torch.sigmoid(f * (t - (1 / 2)) + 1)
            - torch.sigmoid(f * (t - (1 / 2)) - 1)
            - torch.sigmoid((-f / 2) + 1)
            + torch.sigmoid((-f / 2) - 1)
        )
        gamma_dot = (
            lambda t: (-f)
            * (1 - torch.sigmoid(-1 + f * (t - (1 / 2))))
            * torch.sigmoid(-1 + f * (t - (1 / 2)))
            + f * (1 - torch.sigmoid(1 + f * (t - (1 / 2)))) * torch.sigmoid(1 + f * (t - (1 / 2)))
        )
        gg_dot = lambda t: gamma(t) * gamma_dot(t)

    elif gamma_type is None:
        gamma = lambda t: torch.zeros(1)
        gamma_dot = lambda t: torch.zeros(1)
        gg_dot = lambda t: torch.zeros(1)

    else:
        raise NotImplementedError("The gamma you specified is not implemented.")

    return gamma, gamma_dot, gg_dot


def make_activation(act):
    if act == "elu":
        return torch.nn.ELU()
    if act == "leaky_relu":
        return torch.nn.LeakyReLU()
    if act == "relu":
        return torch.nn.ReLU()
    if act == "tanh":
        return torch.nn.Tanh()
    if act == "sigmoid":
        return torch.nn.Sigmoid()
    if act == "softplus":
        return torch.nn.Softplus()
    if act == "silu":
        return torch.nn.SiLU()
    if act == "Sigmoid2Pi":

        class Sigmoid2Pi(torch.nn.Sigmoid):
            def forward(self, input):
                return 2 * np.pi * super().forward(input) - np.pi

        return Sigmoid2Pi()
    if act == "none" or act is None:
        return None
    raise NotImplementedError(f"Unknown activation function {act}")
