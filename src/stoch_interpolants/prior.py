import torch
from torch.distributions.categorical import Categorical
from torch.distributions.independent import Independent
from torch.distributions.mixture_same_family import MixtureSameFamily
from torch.distributions.normal import Normal


class Prior(torch.nn.Module):
    def forward(self, batch_size):
        raise NotImplementedError()

    def log_prob(self, x):
        raise NotImplementedError()

    def draw(self, batch_size):
        return self.forward(batch_size)


class SimpleNormal(Prior):
    def __init__(self, loc, var, requires_grad=False):
        super().__init__()
        if requires_grad:
            loc.requires_grad_()
            var.requires_grad_()
        self.loc = loc
        self.var = var
        self.dist = torch.distributions.normal.Normal(torch.flatten(self.loc), torch.flatten(self.var))
        self.shape = loc.shape

    def log_prob(self, x):
        logp = self.dist.log_prob(x.reshape(x.shape[0], -1))
        return torch.sum(logp, dim=1)

    def forward(self, batch_size):
        x = self.dist.sample((batch_size,))
        return torch.reshape(x, (-1,) + self.shape)

    def rsample(self, batch_size):
        x = self.dist.rsample((batch_size,))
        return torch.reshape(x, (-1,) + self.shape)


class MultivariateNormal(Prior):
    def __init__(self, loc, cov, requires_grad=False):
        super().__init__()
        if requires_grad:
            loc.requires_grad_()
            cov.requires_grad_()
        self.loc = loc
        self.cov = cov
        self.dist = torch.distributions.multivariate_normal.MultivariateNormal(self.loc, self.cov)
        self.shape = loc.shape

    def log_prob(self, x):
        return self.dist.log_prob(x.reshape(x.shape[0], -1))

    def forward(self, batch_size):
        x = self.dist.sample((batch_size,))
        return torch.reshape(x, (-1,) + self.shape)

    def rsample(self, batch_size):
        x = self.dist.rsample((batch_size,))
        return torch.reshape(x, (-1,) + self.shape)


class GMM(Prior):
    def __init__(self, loc=None, var=None, scale=1.0, ndim=None, nmix=None, device="cpu", requires_grad=False):
        super().__init__()
        self.device = device
        self.scale = scale

        def _compute_mu(ndim_):
            return self.scale * torch.randn((1, ndim_))

        if loc is None:
            self.nmix = nmix
            self.ndim = ndim
            loc = torch.cat([_compute_mu(ndim) for i in range(1, self.nmix + 1)], dim=0)
            var = torch.stack([1.0 * torch.ones((ndim,)) for i in range(nmix)])
        else:
            self.nmix = loc.shape[0]
            self.ndim = loc.shape[1]

        self.loc = loc
        self.var = var
        if requires_grad:
            self.loc.requires_grad_()
            self.var.requires_grad_()
        mix = Categorical(torch.ones(self.nmix))
        comp = Independent(Normal(self.loc, self.var), 1)
        self.dist = MixtureSameFamily(mix, comp)

    def log_prob(self, x):
        return self.dist.log_prob(x)

    def forward(self, batch_size):
        return self.dist.sample((batch_size,))

    def rsample(self, batch_size):
        return self.dist.rsample((batch_size,))
