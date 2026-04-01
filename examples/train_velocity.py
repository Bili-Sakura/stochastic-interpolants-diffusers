#!/usr/bin/env python3
"""
Train a velocity field for a linear stochastic interpolant (2D toy data).

Run from the repo root after `pip install -e .`:
  python3 examples/train_velocity.py
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stoch_interpolants import InterpolantPipeline, MLPFieldModel


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dim = 2
    velocity_model = MLPFieldModel(data_dim=dim, hidden_sizes=(64, 64), time_embed_dim=64).to(device)
    pipe = InterpolantPipeline(velocity_model, path="linear", gamma_type="brownian").to(device)
    opt = torch.optim.Adam(velocity_model.parameters(), lr=1e-3)

    for step in range(200):
        x0 = torch.randn(64, dim, device=device)
        x1 = torch.randn(64, dim, device=device)
        opt.zero_grad()
        loss = pipe.training_loss(x0, x1, loss_type="v")
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f}")

    x0 = torch.randn(8, dim, device=device)
    with torch.no_grad():
        out = pipe.sample_probability_flow(x0, n_step=16, reverse=False)
    print("sample flow output shape", out.samples.shape)


if __name__ == "__main__":
    main()
