#!/usr/bin/env python3
"""
Short SDE rollout with separate velocity and score MLPs (random weights).

Run: python3 examples/sample_sde.py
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
    v = MLPFieldModel(data_dim=dim, hidden_sizes=(32, 32), time_embed_dim=32).to(device)
    s = MLPFieldModel(data_dim=dim, hidden_sizes=(32, 32), time_embed_dim=32).to(device)
    pipe = InterpolantPipeline(v, score_model=s, path="linear", gamma_type="brownian").to(device)
    x0 = torch.randn(4, dim, device=device)
    with torch.no_grad():
        out = pipe.sample_sde(x0, epsilon=0.05, n_step=50, n_save=2)
    print("SDE final samples shape", out.samples.shape)


if __name__ == "__main__":
    main()
