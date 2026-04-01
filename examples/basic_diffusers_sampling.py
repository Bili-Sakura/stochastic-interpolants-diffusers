"""Minimal example: sample with the Diffusers SI pipeline."""

from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from stochastic_interpolants_diffusers import (
    StochasticInterpolantPipeline,
    StochasticInterpolantScheduler,
    TimeConditionedMLP,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    # Tiny untrained model just to demonstrate wiring.
    model = TimeConditionedMLP(input_dim=2, hidden_dims=(64, 64), activation="silu").to(device=device, dtype=dtype)
    scheduler = StochasticInterpolantScheduler(num_inference_steps=64, eps=0.05)
    pipeline = StochasticInterpolantPipeline(model=model, scheduler=scheduler).to(device)

    out = pipeline(
        batch_size=256,
        sample_shape=(2,),
        num_inference_steps=64,
        stochastic=True,
        method="heun",
        return_trajectory=False,
    )
    samples = out.samples.detach().cpu()
    print("Generated samples shape:", tuple(samples.shape))
    print("Sample mean:", samples.mean(dim=0).tolist())


if __name__ == "__main__":
    main()
