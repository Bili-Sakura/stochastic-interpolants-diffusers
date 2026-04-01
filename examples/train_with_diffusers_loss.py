"""Minimal training loop using stochastic interpolant losses."""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from stochastic_interpolants_diffusers import Interpolant, TimeConditionedMLP, make_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny SI model with diffusers-style components.")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def sample_data(batch_size: int, dim: int, device: torch.device) -> torch.Tensor:
    # Two-mode target distribution.
    means = torch.tensor([[-2.0, 0.0], [2.0, 0.0]], device=device)
    probs = torch.tensor([0.5, 0.5], device=device)
    idx = torch.multinomial(probs, batch_size, replacement=True)
    x = means[idx] + 0.4 * torch.randn(batch_size, 2, device=device)
    if dim > 2:
        pad = torch.zeros(batch_size, dim - 2, device=device)
        x = torch.cat([x, pad], dim=1)
    return x


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TimeConditionedMLP(input_dim=args.dim, hidden_dims=(256, 256), activation="silu").to(device)
    interpolant = Interpolant(path="linear", gamma_type="brownian")
    loss_fn = make_loss("v", interpolant=interpolant)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(args.steps):
        x0 = torch.randn(args.batch_size, args.dim, device=device)
        x1 = sample_data(args.batch_size, args.dim, device=device)
        t = torch.rand(args.batch_size, device=device)

        loss = loss_fn(model, x0, x1, t)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if (step + 1) % 50 == 0:
            print(f"step={step + 1:04d} loss={loss.item():.6f}")

    print("Done.")


if __name__ == "__main__":
    main()
