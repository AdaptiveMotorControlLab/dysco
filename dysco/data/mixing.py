from abc import ABC
from math import sqrt
from typing import List, Literal

import numpy as np
import torch
import torch.nn as nn

from dysco.data.registry import register_mixing
from dysco.utils.misc import polar
from dysco.utils.model import build_mlp


class MixingFunction(ABC, nn.Module):
    def __init__(self, inp_dim: int, out_dim: int):
        super().__init__()
        self.inp_dim = inp_dim
        self.out_dim = out_dim

    @torch.no_grad()
    def prepare(self, t: torch.Tensor, traj: torch.Tensor) -> None:
        """Prepare the mixing function before training or evaluation."""
        pass


@register_mixing(("none", "no_mix"))
class NoMix(MixingFunction):
    def __init__(self, inp_dim: int, out_dim: int, **kwargs):
        assert (
            inp_dim == out_dim
        ), "Input and output dimensions must be the same for NoMix."
        super().__init__(inp_dim, out_dim)

    def forward(self, t: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        """
        No mixing function, returns the input as is.
        """
        return x_t


@register_mixing("pad")
class PadMix(MixingFunction):
    def __init__(self, inp_dim: int, out_dim: int, pad_value: float = 0.0, **kwargs):
        super().__init__(inp_dim, out_dim)

        self.pad_value = pad_value

    def forward(self, t: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        """
        Padding mixing function, pads the input with <pad_value> to match the output dimension.
        """
        pad_size = self.out_dim - self.inp_dim
        if pad_size < 0:
            raise ValueError(
                "Output dimension must be greater than or equal to input dimension."
            )
        padding = (
            torch.ones((*x_t.shape[:-1], pad_size), device=x_t.device, dtype=x_t.dtype)
            * self.pad_value
        )
        return torch.cat([x_t, padding], dim=-1)


@register_mixing("linear")
class LinearMix(MixingFunction):
    def __init__(
        self,
        inp_dim: int,
        out_dim: int,
        use_bias: bool = False,
        shear: Literal["none", "diagonal", "full"] = "none",
    ):
        super().__init__(inp_dim, out_dim)

        # Build a random linear matrix and decompose it into the rotational
        # and shear components using polar decomposition
        mat = torch.randn((out_dim, inp_dim)) / sqrt(inp_dim)
        self.rot, self.shear = polar(mat)
        self.bias = torch.randn(out_dim) if use_bias else torch.zeros(out_dim)

        match shear:
            case "none":
                self.shear = torch.eye(out_dim, inp_dim)
            case "diagonal":
                self.shear = torch.diag(torch.diag(self.shear))
            case "full":
                pass
            case _:
                raise ValueError(f"Invalid shear option: {shear}")

    def __call__(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the linear mixing function.
        Args:
            time (torch.Tensor): Time tensor of shape (seq_len).
            x (torch.Tensor): Input tensor of shape (seq_len, lat_dim).
        """
        x = x @ self.shear @ self.rot + self.bias

        return x


@register_mixing("mlp")
class MLPMix(MixingFunction):
    def __init__(
        self,
        inp_dim: int,
        out_dim: int,
        hid_dim: int | List[int] | None = None,
        act_fn: str = "ReLU",
        cond_thr: float = 0.25,
        num_samp: int = 1000,
        **kwargs,
    ):
        super().__init__(inp_dim, out_dim)

        if isinstance(hid_dim, int):
            hid_dim = [hid_dim]
        elif hid_dim is None:
            hid_dim = []

        def randmat(n: int) -> torch.Tensor:
            """Generate a random matrix with condition number less than 1."""
            mat = 2 * torch.rand((n, n)) - 1
            mat = mat / torch.sum(mat * mat, dim=0).sqrt()
            return mat

        def cond(mat: torch.Tensor) -> float:
            """Compute the condition number of a square matrix."""
            return torch.linalg.cond(mat, p=2).item()

        # Estimate the distribution of the condition numbers
        # for every dimension of the hidden layers
        dims = [inp_dim, *hid_dim, out_dim]
        unique_dims = set(hid_dim) | {inp_dim, out_dim}
        cond_samples = {
            n: [cond(randmat(n)) for _ in range(num_samp)] for n in unique_dims
        }
        cond_thres = {
            n: np.sort(cond)[int(num_samp * cond_thr)]
            for n, cond in cond_samples.items()
        }

        mlp = build_mlp(dims, act_fn, **kwargs)

        # Iterate over the linear layers and re-initialize the weights
        # of the mixing layers to have condition number less than the threshold
        for mix in mlp.modules():
            if not isinstance(mix, nn.Linear):
                continue
            n, m = mix.weight.shape
            if n != m:
                continue

            # Initialize the weights of the mixing layers
            cond_num = cond_thres[n] + 1
            while cond_num > cond_thres[n]:
                # Initialize the mixing layer with random weights
                mat = randmat(n)

                # Compute the condition number of the mixing layer
                cond_num = cond(mat)
            mix.weight.data = mat

        self.mlp = nn.Sequential(*mlp)

        # Set all the parameters to be non-trainable
        for param in self.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the MLP.
        Args:
            time (torch.Tensor): Time tensor of shape (*batch, seq_len).
            x (torch.Tensor): Input tensor of shape (*batch, seq_len, lat_dim).

        Returns:
            torch.Tensor: Output tensor of shape (*batch, seq_len, out_dim).
        """
        x = self.mlp(x)

        return x
