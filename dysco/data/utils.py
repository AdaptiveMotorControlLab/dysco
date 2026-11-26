from dataclasses import dataclass
from itertools import pairwise
from typing import Callable, Tuple

import torch


def sdeint(
    f: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    g: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | float,
    x_0: torch.Tensor,
    time: torch.Tensor,
    multiplicative: bool = False,
    boundary: Tuple[torch.Tensor, torch.Tensor]
    | Callable[[torch.Tensor], torch.Tensor]
    | None = None,
    method: str = "euler_maruyama",
) -> torch.Tensor:
    """Integrate an SDE using the specified method.

    Args:
        f: Drift function of the SDE, f(t, x).
        g: Diffusion function of the SDE, g(t, x), or a scalar diffusion coefficient.
        x_0: Initial state tensor of shape (dim,).
        time: Time points tensor of shape (seq_len,).
        multiplicative: If True, noise is multiplicative (scaled by state).
        boundary: Hard boundary constraints, either as (low, high) tensors or a callable.
        method: Integration method to use ("euler_maruyama",).

    Returns:
        Tensor of shape (seq_len, dim) containing the integrated trajectory.
    """
    VALID_METHODS = ("euler_maruyama",)

    match method:
        case "euler_maruyama":
            return euler_maruyama(f, g, x_0, time, multiplicative, boundary)
        case _:
            raise ValueError(
                f"Unknown method: {method}. Available methods: {VALID_METHODS}"
            )


def euler_maruyama(
    f: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    g: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | float,
    x_0: torch.Tensor,
    time: torch.Tensor,
    multiplicative: bool = False,
    boundary: Tuple[torch.Tensor, torch.Tensor]
    | Callable[[torch.Tensor], torch.Tensor]
    | None = None,
) -> torch.Tensor:
    """Integrate an SDE using the Euler-Maruyama method."""
    D = (
        (lambda t, x: g * torch.ones_like(x)) if isinstance(g, (int, float)) else g
    )  # noqa: E731

    t, d = len(time), len(x_0)
    device = x_0.device
    x_t = torch.zeros((t, d), device=device)
    x_t[0] = x_0.clone()
    for t, (t0, t1) in enumerate(pairwise(time)):
        dt = t1 - t0
        noise = D(t0, x_t[t]) * torch.randn_like(x_0) * dt**0.5
        noise = noise * x_t[t] if multiplicative else noise
        x_t[t + 1] = x_t[t] + f(t0, x_t[t]) * dt + noise
        x_t[t + 1] = apply_boundary(x_t[t + 1], boundary)
    return x_t


def apply_boundary(
    x: torch.Tensor,
    boundary: Tuple[torch.Tensor, torch.Tensor]
    | Callable[[torch.Tensor], torch.Tensor]
    | None,
) -> torch.Tensor:
    """Apply hard boundary constraints to the state."""
    if boundary is None:
        return x
    elif callable(boundary):
        return boundary(x)
    else:
        low, high = boundary
        return torch.clip(x, min=low, max=high)


@dataclass
class Trajectory:
    path: str
    t_0: torch.Tensor
    x_0: torch.Tensor
    t: torch.Tensor
    x: torch.Tensor
    f: torch.Tensor
    u: torch.Tensor | None = None

    def __post_init__(self):
        if self.u is None:
            self.u = torch.zeros(
                (self.n_steps, 1), dtype=self.x.dtype, device=self.x.device
            )
        elif self.u.ndim == 1:
            self.u = self.u.unsqueeze(-1)

    @property
    def n_steps(self) -> int:
        return int(self.t.shape[0])
