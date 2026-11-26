from abc import ABC
from typing import Callable, Literal

import torch
from torch import nn

from dysco.model.registry import register_decoder


class Decoder(ABC, nn.Module):
    def __init__(
        self,
        inp_dim: int,
        out_dim: int,
    ) -> None:
        super().__init__()
        self.inp_dim = inp_dim
        self.out_dim = out_dim

        self.body: nn.Module
        self.prj_inp: nn.Module | Callable[[torch.Tensor], torch.Tensor] = nn.Identity()
        self.prj_out: nn.Module | Callable[[torch.Tensor], torch.Tensor] = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_length, inp_dim)

        Returns:
            Decoded tensor of shape (batch_size, seq_length, out_dim)
        """
        x = torch.atleast_3d(x)

        x = self.prj_inp(x)
        x = self.body(x)
        x = self.prj_out(x)
        return x


@register_decoder(("none", "no_decoder", "identity"))
class NoDecoder(Decoder):
    """
    A placeholder decoder that performs no operation.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(0, 0)

        self.body = nn.Identity()


@register_decoder("poisson")
class PoissonDecoder(Decoder):
    def __init__(
        self,
        inp_dim: int,
        out_dim: int,
        dt: float = 1.0,
        rectification: Literal["softplus", "exp"] = "softplus",
        **kwargs,
    ) -> None:
        super().__init__(inp_dim, out_dim)

        match rectification:
            case "softplus":
                rect = nn.functional.softplus
            case "exp":
                rect = torch.exp
            case _:
                raise ValueError(f"Unknown rectification type: {rectification}")

        self.body = nn.Linear(inp_dim, out_dim, **kwargs)
        self.prj_out = lambda x: dt * rect(x)
