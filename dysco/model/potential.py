from abc import ABC, abstractmethod
from typing import List, Literal

import torch
import torch.nn as nn

from dysco.model.metric import pairwise_squared_distance
from dysco.model.registry import register_potential
from dysco.utils.model import build_mlp


class ScalarPotential(ABC, nn.Module):
    """An object representing a scalar potential function used to
    estimate the ground-truth marginal distribution of the data
    for accurate contrastive learning.

    Based on Matthes et al. (2023): "Towards a Unified Framework of
    Contrastive Learning for Disentangled Representations"
    """

    def __init__(self, inp_dim: int) -> None:
        super().__init__()
        self.inp_dim = inp_dim

    @abstractmethod
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (*batch, dim)

        Returns:
            Scalar potential values of shape (*batch, 1)
        """
        raise NotImplementedError


@register_potential(("none", "zero", "zero_potential"))
class ZeroPotential(ScalarPotential):
    def __init__(self, inp_dim: int, *args, **kwargs) -> None:
        super().__init__(inp_dim)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """Returns a zero potential for any input."""
        *b, _ = x.shape
        return torch.zeros(*b, 1, device=x.device)


@register_potential("mlp")
class MlpPotential(ScalarPotential):
    """A learnable MLP potential function following Matthes et al. (2023).

    This learns to approximate log(p_s-) - log(Q) to correct for
    non-uniform marginal distributions in contrastive learning.
    """

    def __init__(
        self,
        inp_dim: int,
        hid_dim: int | List[int] | None = None,
        act_fn: str = "GELU",
        **kwargs,
    ) -> None:
        super().__init__(inp_dim)

        if hid_dim is None:
            hid_dim = []
        if isinstance(hid_dim, int):
            hid_dim = [hid_dim]

        dims = [inp_dim, *hid_dim, 1]
        mlp = build_mlp(dims, act_fn, **kwargs)
        self.mlp = nn.Sequential(*mlp)

        # Learnable global offset (the 'c' in Matthes et al.)
        self.offset = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, *args, normalize: bool = True) -> torch.Tensor:
        """
        Forward pass through the MLP potential.

        Args:
            x: Input tensor of shape (*batch, dim)
            normalize: If True, center output to zero mean (recommended for stability)

        Returns:
            Scalar potential of shape (*batch, 1)
        """
        # Compute potential
        potential: torch.Tensor = self.mlp(x)  # (*batch, 1)

        # Normalize to zero mean over batch (crucial for stability)
        if normalize:
            potential = potential - potential.mean()

        return potential + self.offset


@register_potential("kde")
class KdePotential(ScalarPotential):
    """A non-parametric KDE-based potential function.

    This estimates the potential based on a kernel density estimate of the
    data distribution, which can be useful for small datasets or when a
    flexible non-parametric model is desired.
    """

    def __init__(
        self,
        inp_dim: int,
        epsilon: float | Literal["auto"] = "auto",
        min_epsilon: float = 1e-6,
        estimate_on: Literal["support", "query"] = "support",
        **kwargs,
    ) -> None:
        """A non-parametric KDE-based potential function.

        Potential:
            alpha(x) = log q_hat(x)

        with isotropic Gaussian-like KDE
            q_hat(x) \propto (1 / M) * sum_i exp(-||x - x_i||^2 / epsilon)

        Notes:
            - If `epsilon` is a float, it is used directly.
            - If `epsilon="auto"`, epsilon is estimated from the support set using
            an isotropic Scott-style bandwidth rule:

                h = M^(-1 / (d + 4))
                epsilon = 2 * h^2 * mean_feature_variance

            where `mean_feature_variance = trace(Cov(support)) / d`.

            - This is an efficient approximation to a principled KDE bandwidth.
            - For best behavior, the support should be reasonably standardized.
        """
        super().__init__(inp_dim)

        if isinstance(epsilon, str):
            if epsilon != "auto":
                raise ValueError(
                    f"`epsilon` must be a positive float or 'auto', got {epsilon!r}."
                )
            self.auto_epsilon = True
            init_eps = 1.0
        else:
            if epsilon <= 0:
                raise ValueError(f"`epsilon` must be > 0, got {epsilon}.")
            self.auto_epsilon = False
            init_eps = float(epsilon)

        if min_epsilon <= 0:
            raise ValueError(f"`min_epsilon` must be > 0, got {min_epsilon}.")

        if estimate_on not in {"support", "query"}:
            raise ValueError(
                f"`estimate_on` must be 'support' or 'query', got {estimate_on!r}."
            )

        self.estimate_on = estimate_on
        self.min_epsilon = float(min_epsilon)

        self.eps = nn.Buffer(torch.tensor(init_eps, dtype=torch.float32))

    @torch.no_grad()
    def _estimate_epsilon(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate epsilon from a sample cloud x of shape (M, d).

        Uses an isotropic Scott-style rule:
            epsilon = 2 * h^2 * mean_feature_variance
            h = M^(-1 / (d + 4))

        Returns a scalar tensor on the same device/dtype as x.
        """
        if x.ndim != 2:
            raise ValueError(
                f"`x` must have shape (num_points, dim), got shape {tuple(x.shape)}."
            )

        m, d = x.shape
        if d != self.inp_dim:
            raise ValueError(f"Expected input dimension {self.inp_dim}, got {d}.")

        if m < 2:
            return x.new_tensor(self.min_epsilon)

        # Per-feature empirical variance, then averaged to obtain an isotropic scale.
        # unbiased=False is slightly more stable and cheaper.
        var = x.var(dim=0, unbiased=False)
        mean_var = var.mean()

        # Scott factor for d-dimensional KDE.
        h = x.new_tensor(float(m)).pow(-1.0 / (d + 4))

        eps = 2.0 * h.square() * mean_var
        eps = eps.clamp_min(self.min_epsilon)

        return eps

    def forward(
        self,
        query: torch.Tensor,
        support: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Euclidean KDE potential:
            alpha(x) = log q_hat(x),
            q_hat(x) = (1 / (epsilon * M)) * sum_i exp(-||x - x_i||^2 / epsilon)

        Args:
            query: Query tensor of shape (num_queries, dim)
            support: Support tensor of shape (num_support, dim) or None.
            If None, uses `query` as support (i.e., self-KDE).

        Returns:
            Scalar potential values of shape (num_queries, 1)
        """
        # If support is None, use query as support (self-KDE)
        support = query if support is None else support

        m, *_ = support.shape

        if self.auto_epsilon:
            source = support if self.estimate_on == "support" else query
            self.eps = self._estimate_epsilon(source)

        log_m = torch.log(query.new_tensor(float(m)))
        log_e = 0.5 * self.inp_dim * torch.log(self.eps)
        log_norm = log_e + log_m

        d2 = pairwise_squared_distance(query, support)
        logits = -d2 / self.eps  # (num_queries, num_support)

        potential = torch.logsumexp(logits, dim=-1, keepdim=True) - log_norm

        return potential  # (num_queries, 1)
