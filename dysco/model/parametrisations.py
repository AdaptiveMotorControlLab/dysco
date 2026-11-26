import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import orthogonal

from dysco.utils.misc import inv_softplus


class SPDCholesky(nn.Module):
    """
    Learn an SPD matrix via an unconstrained lower-triangular factor.
    If diagonal=True, learns a diagonal SPD efficiently.
    """

    def __init__(
        self,
        n_dim: int,
        diagonal: bool = False,
        min_eig: float = 1e-6,
        fix_det: bool = False,
    ):
        super().__init__()
        self.n = n_dim
        self.diagonal = diagonal
        self.min_eig = float(min_eig)
        self.fix_det = fix_det

    def forward(self, orig: torch.Tensor) -> torch.Tensor:
        if self.diagonal:
            d = torch.diagonal(orig)
            d = F.softplus(d) + self.min_eig  # positive
            out = torch.diag(d)  # (n,n)
        else:
            L = torch.tril(orig)
            d = torch.diagonal(L)
            # make diagonal strictly positive & well-conditioned
            D = F.softplus(d) + self.min_eig
            L = L - torch.diag(d) + torch.diag(D)
            out = L @ L.T

        if self.fix_det:
            # Scale to fix determinant to 1
            det = torch.det(out)
            out = out / (det.abs() ** (1 / self.n))
        return out

    @torch.no_grad()
    def right_inverse(self, spd: torch.Tensor) -> torch.Tensor:
        """Map SPD to unconstrained parameters (not unique)."""
        L = torch.linalg.cholesky(spd)
        d = torch.diagonal(L)

        D = torch.clamp_min(d - self.min_eig, min=1e-12)
        D = inv_softplus(D)
        if self.diagonal:
            return torch.diag(D)  # (n, n)
        else:
            return L - torch.diag(d) + torch.diag(D)


class SPDEigen(nn.Module):
    """
    Map (log-)eigenvalues x -> SPD = O diag(softplus(x)+eps) O^T,
    with O an orthogonal matrix learned & constrained.
    """

    def __init__(self, n_dim: int, diagonal: bool = False, min_eig: float = 1e-6):
        super().__init__()
        self.n = n_dim
        self.diagonal = diagonal
        self.min_eig = float(min_eig)

        # Learn an orthogonal matrix O; do NOT reassign after parametrization.
        self.ortho = nn.Parameter(torch.eye(n_dim))
        orthogonal(self, "ortho")  # wraps self.ortho with an orthogonal parametrization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., n) unconstrained (logit-like) eigenvalues
        returns: (..., n, n) SPD
        """
        if x.shape[-1] != self.n:
            raise ValueError(f"x must have last dim {self.n}, got {x.shape}.")
        lam = F.softplus(x) + self.min_eig  # (..., n), strictly positive
        if self.diagonal:
            return torch.diag_embed(lam)  # no need for O when diagonal
        O = self.ortho  # (n, n), orthogonal by parametrization
        # O diag(lam) O^T with broadcasting over batch dims
        return O @ torch.diag_embed(lam) @ O.T

    @torch.no_grad()
    def right_inverse(self, spd: torch.Tensor) -> torch.Tensor:
        """Return a log-eigenvalue vector for a given SPD (non-unique for O)."""
        eigvals, eigvecs = torch.linalg.eigh(spd)
        if not torch.all(eigvals > 0):
            raise ValueError("Matrix is not positive definite.")
        # Optional: canonicalize signs of eigenvectors to reduce discontinuities
        # by making the largest-magnitude element in each column positive.
        idx = torch.argmax(eigvecs.abs(), dim=0)
        signs = torch.sign(eigvecs.gather(0, idx.unsqueeze(0))).squeeze(0)
        eigvecs = eigvecs * signs
        # Update O without breaking parametrization
        # Use assignment instead of .copy_() to properly handle the parametrized tensor
        self.ortho = eigvecs

        lam = torch.clamp_min(eigvals - self.min_eig, min=1e-12)
        return inv_softplus(lam)


class HardConcreteParametrization(nn.Module):
    """
    Hard-concrete mask (Louizos et al., 2018) implemented as a *parametrisation*.
    Does **not** own the underlying weight - it just transforms the view that a
    Module sees.  Call .regulariser() to obtain λ·E[‖Z‖₀].
    """

    def __init__(
        self,
        shape: int | Tuple[int, ...],
        *,
        p0: float = 0.5,
        T: float = 2 / 3,
        lo: float = -0.1,
        hi: float = 1.1,
    ):
        super().__init__()
        self.T, self.lo, self.hi = T, lo, hi
        # log-odds of “gate open”
        self.log_alpha = nn.Parameter(
            torch.full(shape, math.log(1 - p0) - math.log(p0))
        )

    # — parametrisation interface -------------------------------------------
    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        if self.training:
            u = torch.rand_like(self.log_alpha)
            s = (torch.log(u) - torch.log1p(-u) + self.log_alpha) / self.T
            s = F.sigmoid(s).clamp(0, 1)  # concrete[0,1]
            z = s * (self.hi - self.lo) + self.lo  # stretch
            z = z.clamp(0, 1)  # hard-concrete
        else:  # deterministic in eval()
            s = F.sigmoid(self.log_alpha) * (self.hi - self.lo) + self.lo
            z = (s > 0.5).float()
        # straight-through estimator
        print(f"z: {z.shape}, s: {s.shape}, weight: {weight.shape}")
        return weight * (z.detach() + (s - s.detach()))

    # — analytic expected L₀ term -------------------------------------------
    def l0_loss(self) -> torch.Tensor:
        logit = self.log_alpha - self.T * math.log(-self.lo / self.hi)
        q_open = F.sigmoid(logit)  # P(z ≠ 0)
        return q_open.sum()


class SignFlipParametrization(nn.Module):
    """
    Parametrization that attaches one scalar gate per output feature whose *magnitude*
    is constrained to ~1, so the gate only controls the *sign*.
    The gate is implemented as s = tanh(k alpha) with k >> 1; this saturates quickly to
    ±1 while remaining differentiable around alpha≈0.  Flipping the sign therefore only
    requires moving alpha through zero (a single scalar per output channel) instead of
    updating an entire row of the weight matrix.
    """

    def __init__(self, out_features: int, scale: float = 5.0):
        super().__init__()
        # Initialise α so that tanh(k · α) ≈ 1  →  start with sign = +1
        self.alpha = nn.Parameter(torch.randn(out_features) * 0.01)
        self.scale = scale

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        # s ∈ (–1, 1), rapidly saturating to ±1
        # Add random normal noise to alpha during training
        s = torch.tanh(self.scale * self.alpha)
        # Keep the magnitude of each row unchanged by dividing out |s|
        # (gradient flows through s, not through the detached factor).
        return (weight / (s.abs().unsqueeze(1).detach() + 1e-12)) * s.unsqueeze(1)
