import json
from collections import namedtuple
from dataclasses import dataclass
from importlib import import_module
from typing import Callable, List

import torch
from torch.distributions import Categorical

BatchIdx = namedtuple("BatchIdx", ["batch", "view", "time"])


@dataclass(slots=True, frozen=True)
class ContrastiveIdx:
    ref: BatchIdx
    pos: BatchIdx
    neg: BatchIdx

    @classmethod
    def sample_for(
        cls,
        data: torch.Tensor,
        num_ref: int = 1,
        num_neg: int = 1,
    ) -> "ContrastiveIdx":
        device = data.device
        b, v, t, c = data.shape

        # Sample batch indices
        rand_offs = torch.randint(1, b, (num_neg * b,))
        r_batch_idxs = torch.arange(b).repeat_interleave(num_ref)
        n_batch_idxs = torch.arange(b).repeat_interleave(num_neg)
        p_batch_idxs = r_batch_idxs
        n_batch_idxs = (n_batch_idxs + rand_offs) % b

        # Sample view indices
        # NOTE: We allow both within-view and cross-view terms
        rand_offs = torch.randint(0, v, (num_ref * b,))
        r_view_idxs = torch.randint(0, v, (num_ref * b,))
        n_view_idxs = torch.randint(0, v, (num_neg * b,))
        p_view_idxs = (r_view_idxs + rand_offs) % v

        # Sample time indices
        r_time_idxs = torch.randint(0, t, (num_ref * b,))
        n_time_idxs = torch.randint(0, t, (num_neg * b,))
        p_time_idxs = r_time_idxs

        return cls(
            ref=BatchIdx(r_batch_idxs, r_view_idxs, r_time_idxs),
            pos=BatchIdx(p_batch_idxs, p_view_idxs, p_time_idxs),
            neg=BatchIdx(n_batch_idxs, n_view_idxs, n_time_idxs),
        ).to(device)

    def to(self, device: torch.device) -> "ContrastiveIdx":
        return ContrastiveIdx(
            ref=BatchIdx(*[x.to(device) for x in self.ref]),
            pos=BatchIdx(*[x.to(device) for x in self.pos]),
            neg=BatchIdx(*[x.to(device) for x in self.neg]),
        )


def as_dict(desc: str) -> dict:
    return json.loads(desc)


def get_distribution(
    name: str,
    **kwargs,
) -> torch.distributions.Distribution:
    """
    Returns a distribution class by name.
    """
    if name == "none":
        return DummyDistribution()

    module = import_module(f".{name}", package="torch.distributions")
    distr = getattr(module, f"{name.capitalize()}")

    return distr(**kwargs)


def get_transform(
    name: str,
    **kwargs,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Returns a noise transform function given a noise distribution
    """
    distribution = get_distribution(name, **kwargs)

    def transform(t: torch.Tensor) -> torch.Tensor:
        return distribution.sample(t.shape).to(t.device)

    return transform


class DummyDistribution(torch.distributions.Distribution):
    def __init__(self):
        super().__init__(validate_args=False)

    def sample(self, sample_shape=torch.Size()):
        return torch.zeros(sample_shape)


def sample(
    num: int | torch.Size,
    low: int = 0,
    high: int = 1,
    values: List[int] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample values from a categorical distribution.
    If no values are provided, samples from the integers in [low, high).
    If values are provided, samples from the given list of values instead.

    Args:
        num: Number of indices to sample.
        low: Lower bound of the sampling range (inclusive).
        high: Upper bound of the sampling range (exclusive).
        values: Optional list of values to sample from.
    Returns:
        idxs: Sampled indices tensor.
    """
    if isinstance(num, int):
        num = torch.Size((num,))

    values = values or torch.arange(low, high)
    values = torch.as_tensor(values)
    probs = torch.ones_like(values, dtype=torch.float32) / len(values)

    dist = Categorical(probs=probs)
    idxs = dist.sample(num)

    return values[idxs]


def sample_rot(
    dim: int,
    num_samples: int = 1,
    proper: bool = True,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Generate a random rotation matrix of size (dim, dim).

    Args:
        dim: Dimension of the square rotation matrix.
        num_samples: Number of independent rotation matrices to generate.
        proper: If True, ensure the rotation is proper (det = 1). If False, allow improper rotations (det = -1).
        device: Device on which to create the tensor. If None, uses the current device.

    Returns:
        A tensor of shape (num_samples, dim, dim) containing random rotation matrices.
    """
    # Generate a random orthogonal matrices using QR decomposition
    mats = torch.randn(num_samples, dim, dim, device=device)
    Q, _ = torch.linalg.qr(mats)

    if proper:
        # Make sure it's a proper rotation (det = 1)
        det = torch.linalg.det(Q)
        mask = det < 0
        Q[mask, 0] *= -1

    return Q.squeeze(0)


def sample_perm(
    dim: int,
    num_samples: int = 1,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Generate a random permutation matrix of size (dim, dim).

    Args:
        dim: Dimension of the square permutation matrix.
        num_samples: Number of independent permutation matrices to generate.
        device: Device on which to create the tensor. If None, uses the current device.

    Returns:
        A tensor of shape (num_samples, dim, dim) containing random permutation matrices.
    """
    perms = []
    for _ in range(num_samples):
        perm_indices = torch.randperm(dim, device=device)
        perm_matrix = torch.zeros((dim, dim), device=device)
        perm_matrix[torch.arange(dim), perm_indices] = 1.0
        perms.append(perm_matrix)
    return torch.stack(perms).squeeze(0)


def sample_spd(
    dim: int,
    num_samples: int = 1,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Generate a random symmetric positive definite matrix of size (dim, dim)."""
    mats = torch.randn(num_samples, dim, dim, device=device)
    spd_mats = mats.transpose(-2, -1) @ mats  # A^T * A is SPD
    return spd_mats.squeeze(0)
