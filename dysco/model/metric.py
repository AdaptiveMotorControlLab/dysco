from math import log
from typing import Tuple

import torch
import torch.nn.functional

from dysco.model.registry import register_similarity


@torch.jit.script
def pairwise_squared_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Compute the pairwise squared Euclidean distance between two sets of vectors.

    Args:
        x: Tensor of shape (n, d).
        y: Tensor of shape (m, d).

    Returns:
        Tensor of shape (n, m) containing the pairwise squared distances.
    """
    x_sq = (x * x).sum(dim=1, keepdim=True)  # (n, 1)
    y_sq = (y * y).sum(dim=1, keepdim=True).t()  # (1, m)
    xy = x @ y.t()  # (n, m)
    return x_sq + y_sq - 2.0 * xy


@torch.jit.script
@register_similarity("squared_euclidean")
def squared_euclidean_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor
    | float
    | int
    | Tuple[torch.Tensor | float | int, torch.Tensor | float | int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the squared euclidean similarity between the
    reference, positive and negative samples.

    Args:
        ref: Reference tensor of shape (num_ref, n_dim).
        pos: Positive  tensor of shape (num_ref, n_dim).
        neg: Negative  tensor of shape (num_neg, n_dim).
        tau: Temperature scaling factor. Can be a scalar or a tensor of shape (num_ref,).

    Returns:
        pos_sim: Positive similarity tensor of shape (num_ref, 1).
        neg_sim: Negative similarity tensor of shape (num_ref, num_neg).
    """
    if isinstance(tau, tuple):
        tau_pos, tau_neg = tau
    else:
        tau_pos = tau_neg = tau
    if isinstance(tau_pos, (int, float)):
        tau_pos = torch.tensor([float(tau_pos)], device=ref.device)
    if isinstance(tau_neg, (int, float)):
        tau_neg = torch.tensor([float(tau_neg)], device=ref.device)

    tau_pos = tau_pos.view(-1, 1)  # (n_ref, 1)
    tau_neg = tau_neg.view(-1, 1)  # (n_ref, 1)

    # Positive pair distances: (n_ref, 1)
    pos_sim = -(ref - pos).pow(2).sum(dim=1, keepdim=True) / tau_pos

    # Negative pair distances: (n_ref, n_neg)
    neg_sim = -pairwise_squared_distance(ref, neg) / tau_neg

    return pos_sim, neg_sim


@torch.jit.script
@register_similarity("poisson_deviance")
def poisson_deviance_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor | float | int,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the Poisson deviance similarity between the
    reference, positive and negative samples.

    Args:
        ref: Reference tensor of shape (num_ref, n_dim).
        pos: Positive  tensor of shape (num_ref, n_dim).
        neg: Negative  tensor of shape (num_neg, n_dim).
        tau: Temperature scaling factor. Can be a scalar or a tensor of shape (num_ref,).
    Returns:
        pos_dist: Positive distance tensor of shape (num_ref, 1).
        neg_dist: Negative distance tensor of shape (num_ref, num_neg).
    """
    if isinstance(tau, (int, float)):
        tau = torch.tensor([float(tau)], device=ref.device)

    tau = tau.view(-1, 1)  # (n_ref, 1)

    # Positive pair distances: (n_ref, 1)
    pos_sim = -(ref * torch.log(pos + eps) - pos).sum(dim=1, keepdim=True) / tau

    # Negative pair distances: (n_ref, n_neg)
    neg_sim = -(ref.unsqueeze(1) * torch.log(neg + eps) - neg).sum(dim=2) / tau

    return pos_sim, neg_sim


@torch.jit.script
@register_similarity("l_2")
def l_2_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the euclidean similarity between the
    reference, positive and negative samples.

    Args:
            ref: Reference tensor of shape (num_examples, seq_len).
            pos: Positive  tensor of shape (num_examples, seq_len).
            neg: Negative  tensor of shape (num_examples, seq_len).
            tau: Temperature scaling factor.

    Returns:
            pos_dist: Positive distance tensor of shape (num_examples,).
            neg_dist: Negative distance tensor of shape (num_examples, num_examples).
    """
    if isinstance(tau, float):
        tau = torch.tensor(tau, device=ref.device)
    pos_dist = -torch.linalg.norm(ref - pos, 2, dim=-1) / tau
    neg_dist = -torch.cdist(ref, neg, 2.0) / tau
    return pos_dist, neg_dist


@torch.jit.script
@register_similarity("l_1")
def l_1_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the L-1 similarity between the
    reference, positive and negative samples.

    Args:
            ref: Reference tensor of shape (num_examples, seq_len).
            pos: Positive  tensor of shape (num_examples, seq_len).
            neg: Negative  tensor of shape (num_examples, seq_len).
            tau: Temperature scaling factor.

    Returns:
            pos_dist: Positive distance tensor of shape (num_examples,).
            neg_dist: Negative distance tensor of shape (num_examples, num_examples).
    """
    if isinstance(tau, int | float):
        tau = torch.tensor(tau, device=ref.device)

    # pos_dist = -torch.linalg.norm(ref - pos, 1, dim=-1) / temperature
    # neg_dist = -torch.cdist(ref, neg, 1.0) / temperature
    pos_dist = -(ref - pos).abs().sum(dim=-1) / tau

    # Negative pairs: broadcast to (n, n, d), then max over last axis
    #   ref[:, None, :]  has shape (n,1,d)
    #   neg[None, :, :]  has shape (1,n,d)
    diff = (ref.unsqueeze(1) - neg.unsqueeze(0)).abs()
    neg_dist = -diff.sum(dim=-1) / tau.view(-1, 1)
    return pos_dist, neg_dist


@torch.jit.script
@register_similarity("l_inf")
def l_inf_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor | float,
    neg_chunk_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the L-inf similarity between the
    reference, positive and negative samples.

    Args:
            ref: Reference tensor of shape (num_examples, seq_len).
            pos: Positive  tensor of shape (num_examples, seq_len).
            neg: Negative  tensor of shape (num_examples, seq_len).
            temperature: Temperature scaling factor.

    Returns:
            pos_dist: Positive distance tensor of shape (num_examples,).
            neg_dist: Negative distance tensor of shape (num_examples, num_examples).
    """
    if isinstance(tau, float):
        tau = torch.tensor(tau, device=ref.device)
    # pos_dist = -torch.linalg.norm(ref - pos, float('inf'), dim=-1) / temperature
    # neg_dist = -torch.cdist(ref, neg, float('inf')) / temperature
    # Positive pairs: max absolute difference per example

    # ! This fails because of out of memory
    # pos_dist = -(ref - pos).abs().amax(dim=-1) / temperature

    # # Negative pairs: broadcast to (n, n, d), then max over last axis
    # #   ref[:, None, :]  has shape (n,1,d)
    # #   neg[None, :, :]  has shape (1,n,d)
    # diff = (ref.unsqueeze(1) - neg.unsqueeze(0)).abs()
    # neg_dist = -diff.amax(dim=-1) / temperature

    # * Try again with chunking to avoid OOM errors
    # Positive pairs (n,)
    pos_dist = -(ref - pos).abs().amax(dim=1) / tau

    n, d = ref.size()
    # Pre-allocate output
    neg_dist = ref.new_empty((n, n))

    # Process negatives in slices
    for j in range(0, n, neg_chunk_size):
        j_end = j + neg_chunk_size if j + neg_chunk_size <= n else n
        # diff: (n, j_end – j, d)
        #   ref.unsqueeze(1) -> (n,1,d)
        #   neg[j:j_end].unsqueeze(0) -> (1,chunk,d)
        # broadcasting yields (n,chunk,d)
        diff_chunk = (ref.unsqueeze(1) - neg[j:j_end].unsqueeze(0)).abs()

        # reduce over last axis → (n, chunk)
        chunk_sim = -diff_chunk.amax(dim=-1) / tau

        # write into the corresponding columns
        neg_dist[:, j:j_end] = chunk_sim

    return pos_dist, neg_dist


@torch.jit.script
@register_similarity("dot")
def dot_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dot similarity the ref, pos and negative pairs

    Args:
        ref: The reference samples of shape `(n, d)`.
        pos: The positive samples of shape `(n, d)`.
        neg: The negative samples of shape `(n, d)`.
        tau: The temperature scaling factor.

    Returns:
        The similarity between reference samples and positive samples of shape `(n,)`, and
        the similarities between reference samples and negative samples of shape `(n, n)`.
    """
    if isinstance(tau, float):
        tau = torch.tensor(tau, device=ref.device)
    pos_dist = torch.einsum("ni,ni->n", ref, pos) / tau
    neg_dist = torch.einsum("ni,mi->nm", ref, neg) / tau
    return pos_dist, neg_dist


@torch.jit.script
@register_similarity("metric_dot")
def metric_dot_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor,
    met: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dot similarity the ref, pos and negative pairs with
    a metric tensor met. The similarity computes:

    ψ(u, v) = uᵀ M(z) v

    Args:
        ref: The reference samples of shape `(n, d)`.
        pos: The positive samples of shape `(n, d)`.
        neg: The negative samples of shape `(n, d)`.
        tau: The temperature scaling factor.
        met: The metric tensor of shape `(d, d)`.

    Returns:
        The similarity between reference samples and positive samples of shape `(n,)`, and
        the similarities between reference samples and negative samples of shape `(n, n)`.
    """
    if isinstance(tau, float):
        tau = torch.tensor(tau, device=ref.device)
    pos_dist = torch.einsum("ni,ij,nj->n", ref, met, pos) / tau
    neg_dist = torch.einsum("ni,ij,mj->nm", ref, met, neg) / tau
    return pos_dist, neg_dist


@torch.jit.script
@register_similarity("cosine")
def cosine_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor | float,
    detach_norm: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cosine similarity the ref, pos and negative pairs

    Args:
        ref: The reference samples of shape `(n, d)`.
        pos: The positive samples of shape `(n, d)`.
        neg: The negative samples of shape `(n, d)`.
        tau: The temperature scaling factor.

    Returns:
        The similarity between reference samples and positive samples of shape `(n,)`, and
        the similarities between reference samples and negative samples of shape `(n, n)`.
    """
    if isinstance(tau, float):
        tau = torch.tensor(tau, device=ref.device)
    ref_norm = torch.linalg.vector_norm(ref, dim=1, keepdim=True)  # shape (n,d)
    pos_norm = torch.linalg.vector_norm(pos, dim=1, keepdim=True)  # same
    neg_norm = torch.linalg.vector_norm(neg, dim=1, keepdim=True)  # shape (m,d)

    if detach_norm:
        ref_norm = ref_norm.detach()
        pos_norm = pos_norm.detach()
        neg_norm = neg_norm.detach()

    ref = ref / ref_norm
    pos = pos / pos_norm
    neg = neg / neg_norm

    pos_dist = torch.einsum("ni,ni->n", ref, pos) / tau
    neg_dist = torch.einsum("ni,mi->nm", ref, neg) / tau
    return pos_dist, neg_dist


@torch.jit.script
@register_similarity("mahalanobis")
def mahalanobis_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor | float,
    mah: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the Mahalanobis similarity between the
    reference, positive and negative samples.

    Args:
        ref: Reference tensor of shape (n, d).
        pos: Positive  tensor of shape (n, d).
        neg: Negative  tensor of shape (n, d).
        tau: Temperature scaling factor.
        mah: Mahalanobis metric tensor of shape (d, d).

    Returns:
        pos_dist: Positive distance tensor of shape (n,).
        neg_dist: Negative distance tensor of shape (n, n).
    """
    if isinstance(tau, float):
        tau = torch.tensor(tau, device=ref.device)
    # Positive distances
    pos_diff = ref - pos
    pos_dist = -0.5 * (pos_diff @ mah * pos_diff).sum(dim=1) / tau

    # Negative distances
    neg_diff = ref.unsqueeze(1) - neg.unsqueeze(0)
    neg_dist = -0.5 * (neg_diff @ mah * neg_diff).sum(dim=-1) / tau

    return pos_dist, neg_dist


@torch.jit.script
@register_similarity("camberra")
def camberra_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the Canberra similarity between the
    reference, positive and negative samples.

    Args:
        ref: Reference tensor of shape (n, d).
        pos: Positive  tensor of shape (n, d).
        neg: Negative  tensor of shape (n, d).
        tau: Temperature scaling factor.

    Returns:
        pos_dist: Positive distance tensor of shape (n,).
        neg_dist: Negative distance tensor of shape (n, n).
    """
    if isinstance(tau, float):
        tau = torch.tensor(tau, device=ref.device)
    pos_dist = -((ref - pos).abs() / (ref.abs() + pos.abs())).sum(dim=-1) / tau

    diff = (ref.unsqueeze(1) - neg.unsqueeze(0)).abs()
    norm = ref.abs().unsqueeze(1) + neg.abs().unsqueeze(0)
    neg_dist = -(diff / norm).sum(dim=-1) / tau

    return pos_dist, neg_dist


@torch.jit.script
@register_similarity("simplex")
def simplex_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor,
    anchor: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the simplex similarity between the
    reference, positive and negative samples.
    The simplex similarity is a custom asymmetric metric
    defined as:

    d(x, y) = ||x - y||₂ + | min_{z ∈ S} ||x - z||₂ - min_{z ∈ S} ||y - z||₂ |

    where S is the simplex defined by the anchor points.

    Args:
        ref: Reference tensor of shape (n, d).
        pos: Positive  tensor of shape (n, d).
        neg: Negative  tensor of shape (n, d).
        tau: Temperature scaling factor.
        anchor: Anchor tensor of shape (d, d).

    Returns:
        pos_dist: Positive distance tensor of shape (n,).
        neg_dist: Negative distance tensor of shape (n, n).
    """
    if isinstance(tau, float):
        tau = torch.tensor(tau, device=ref.device)
    # Compute the euclidean similarities
    pos_euc, neg_euc = squared_euclidean_similarity(ref, pos, neg, tau)

    # Compute the simplex distances
    ref_simplex = torch.cdist(ref, anchor, p=2.0).min(dim=1).values  # (n,)
    pos_simplex = torch.cdist(pos, anchor, p=2.0).min(dim=1).values  # (n,)
    neg_simplex = torch.cdist(neg, anchor, p=2.0).min(dim=1).values  # (n,)
    pos_sim = (ref_simplex - pos_simplex).abs()  # (n,)
    neg_sim = (ref_simplex.unsqueeze(1) - neg_simplex).abs()  # (n, n)

    pos_dist, neg_dist = pos_euc - pos_sim, neg_euc - neg_sim

    pos_dist = pos_dist / tau
    neg_dist = neg_dist / tau

    return pos_dist, neg_dist


@torch.jit.script
@register_similarity("triangulation")
def triangulation_similarity(
    ref: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    tau: torch.Tensor | float,
    anchor: torch.Tensor,
    p: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Distance-vector similarity that breaks rotational symmetry.

    Every sample x is mapped to the K-dimensional vector
        v(x) = [‖x - a₁‖², …, ‖x - a_K‖²],
    then distances are measured in that space.

    Args:
        ref : (N, d) - reference samples.
        pos : (N, d) - positive samples.
        neg : (N, d) - negative samples.
        tau : float - temperature scaling factor.
        anchor : (K, d) - anchor points.
        p : float, default 1.0 - p-norm to use for distance computation.

    Returns:
        pos_dist : (N,)  - element-wise distances between *ref* and *pos*.
        neg_dist : (N,N) - all-pairs distances between *ref* and *neg*.
    """
    if isinstance(tau, float):
        tau = torch.tensor(tau, device=ref.device)
    v_ref = (ref.unsqueeze(1) - anchor.unsqueeze(0)).pow(2).sum(dim=-1)  # (N, K)
    v_pos = (pos.unsqueeze(1) - anchor.unsqueeze(0)).pow(2).sum(dim=-1)  # (N, K)
    v_neg = (neg.unsqueeze(1) - anchor.unsqueeze(0)).pow(2).sum(dim=-1)  # (N, K)

    pos_dist = torch.norm(v_ref - v_pos, p=p, dim=-1) / tau  # (N,)
    neg_dist = torch.cdist(v_ref, v_neg, p=p) / tau  # (N, N)

    return pos_dist, neg_dist


@torch.jit.script
@register_similarity("chamfer")
def chamfer_dist(
    p_a: torch.Tensor,
    p_b: torch.Tensor,
    tau: torch.Tensor | float = 5e-2,
    soft: bool = True,
) -> torch.Tensor:
    """
    Differentiable Chamfer distance with an optional soft-minimum.

    When ``soft=True`` the hard minima are replaced by the temperature-controlled
    soft minimum

        softmin_τ(d) = -τ · log ∑_j exp(-d / τ),

    which provides smoother gradients.  Setting τ→0 (or ``soft=False``) recovers
    the classical Chamfer distance.

    Parameters
    ----------
    p_a, p_b : torch.Tensor
        Point clouds shaped ``(n, d)`` and ``(m, d)``.
    tau : float, default 0.05
        Temperature.  Smaller → closer to hard min.
    soft : bool, default True
        If ``False`` fall back to the original hard-minimum version.

    Returns
    -------
    torch.Tensor
        Scalar Chamfer distance.
    """
    n, d = p_a.shape
    m, _ = p_b.shape

    if isinstance(tau, float):
        tau = torch.tensor(tau, device=p_a.device)

    # (n, m) pair-wise squared Euclidean distances
    dist_sq = torch.cdist(p_a, p_b, p=2.0) ** 2

    if soft and tau > 0.0:
        # NOTE: We add the log(n) (or log(m)) term to ensure that the soft-minimum
        # is always non-negative, which is important for the loss.
        mins_a = tau * (log(n) - torch.logsumexp(-dist_sq / tau, dim=1))  # (n,)
        mins_b = tau * (log(m) - torch.logsumexp(-dist_sq / tau, dim=0))  # (m,)
    else:
        mins_a = dist_sq.min(dim=1).values
        mins_b = dist_sq.min(dim=0).values

    return mins_a.sum() + mins_b.sum()


@torch.jit.script
@register_similarity("columb_repulsion")
def columb_repulsion(anchor: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute a repulsion loss based on the Coulomb potential between anchor points.
    """
    n, d = anchor.shape

    # Compute pairwise distances
    pdist = torch.nn.functional.pdist(anchor, p=2.0)
    # Compute Coulomb potential
    potential = 1.0 / (pdist + eps)

    return potential.mean()
