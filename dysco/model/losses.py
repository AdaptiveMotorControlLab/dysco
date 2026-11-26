from math import log
from typing import Literal, Tuple

import torch
import torch.distributions as dist
from einops import rearrange
from torch.func import jvp
from torch.nn.functional import cosine_similarity, mse_loss

from dysco.model.registry import get_loss, get_similarity, register_loss
from dysco.utils.data import ContrastiveIdx
from dysco.utils.misc import functional, robust_gradient


def _check_input(
    pred: torch.Tensor, targ: torch.Tensor, detach: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Remove multiple batch dimensions
    pred = rearrange(pred, "... t c -> (...) t c")
    targ = rearrange(targ, "... t c -> (...) t c")

    if pred.shape != targ.shape:
        raise ValueError(
            f"Shape mismatch in loss: pred {pred.shape} vs targ {targ.shape}"
        )

    if detach:
        targ = targ.detach()

    return pred, targ


def _multi_metric_loss(
    pred: torch.Tensor,
    targ: torch.Tensor,
    metric: Literal["mse", "nmse", "ratio", "cosine"] = "mse",
    eps: float = 1e-6,
) -> torch.Tensor:
    match metric:
        case "mse":
            loss = mse_loss(pred, targ, reduction="none")
            loss = loss.mean(dim=-1)
        case "nmse":
            norm = targ.pow(2).sum(dim=-1).detach() + eps
            loss = mse_loss(pred, targ, reduction="none")
            loss = loss.sum(dim=-1) / norm
        case "ratio":
            num = (pred - targ).abs().sum(dim=-1)
            den = (pred + targ).abs().sum(dim=-1)
            ratio = (num) / (den + eps)
            loss = torch.log1p(ratio)
        case "cosine":
            loss = 1 - cosine_similarity(pred, targ, dim=-1)
        case _:
            raise ValueError(
                f'Unknown metric: {metric}. Available metrics: ["mse", "nmse", "ratio", "cosine"]'
            )
    return loss


@register_loss("dyn_cl")
def contrastive_loss(
    p_f: torch.Tensor,
    p_b: torch.Tensor,
    z_t: torch.Tensor,
    dt: float,
    metric: dict | None = None,
    loss_kw: dict | None = None,
    num_ref: int | None = None,
    num_neg: int | None = None,
    fn_margin: float | None = None,
    potential: torch.nn.Module | None = None,
    temperature: float | dict = 1.0,
) -> torch.Tensor:
    """
    Compute the contrastive InfoNCE loss.

    Args:
        p_t: Forward predicted latents of shape (batch_size, num_views, seq_len, lat_dim).
            This tensor will be used to sample the reference and negative examples.
        p_b: Backward predicted latents of shape (batch_size, num_views, seq_len, lat_dim).
            This tensor will be used to sample the reference and negative examples.
        z_t: Latent tensor of shape (batch_size, num_views, seq_len, lat_dim).
            This tensor will be used to sample the positive and negative examples.
        dt: Time step size for scaling the temperature.
        metric: Dictionary containing the similarity metric description.
        loss_kw: Dictionary containing the loss description.
        num_ref: Number of reference examples to sample per batch.
        num_neg: Number of negative examples to sample per batch.
        fn_margin: Optional margin for filtering false negatives. Negatives whose similarity is above (pos_sim - fn_margin) will be masked out.
        potential: Optional potential function to compensate for non-uniform marginals.
        temperature: Optional temperature for the contrastive loss, either a single
            float or a dictionary with "positive" and "negative" temperatures.

    Returns:
        loss: Contrastive loss tensor.
    """
    num_ref = num_ref or 1
    num_neg = num_neg or 1
    metric = dict(metric or {"name": "squared_euclidean"})
    loss_kw = dict(loss_kw or {"name": "full_infonce"})
    similarity = get_similarity(metric.pop("name"))
    criterion = get_loss(loss_kw.pop("name"))

    # * ---- Sample positive and negative indices ---- *
    b, v, n, c = z_t.shape
    device = z_t.device

    idxs = ContrastiveIdx.sample_for(
        data=z_t,
        num_ref=num_ref,
        num_neg=num_neg,
    )

    # p_f shape: (*batch, num_view, seq_len, lat_dim)
    # p_b shape: (*batch, num_view, seq_len, lat_dim)
    # z_t shape: (*batch, num_view, seq_len, lat_dim)
    ref_fwd: torch.Tensor = p_f[idxs.ref]  # (num_ref, c)
    ref_bwd: torch.Tensor = p_b[idxs.ref]  # (num_ref, c)
    pos_enc: torch.Tensor = z_t[idxs.pos]  # (num_ref, c)
    pos_bwd: torch.Tensor = p_b[idxs.pos]  # (num_ref, c)
    neg_enc: torch.Tensor = z_t[idxs.neg]  # (num_neg, c)
    neg_fwd: torch.Tensor = p_f[idxs.neg]  # (num_neg, c)
    neg_bwd: torch.Tensor = p_b[idxs.neg]  # (num_neg, c)

    # Comparisons are: f-vs-enc, b-vs-enc, f-vs-b
    ref: torch.Tensor = torch.cat(
        [ref_fwd, ref_bwd, ref_fwd], dim=0
    )  # (3 * num_ref, c)
    pos: torch.Tensor = torch.cat(
        [pos_enc, pos_enc, pos_bwd], dim=0
    )  # (3 * num_ref, c)
    neg: torch.Tensor = torch.cat(
        [neg_enc, neg_fwd, neg_bwd], dim=0
    )  # (3 * num_neg, c)

    if isinstance(temperature, dict):
        temperature = dict(temperature)  # copy to avoid mutating input
        tau_pos = temperature.pop("positive")
        tau_neg = temperature.pop("negative")
    else:
        tau_pos = tau_neg = temperature

    # Use temperature proportional to the number of prediction steps
    # NOTE: For forward-encoder comparison the time difference is how many
    # steps forward we are predicting, for backward-encoder it's how many steps backward,
    # and for forward-backward it's always T - 1, i.e. the maximum time difference.
    rtime = idxs.ref.time.clamp_min(1)  # (num_ref,)
    scale = 2 * dt * torch.cat([rtime, rtime, torch.full_like(rtime, n - 1)])
    tau_pos = tau_pos**2 * scale
    tau_neg = tau_neg**2 * scale

    # * ---- Compute the ref/pos and ref/neg similarities ---- *
    pos_sim, neg_sim = similarity(ref, pos, neg, tau=(tau_pos, tau_neg), **metric)

    # Mask out "false" negatives, i.e. negative whose similarity is too high,
    # potentially due to cycles in the dynamics or to the presence of conserved quantities.
    if fn_margin is not None:
        fn = neg_sim >= (
            pos_sim.detach() - fn_margin
        )  # (b * num_samples, b * num_samples)
        neg_sim = neg_sim.masked_fill(fn, -float("inf"))

    if potential is not None:
        # NOTE: pos_sim shape is (n_ref, 1) and neg_sim shape is (n_ref, n_neg).
        # potential() returns (n_*, 1), so we construct:
        # - [positive] (n_ref, 1) - (n_ref, 1) -> (n_ref, 1)
        # - [negative] (n_ref, n_neg) - (n_neg, 1).T -> (n_ref, n_neg)
        subsamp = torch.randint(0, b * v * n, (2 * v * b,), device=device)
        support = rearrange(z_t, "... c -> (...) c")
        support = support[subsamp].detach()  # (b, c)

        # Block structure:
        # 0:num_ref           -> ref_fwd vs pos_enc
        # num_ref:2*num_ref   -> ref_bwd vs pos_enc
        # 2*num_ref:3*num_ref -> ref_fwd vs pos_bwd  (do NOT correct)
        pos_alpha = potential(pos[: 2 * b * num_ref], support=support)
        neg_alpha = potential(neg, support=support).T

        # pos_sim = pos_sim - potential(pos, support=support)
        # neg_sim = neg_sim - potential(neg, support=support).T
        pos_sim[: 2 * b * num_ref] = pos_sim[: 2 * b * num_ref] - pos_alpha
        neg_sim[: 2 * b * num_ref] = neg_sim[: 2 * b * num_ref] - neg_alpha

    # * ---- Compute the contrastive loss ---- *
    loss, *_ = criterion(pos_sim, neg_sim, **loss_kw)

    return loss


@register_loss("traj_rec")
def traj_rec_loss(
    pred: torch.Tensor,
    targ: torch.Tensor,
    discount: float = 1.0,
    detach: bool = False,
    dt: float = 1.0,
    **kwargs,
) -> torch.Tensor:
    """Trajectory reconstruction loss.

    Args:
        pred: Predicted tensor of shape (*any, seq_len, inp_dim).
        targ: Target tensor of shape (*any, seq_len, inp_dim).
        field: Optional Field tensor of shape (*any, seq_len, inp_dim).
        discount: Discount factor for the exponential decay.
        metric: Metric to use for the loss computation, either "mse" or "ratio".
        eps: Small value to avoid division by zero.

    Returns:
        loss: Dynamic reconstruction loss tensor.
    """
    *b, t, c = pred.shape

    pred, targ = _check_input(pred, targ, detach=detach)

    decay = discount ** torch.arange(t, device=pred.device)
    decay = rearrange(decay, "t -> 1 t")

    loss = _multi_metric_loss(pred, targ, **kwargs)

    return (loss * decay).mean() / dt


@register_loss("field_rec")
def field_rec_loss(
    pred: torch.Tensor,
    targ: torch.Tensor,
    dt: float = 1.0,
    estimate: Literal["gradient", "robust"] = "robust",
    **kwargs,
) -> torch.Tensor:
    """Flow Field reconstruction loss.

    Args:
        pred: Predicted tensor of shape (*any, seq_len, inp_dim).
        targ: Target tensor of shape (*any, seq_len, inp_dim).
        discount: Discount factor for the exponential decay.
        metric: Metric to use for the loss computation, either "mse" or "ratio".
        eps: Small value to avoid division by zero.

    Returns:
        loss: Dynamic reconstruction loss tensor.
    """
    match estimate:
        case "gradient":
            # Estimate the derivative from the target trajectory using finite differences.
            targ, *_ = torch.gradient(targ, spacing=(dt,), dim=-2)
        case "robust":
            targ = rearrange(targ, "... t c -> (...) c t")
            targ = robust_gradient(targ, dt)
            targ = rearrange(targ, "b c t -> b t c")

    return traj_rec_loss(pred, targ, dt=dt, **kwargs)


@register_loss("consistency")
def consistency_loss(
    y_t: torch.Tensor,
    f_z: torch.Tensor,
    encoder: torch.nn.Module,
    dt: float = 1.0,
    detach: bool = False,
    **kwargs,
) -> torch.Tensor:
    """
    Compute the consistency loss between the two ways of computing
    dz/dt, i.e. directly via f(z) and using the definition of latent
    dz/dt = d (h(x)) / dt = J_h (x) dx/dt. We then compute the loss as:
        L = || f(z) - J_h (x) dx/dt ||^2
    Args:
        y_t: Observation tensor of shape (*batch_size, seq_len, inp_dim).
        f_z: Time derivative of the latent representation, shape (*batch_size, seq_len, lat_dim).
        encoder: Neural network encoder model h(y) -> z.
        metric: Metric to use for the loss computation, either "mse" or "ratio".
        encoder: Neural network encoder model h(y) -> z.
        eps: Small value to avoid division by zero in ratio metric.
        dt: Time step size for numerical differentiation.
    """
    dy_dt, *_ = torch.gradient(y_t, spacing=(dt,), dim=-2)

    h = functional(encoder)

    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        dz_dt = jvp(h, (y_t,), (dy_dt,))[1]

    dz_dt, f_z = _check_input(dz_dt, f_z, detach=detach)
    loss = _multi_metric_loss(dz_dt, f_z, **kwargs)
    return loss.mean()


@torch.jit.script
def sparsity(
    data: torch.Tensor,
    norm: int | float = 1.0,
    metric: str = "logsum",
    weight: torch.Tensor | None = None,
    reduction: str = "mean",
    atol: float = 0.0,
    eps: float = 1e-8,
    tau: float = 1e-3,
) -> torch.Tensor:
    """Compute a sparsity measure on the input tensor.
    Args:
        data: Input tensor of shape (*b, n, d) where the batch
            dimension could be omitted and the axes are assumed
            to have the following semantics:
                *b: optional batch dimensions
                n: number of samples (e.g. number of basis functions)
                d: number of dimensions (e.g. system dimension)
        norm: Norm to use for 'lp' metric.
        metric: Kind of sparsity measure. One of 'logsum', 'hoyer', 'lp'.
        weight: Optional weights for the data, used for
            iterative-reweighting style losses (e.g. IR-L1).
        reduce: Reduction over the batch dimension. One of:
            'mean', 'sum' or 'none'.
        eps: Small epsilon for numerical stability.
        tau: Temperature for the 'logsum' sparsity.

    Returns:
        Sparsity measure as a scalar tensor.
    """
    batched = True
    if data.dim() < 3:
        # Add a fake batch dimension
        data = data.unsqueeze(0)
        batched = False

    data = data.clone()

    # Zero-out below atol values
    data[data.abs() < atol] = 0.0

    # Data weighting for IRL1-style losses
    if weight is not None:
        data = data.abs() * weight

    if metric == "logsum":
        loss = torch.log1p(data.abs() / tau).sum(dim=1)  # shape (*b, d)
        loss = loss.mean(dim=1)  # shape (*b,)
    elif metric == "lp":
        # NOTE: We compute the norm along the 'sample' dimension,
        # and then average across the 'dimension' axis.
        loss = torch.linalg.vector_norm(data, ord=norm, dim=1)  # shape (*b, d)
        loss = loss.mean(dim=1)  # shape (*b,)
    elif metric == "hoyer":
        # return ((x.abs().sum(dim=1) ** 2) / (x.pow(2.0).sum(dim=1) + eps)).mean()
        # x: (n, d). Hoyer per column, average across columns.
        # NOTE: We compute the Hoyer sparsity per-dimension
        # i.e. if we interpret the input as a (batch) of coefficient
        # matrices, we compute the sparsity for-each-system dimension,
        # meaning for the equations for dx/dt, dy/dt, dz/dt, ...
        # separately and then we average across dimensions.
        l1 = data.abs().sum(dim=1)  # shape (*b, d)
        l2 = torch.sqrt((data * data).sum(dim=1) + eps)  # shape (*b, d)
        loss = (l1 / l2).mean(dim=1)  # shape (*b,)
    else:
        raise ValueError(f"Unknown sparsity kind: {metric}")

    # Reduction over batch dimension
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    elif reduction == "none":
        return loss if batched else loss.squeeze(0)
    else:
        raise ValueError(f"Unknown reduction method: {reduction}")


@torch.jit.script
@register_loss("infonce")
def infonce(
    pos_dist: torch.Tensor, neg_dist: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """InfoNCE Loss function.

    Args:
        pos_dist: Positive distance tensor of shape (num_examples, 1).
        neg_dist: Negative distance tensor of shape (num_examples, num_negatives).
    Returns:
        Tuple of (total_loss, positive_loss, negative_loss)
    """
    with torch.no_grad():
        c, _ = neg_dist.max(dim=1, keepdim=True)
    c = c.detach()

    pos_dist = pos_dist - c
    neg_dist = neg_dist - c
    align = (-pos_dist).mean()
    uniform = torch.logsumexp(neg_dist, dim=1).mean()

    c_mean = c.mean()
    align_corrected = align - c_mean
    uniform_corrected = uniform + c_mean

    return (align + uniform), align_corrected, uniform_corrected


@torch.jit.script
@register_loss("full_infonce")
def infonce_full_denominator(
    pos_dist: torch.Tensor,
    neg_dist: torch.Tensor,
    clamp: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full InfoNCE Loss with both positive and negative samples in the denominator.
    This version is more stable when positive and negative samples have similar distances.

    Args:
        pos_dist: Positive distance tensor of shape (num_examples, 1).
        neg_dist: Negative distance tensor of shape (num_examples, num_negatives).
        clamp: If > 0, clamp the distances to [-clamp, clamp] for numerical stability.

    Returns:
        Tuple of (total_loss, positive_loss, negative_loss)
    """
    all_neg_masked = torch.isneginf(neg_dist).all(dim=1, keepdim=True)  # (n, 1)
    neg_safe = torch.where(all_neg_masked, torch.zeros_like(neg_dist), neg_dist)

    with torch.no_grad():
        offset = torch.maximum(
            pos_dist,
            neg_safe.max(dim=1, keepdim=True).values,
        )
    offset = offset.detach()

    pos = pos_dist - offset
    neg = neg_safe - offset

    if clamp > 0:
        pos = pos.clamp(-clamp, clamp)
        neg = neg.clamp(-clamp, clamp)

    num = -pos  # (n, 1)
    den = torch.logsumexp(torch.cat([pos, neg], dim=1), dim=1, keepdim=True)  # (n, 1)

    num = torch.where(all_neg_masked, torch.zeros_like(num), num)
    den = torch.where(all_neg_masked, torch.zeros_like(den), den)

    num = num.mean()
    den = den.mean()

    mean = offset.mean()
    return num + den, num - mean, den + mean


@torch.jit.script
@register_loss("robust_infonce")
def robust_infonce(
    pos_dist: torch.Tensor, neg_dist: torch.Tensor, q: float = 0.5, lam: float = 0.01
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Robust InfoNCE Loss (RINCE).
    This extension of the InfoNCE is based on the paper:
    "Robust Contrastive Learning Against Noisy Views",
    https://arxiv.org/2201.04309

    Args:
        pos_dist: Positive distance tensor of shape (num_examples, 1).
        neg_dist: Negative distance tensor of shape (num_examples, num_examples).
        q: Robustness parameter in (0, 1]. 0 = InfoNCE, 1 = max-margin.
        lam: Margin parameter for the negative samples.
    """
    assert 0.0 < q <= 1.0, "q must be in (0, 1]"
    assert lam > 0.0, "lambda must be positive"

    # Work in float32 for numerical stability
    pos_dist = pos_dist.to(torch.float32)
    neg_dist = neg_dist.to(torch.float32)

    log_pos = pos_dist  # (n, 1)

    # `neg_dist` may contain rows that are entirely `-inf` after false-negative
    # masking upstream (`fn_margin` path in `DYSCO.contrastive_loss`). While the
    # forward value `logsumexp(-inf, ..., -inf) = -inf` is acceptable, autograd
    # through `logsumexp` on an all-`-inf` row can produce NaN gradients
    # (softmax-like 0/0 normalization). We avoid that by routing such rows around
    # `logsumexp` and assigning `-inf` with zero gradient.
    all_neg_masked = torch.isneginf(neg_dist).all(dim=1, keepdim=True)  # (n, 1)
    neg_safe = torch.where(all_neg_masked, torch.zeros_like(neg_dist), neg_dist)
    log_neg = torch.logsumexp(neg_safe, dim=1, keepdim=True)
    log_neg = torch.where(
        all_neg_masked,
        torch.full_like(log_neg, float("-inf")),
        log_neg,
    )  # (n, 1)

    # Keep column shape `(n, 1)` to avoid unintended NxN broadcasting against log_pos.
    log_sum = torch.logaddexp(log_pos, log_neg) + log(lam)

    # Clamp to avoid overflow in exp
    MAX_LOG = 70.0
    s_pos = (q * log_pos).clamp_max(MAX_LOG)
    s_neg = (q * log_sum).clamp_max(MAX_LOG)

    q_inv = 1.0 / q
    pos_term = q_inv * (s_pos).exp().neg().mean()
    neg_term = q_inv * (s_neg).exp().mean()

    return pos_term + neg_term, pos_term, neg_term


@torch.jit.script
@register_loss("asymmetric_robust_infonce")
def asymmetric_robust_infonce(
    pos_dist: torch.Tensor, neg_dist: torch.Tensor, q: float = 0.5, lam: float = 0.01
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric robust contrastive loss.

    This hybrid keeps an InfoNCE-style positive alignment term (non-vanishing
    gradient w.r.t. the positive logit/similarity) while replacing the
    denominator term with a RINCE-style robust q-power term.

    In log-space with:
      log_pos = pos_dist
      log_neg = logsumexp(neg_dist)
      log_sum = log(pos + neg) = logaddexp(log_pos, log_neg)

    we compute:
      align    = -log_pos
      uniform  = (lam * exp(log_sum))^q / q

    Returns:
        Tuple of (total_loss, alignment_term, robust_denominator_term)
    """
    assert 0.0 < q <= 1.0, "q must be in (0, 1]"
    assert lam > 0.0, "lambda must be positive"

    pos_dist = pos_dist.to(torch.float32)
    neg_dist = neg_dist.to(torch.float32)

    log_pos = pos_dist  # (n, 1)

    # Same all-masked-row handling as robust_infonce to avoid NaN backward
    # through logsumexp when every negative in a row is masked.
    all_neg_masked = torch.isneginf(neg_dist).all(dim=1, keepdim=True)  # (n, 1)
    neg_safe = torch.where(all_neg_masked, torch.zeros_like(neg_dist), neg_dist)
    log_neg = torch.logsumexp(neg_safe, dim=1, keepdim=True)
    log_neg = torch.where(
        all_neg_masked,
        torch.full_like(log_neg, float("-inf")),
        log_neg,
    )  # (n, 1)

    log_sum = torch.logaddexp(log_pos, log_neg) + log(lam)  # (n, 1)

    # Numeric overflow guard for exp; this only protects the loss internals,
    # not upstream similarity overflows.
    MAX_LOG = 70.0
    s_den = (q * log_sum).clamp_max(MAX_LOG)

    align_term = (-log_pos).mean()
    robust_den_term = (s_den).exp().mean() / q

    return align_term + robust_den_term, align_term, robust_den_term


@torch.jit.script
def energy_mmd(
    data: torch.Tensor,
    targ: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """
    Compute the Energy Distance Maximum-Mean Discrepancy.

    Energy MMD is based on the energy distance between distributions:
    MMD²(P,Q) = 2E[||X-Y||_β] - E[||X-X'||_β] - E[||Y-Y'||_β]
    where X~P, Y~Q, and ||·||_β is the β-norm (typically β=1 for energy distance).

    Args:
                    data: Reference tensor of shape (num_examples, n_dim).
                    targ: Target tensor of shape (num_examples, n_dim).
                    beta: The β-norm to use (default is 1.0, which is L1 norm).

    Returns:
                    Energy MMD scalar value.
    """
    n, m = data.shape[0], targ.shape[0]

    # Compute pairwise distances
    if beta == 1.0:
        # L1 norm - more efficient
        XX_dist = torch.cdist(data, data, p=1.0)
        XY_dist = torch.cdist(data, targ, p=1.0)
        YY_dist = torch.cdist(targ, targ, p=1.0)
    elif beta == 2.0:
        # L2 norm - most common
        XX_dist = torch.cdist(data, data, p=2.0)
        XY_dist = torch.cdist(data, targ, p=2.0)
        YY_dist = torch.cdist(targ, targ, p=2.0)
    else:
        # General Lp norm
        XX_dist = torch.cdist(data, data, p=beta)
        XY_dist = torch.cdist(data, targ, p=beta)
        YY_dist = torch.cdist(targ, targ, p=beta)

    # Energy MMD² = 2E[||X-Y||_β] - E[||X-X'||_β] - E[||Y-Y'||_β]
    # For unbiased estimator, exclude diagonal terms
    if n > 1:
        XX = (XX_dist.sum() - XX_dist.diagonal().sum()) / (n * (n - 1))
    else:
        XX = torch.tensor(0.0, device=data.device)

    if m > 1:
        YY = (YY_dist.sum() - YY_dist.diagonal().sum()) / (m * (m - 1))
    else:
        YY = torch.tensor(0.0, device=targ.device)

    XY = XY_dist.mean()

    return 2.0 * XY - XX - YY


@torch.jit.script
def rbf_kernel(
    X: torch.Tensor,
    Y: torch.Tensor,
    n_kernels: int = 5,
    mul_factor: float = 2.0,
    bandwidth: float = -1.0,
) -> torch.Tensor:
    """
    Compute RBF kernel matrix between X and Y with multiple bandwidths.

    Args:
            X: Tensor of shape (n, d)
            Y: Tensor of shape (m, d)
            n_kernels: Number of kernels with different bandwidths
            mul_factor: Multiplicative factor between bandwidths
            bandwidth: Fixed bandwidth (-1.0 means auto-compute)

    Returns:
            Kernel matrix of shape (n, m)
    """
    # Compute squared L2 distances
    L2_distances_sq = torch.cdist(X, Y) ** 2

    # Auto-compute bandwidth using median heuristic if not provided
    if bandwidth < 0.0:
        Z = torch.cat([X, Y], dim=0)
        joint_distances = torch.cdist(Z, Z)
        bandwidth = torch.median(joint_distances[joint_distances > 0])  # type: ignore

    # Create bandwidth multipliers: [mul_factor^(-k//2), ..., mul_factor^(k//2)]
    multipliers = mul_factor ** (
        torch.arange(n_kernels, device=X.device, dtype=X.dtype) - n_kernels // 2
    )

    # Compute kernel for each bandwidth and sum
    kernel_sum = torch.zeros_like(L2_distances_sq)
    for i in range(n_kernels):
        kernel_sum += torch.exp(
            -L2_distances_sq / (2 * (bandwidth * multipliers[i]) ** 2)
        )

    return kernel_sum


@torch.jit.script
def mmd_loss(
    X: torch.Tensor,
    Y: torch.Tensor,
    n_kernels: int = 5,
    mul_factor: float = 2.0,
    bandwidth: float = -1.0,
) -> torch.Tensor:
    """
    Compute Maximum Mean Discrepancy (MMD) loss between two distributions.

    MMD²(P,Q) = E[k(X,X')] - 2E[k(X,Y)] + E[k(Y,Y')]

    Args:
                    X: Samples from first distribution, shape (n, d)
                    Y: Samples from second distribution, shape (m, d)
                    n_kernels: Number of RBF kernels with different bandwidths
                    mul_factor: Multiplicative factor between bandwidths
                    bandwidth: Fixed bandwidth (-1.0 means auto-compute)

    Returns:
                    MMD loss (scalar)
    """

    # Auto-compute bandwidth if needed
    if bandwidth < 0.0:
        # Combine datasets to compute bandwidth on joint data
        Z = torch.cat([X, Y], dim=0)
        joint_distances = torch.cdist(Z, Z)
        bandwidth = torch.median(joint_distances[joint_distances > 0]).item()

    # Compute kernel matrices
    K_XX = rbf_kernel(X, X, n_kernels, mul_factor, bandwidth)
    K_XY = rbf_kernel(X, Y, n_kernels, mul_factor, bandwidth)
    K_YY = rbf_kernel(Y, Y, n_kernels, mul_factor, bandwidth)

    # MMD² = E[K(X,X')] - 2E[K(X,Y)] + E[K(Y,Y')]
    # For unbiased estimator, exclude diagonal terms in K_XX and K_YY
    n, m = X.shape[0], Y.shape[0]

    if n > 1:
        XX = (K_XX.sum() - K_XX.diagonal().sum()) / (n * (n - 1))
    else:
        XX = torch.tensor(0.0, device=X.device)

    if m > 1:
        YY = (K_YY.sum() - K_YY.diagonal().sum()) / (m * (m - 1))
    else:
        YY = torch.tensor(0.0, device=Y.device)

    XY = K_XY.mean()

    return XX - 2.0 * XY + YY


def total_correlation(z: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Estimates Total Correlation of a batch of latent vectors z
    assuming z is drawn from a Gaussian distribution whose parameters
    are estimated from the batch.
    TC(z) = KL(q(z) || Π_i q(z_i))
    = E_q(z) [log q(z) - Σ_i log q(z_i)]
    ≈ (1/N) Σ_n [log q(z_n) - Σ_i log q(z_ni)] (Monte Carlo estimate)
    Here, q(z) is a multivariate Gaussian fit to the batch z.
    q(z_i) are univariate Gaussians fit to each dimension z_i across the batch.

    Args:
        z (torch.Tensor): Latent vectors, shape (batch_size, latent_dim).
        eps (float): Small epsilon for numerical stability in covariance.

    Returns:
        torch.Tensor: Scalar TC estimate.
    """
    if z.ndim != 2:
        raise ValueError("Input z must be 2D (batch_size, latent_dim)")
    if z.shape[0] < 2:  # Need at least 2 samples for covariance
        return torch.tensor(0.0, device=z.device)

    b, c = z.shape

    # Estimate parameters for the joint Gaussian q(z)
    mu_joint = z.mean(dim=0)

    # Covariance matrix calculation needs z to be (latent_dim, batch_size)
    # Add eps * I to ensure positive definiteness
    cov_joint = torch.cov(z.T) + eps * torch.eye(c, device=z.device)

    # Create the joint Gaussian distribution
    q_z_joint = dist.MultivariateNormal(mu_joint, covariance_matrix=cov_joint)

    # try:
    # 	q_z_joint = dist.MultivariateNormal(mu_joint, covariance_matrix=cov_joint)
    # except ValueError as e:  # Could still fail if cov_joint is problematic
    # 	warnings.warn(f'Error creating MultivariateNormal: {e}. Using diagonal approx.')
    # 	cov_joint = torch.diag(torch.diag(cov_joint.abs()) + eps)  # ensure positive diag
    # 	q_z_joint = dist.MultivariateNormal(mu_joint, covariance_matrix=cov_joint)

    # Calculate log_prob of each sample under the joint distribution
    log_q_z = q_z_joint.log_prob(z)  # (batch_size,)

    # Estimate parameters for marginal Gaussians Π_i q(z_i)
    mu_marginals = z.mean(dim=0)  # (latent_dim,)
    std_marginals = z.std(dim=0, unbiased=False) + eps  # (latent_dim,)

    sum_log_q_zi = torch.zeros_like(log_q_z)  # (batch_size,)
    for i in range(c):
        q_zi_marginal = dist.Normal(mu_marginals[i], std_marginals[i])
        sum_log_q_zi += q_zi_marginal.log_prob(z[:, i])

    # TC is E_q(z) [log q(z) - Σ_i log q(z_i)]
    # We approximate this with the sample mean
    tc_estimate = (log_q_z - sum_log_q_zi).mean()

    return tc_estimate


@torch.jit.script
def lasso_loss(
    data: torch.Tensor, dim: int | None = 0, eps: float = 1e-8
) -> torch.Tensor:
    """Compute the sparsity loss of the basis coefficients.
    This is the L1 norm of the coefficients, which encourages sparsity.

    Args:
        data (torch.Tensor): The coefficients tensor of shape (*any, d).
        dim (int, optional): The dimension along which to normalize the data.
            If None, no normalization is applied.

    Returns:
        torch.Tensor: The computed L1 loss.
    """
    if dim is not None:
        data = data / (data.norm(p=2.0, dim=dim, keepdim=True) + eps)
    return torch.abs(data).mean()


@torch.jit.script
def group_lasso_loss(
    data: torch.Tensor, dim: int | None = None, eps: float = 1e-8
) -> torch.Tensor:
    """
    Group-wise L2-then-L1 (group-LASSO) sparsity penalty.

    Args:
        data (torch.Tensor): The coefficients tensor of shape (group, d).
        eps (float): Small value to avoid division by zero in normalization.
    Returns:
        torch.Tensor: The computed group L2 loss.
    """
    if dim is not None:
        data = data / (data.norm(p=2.0, dim=dim, keepdim=True) + eps)
    row_norm = torch.sqrt((data**2).sum(dim=-1))  # (group,)
    return row_norm.mean()


@torch.jit.script
def sparse_group_lasso_loss(
    data: torch.Tensor, alpha: float = 0.5, dim: int | None = None, eps: float = 1e-8
) -> torch.Tensor:
    """
    Sparse group-wise L2-then-L1 (sparse group-LASSO) sparsity penalty.
    We penalize a given term in all dimensions (e.g. the
    x_1 * x_2 term in a polynomial basis for all dimensions).
    """
    assert 0 <= alpha <= 1, "Alpha must be in [0, 1]"

    return alpha * lasso_loss(data, dim, eps) + (1 - alpha) * group_lasso_loss(
        data, dim, eps
    )
