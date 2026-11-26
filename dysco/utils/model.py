import math
from collections.abc import Sequence
from itertools import cycle, pairwise, permutations, product, zip_longest
from typing import Callable, Generator, List, Literal, Tuple
from warnings import warn

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from scipy.optimize import linear_sum_assignment
from torch.distributions import Dirichlet
from torch.nn.functional import pad

from dysco.utils.misc import bind


def build_mlp(
    dims: List[int],
    act_fn: str = "ReLU",
    dropout: float = 0,
    use_bias: bool = True,
    last_bias: bool | None = None,
    extend: Sequence[nn.Module] | None = None,
) -> nn.ModuleList:
    ActFn = getattr(nn, act_fn, None)

    net = []
    if len(dims) > 1:
        *dims, out_dim = dims
        for inp, out in pairwise(dims):
            net.append(nn.Linear(inp, out, bias=use_bias))
            if ActFn is not None:
                net.append(ActFn())
            if dropout > 0.0:
                net.append(nn.Dropout(dropout))
        net.append(nn.Linear(dims[-1], out_dim, bias=last_bias or use_bias))
    else:
        net.append(nn.Identity())
    if extend is not None:
        net.extend(extend)
    return nn.ModuleList(net)


def signed_permutations(
    c: int,
    device: torch.device | str = "cpu",
) -> Generator[torch.Tensor, None, None]:
    perms = permutations(range(c))
    signs = list(product([-1, 1], repeat=c))
    for perm in perms:
        for sign in signs:
            P = torch.zeros((c, c), device=device)
            for i in range(c):
                P[i, perm[i]] = sign[i]
            yield P


def _solve_permutation(
    refs: Sequence[torch.Tensor],
    embs: Sequence[torch.Tensor],
    method: Literal["corr", "enum"] = "corr",
    use_first: bool = False,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    aligned = []
    permutes = []

    for ref, emb in zip_longest(refs, embs, fillvalue=refs[0]):
        assert (
            ref.shape == emb.shape
        ), f"Reference and embedding must have the same shape. Got {ref.shape}, {emb.shape}"
        *b, c = ref.shape
        ref = rearrange(ref, "... c -> (...) c")
        emb = rearrange(emb, "... c -> (...) c")

        device = emb.device

        match method:
            case "enum":
                # Enumerate all permutations and pick the best one
                best = 1e10
                best_perm = torch.eye(c, device=device)
                for perm in signed_permutations(c):
                    perm = perm.to(device)
                    score = (ref - emb @ perm).abs().sum().item()
                    if score < best:  # type: ignore
                        best = score
                        best_perm = perm.clone()
                out = emb @ best_perm
                permutes.append(best_perm)
            case "corr":
                # Find the best permutation of the embedding to match the reference
                corr = torch.corrcoef(
                    torch.cat([ref, emb], dim=1).T,
                )[:c, c:]

                try:
                    # NOTE: We want to maximize the correlation, hence cost is negative
                    cost = -corr.abs().cpu().numpy()
                    row, perm = linear_sum_assignment(cost)
                except ValueError:
                    # This is raised when the cost matrix has invalid entries... probably due to
                    # to odeint integration failing upstream, we just return a trivial permutation
                    warn(
                        "Cost matrix has invalid entries, returning trivial permutation."
                    )
                    row = perm = np.arange(c)

                sign = torch.sign(corr[row, perm])

                out = emb[:, perm] * sign
                best_perm = torch.eye(c, device=device)[:, perm] * sign
                permutes.append(best_perm)
            case _:
                raise ValueError(
                    f"Unsupported permutation method: {method}. Supported methods are: corr, enum."
                )
        aligned.append(out.reshape(*b, c))
        if use_first:
            break
    if use_first:
        # Align the remining embeddings with the same permutation
        _, *refs = refs
        _, *embs = embs

        # Re-use the last computed permutation
        aligned.extend(
            emb[:, perm] * sign if best_perm is None else emb @ best_perm
            for emb in embs
        )
        best_perm = (
            (torch.eye(c, device=device)[:, perm] * sign)
            if best_perm is None
            else best_perm
        )
        permutes.extend([best_perm] * len(embs))
    return aligned, permutes


def _solve_affine(
    refs: Sequence[torch.Tensor],
    embs: Sequence[torch.Tensor],
    biases: List[bool],
    use_first: bool = False,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    aligned = []
    affines = []

    def _pad(emb: torch.Tensor, bias: bool) -> torch.Tensor:
        if bias:
            *n, d = emb.shape
            b = torch.ones(*n, 1, device=emb.device)
            emb = torch.cat([emb, b], dim=-1)
        return emb

    for ref, emb, bias in zip_longest(refs, embs, biases, fillvalue=refs[0]):
        assert (
            ref.shape == emb.shape
        ), f"Reference and embedding must have the same shape. Got {ref.shape}, {emb.shape}."
        emb = _pad(emb, bias)

        L = torch.linalg.lstsq(
            # NOTE: We seek a single linear map that works for all samples
            rearrange(emb, "... c -> (...) c"),
            rearrange(ref, "... c -> (...) c"),
            rcond=None,
        ).solution

        out = emb @ L
        aligned.append(out)
        affines.append(L)
        if use_first:
            break
    if use_first:
        # Align the remining embeddings with the same linear map
        m, n = L.shape
        _, *refs = refs
        _, *embs = embs
        _, *biases = biases

        # NOTE: We remove the bias row from L if bias was present but not requested for
        #       the current embedding. This ensures that vectors (derivative-like objects)
        #       do not transform with the bias term. However, it will trigger an error if
        #       the bias was not requested for the first embedding but is requested for
        #       the current one. We assume that the user knows what they are doing.
        has_bias = m != n
        aligned.extend(
            _pad(emb, bias) @ L[: m - (has_bias and not bias)]
            for emb, bias in zip(embs, biases)
        )
        affines.extend([L] * len(embs))

    return aligned, affines


@torch.no_grad()
def manual_align(
    refs: Sequence[torch.Tensor] | torch.Tensor,
    embs: Sequence[torch.Tensor] | torch.Tensor,
    bias: bool | Sequence[bool] = True,
    level: Literal["affine", "permutation"] = "affine",
    channel_last: bool = True,
    return_align: bool = False,
    **kwargs,
) -> Sequence[torch.Tensor] | Tuple[Sequence[torch.Tensor], List[torch.Tensor]]:
    """
    Aligns the given embeddings to the reference embedding.

    Args:
        refs: Reference embeddings to align to.
        embs: Embeddings to be aligned.
        bias: Whether to include a bias term in the alignment.
        level: The level of alignment to perform (affine or permutation).
        channel_last: Whether the input tensors are in channel-last format.

    NOTE: We only add the bias term if the provided embedding
    is a state - i.e. vectors (derivative-like objects) do not
    transform with the bias term
    """
    singleton = False
    if isinstance(refs, torch.Tensor):
        refs = [refs]
    if isinstance(embs, torch.Tensor):
        embs, singleton = [embs], True
    if isinstance(bias, bool):
        bias = [bias] * len(embs)

    if not channel_last:
        refs = [rearrange(ref, "... c t -> ... t c") for ref in refs]
        embs = [rearrange(emb, "... c t -> ... t c") for emb in embs]

    match level:
        case "permutation":
            aligned, mats = _solve_permutation(refs, embs, **kwargs)  # type: ignore
        case "affine":
            aligned, mats = _solve_affine(refs, embs, bias, **kwargs)  # type: ignore
        case _:
            raise ValueError(
                f"Unsupported alignment level: {level}. Supported levels are: affine, permutation"
            )

    if not channel_last:
        aligned = [rearrange(emb, "... t c -> ... c t") for emb in aligned]

    return (aligned, mats) if return_align else aligned


def _sym(A: torch.Tensor) -> torch.Tensor:
    return 0.5 * (A + A.transpose(-2, -1))


def _whiter(ref: torch.Tensor, ridge: float = 1e-12) -> torch.Tensor:
    """
    Return a matrix W that whitens the provided matrix ref.
    """
    lam, U = torch.linalg.eigh(_sym(ref))
    lam: torch.Tensor = lam.clamp_min(ridge)

    # Whitening such that W^T ref W = I
    W = U @ torch.diag(lam.rsqrt()) @ U.T
    return W


def _standardize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Ensure that the samples in x have zero mean and identity covariance.

    Args:
        x: (n, d) tensor of samples from some distribution in R^d
        eps: regularization parameter

    Returns:
        w: (n, d) tensor with sample mean ~0 and sample covariance ~Id
    """
    # center
    mean = x.mean(dim=0, keepdim=True)
    xc = x - mean

    n, d = x.shape
    # sample covariance (unbiased)
    cov = (xc.T @ xc) / (n - 1)

    # regularize (helps if n≈d or cov near-singular)
    cov = cov + eps * torch.eye(d, device=x.device, dtype=x.dtype)

    # Cholesky factorization: cov = L L^T, L lower-triangular
    L = torch.linalg.cholesky(cov)

    # Solve (L^T) Y^T = xc^T  =>  Y = xc @ (L^{-T})
    w = torch.linalg.solve(L.T, xc.T).T
    return w


def spectral_align(
    *modes,
    alpha: float | torch.Tensor,
    num_samples: int = 100,
    norm: Literal["trace", "fro", "none"] = "trace",
    whiten: bool = True,
) -> dict:
    """
    Computes alignment by leveraging the spectral decomposition
    of *covariant* modes, i.e. a mode M rotates via M' = R M R^T
    for a suitable orthogonal matrix R. The spectral decomposition
    can then identify the unknown rotational matrix R by writing
    M = U V U^T, then identifying R with the eigenvectors of M.

    Args:
        modes: The covariant modes to align.
        alpha: The mixing coefficients for the modes.
        num_samples: The number of samples to draw from the Dirichlet distribution.
        norm: The normalization method to use.

    Returns:
        result: dict with keys
            'gram': The combined Gram matrix.
            'mixs': The mixing coefficients used.
            'gaps': The minimal gap between eigenvalues.
            'vals': The eigenvalues of the combined Gram matrix.
            'vecs': The eigenvectors of the combined Gram matrix.
    """
    device, dtype = modes[0].device, modes[0].dtype

    if whiten:
        modes = [_whiten(mode, ref=modes[-1]) for mode in modes]

    gram = [_sym(mode @ mode.T) for mode in modes]
    gram = torch.stack(gram, dim=0)  # (num_modes, d, d)
    m, d, _ = gram.shape

    if isinstance(alpha, float):
        alpha = [alpha] * m

    alpha = torch.as_tensor(alpha, device=device, dtype=dtype)
    assert len(alpha) == m, f"Expected alpha of length {m}, got {len(alpha)}"

    alphas = Dirichlet(alpha).sample((num_samples,))  # (num_samples, m)

    match norm:
        case "trace":
            norm = torch.vmap(torch.trace)(gram)
            norm = norm.reshape(-1, 1, 1)
        case "fro":
            norm = torch.norm(gram, p="fro", dim=(1, 2), keepdim=True)
        case "none":
            norm = torch.ones((m, 1, 1), device=device, dtype=dtype)
    gram = gram / norm

    # Combine the different modes with dirichlet weights
    gram = _sym(torch.einsum("sm, mij -> sij", alphas, gram))  # (num_samples, d, d)
    eigenvals, eigenvecs = torch.linalg.eigh(
        gram
    )  # (num_samples, d), (num_samples, d, d)

    # Find minimal gap between eigenvalues
    min_gaps = eigenvals.diff(dim=1).min(dim=1).values  # (num_samples)
    # The best set is the one that maximizes the minimal gap
    best_set = torch.argmax(min_gaps).item()

    # Pick & return the best mode combination
    return {
        "gram": gram[best_set],
        "mixs": alphas[best_set],
        "gaps": min_gaps[best_set],
        "vals": eigenvals[best_set],
        "vecs": eigenvecs[best_set],
    }


# Ref: https://github.com/gabrieldernbach/approximate_joint_diagonalization/blob/master/jade/jade_gpu.py
def jade(
    *mats: torch.Tensor,
    max_iter: int = 100,
    thr: float = 1e-5,
    whiten: bool = True,
    ref_index: int = -1,
    ridge_reg: float = 1e-12,
    verbose: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    (Orthogonal) Joint Approximate Diagonalisation of a collection of
    (positive semi-definite) matrices.

    Args:
        M: A list of tensors of shape (d, d) representing the collection of matrices.
        max_iter: The maximum number of iterations to run the algorithm.
        thr: The convergence threshold for the off-diagonal error.
        verbose: Whether to print warning messages.

    Returns:
        A tuple containing:
            - The diagonalising rotation matrix
            - The whitening matrix (if whitening was applied)
            - The diagonalized matrices
    """

    def _get_rotation(M: torch.Tensor, block) -> torch.Tensor:
        """
        Compute the rotation matrix that reduces the off-diagonal
        elements of the selected sub-block of the collection of
        matrices M

        Args:
            M: A tensor of shape (n, d, d) representing the collection of matrices.
            block: The specific sub-block of the matrices to rotate.

        Returns:
            A tensor of shape (d, d) representing the rotated sub-block.
        """
        n, d, _ = M.shape

        # Get the start and end of the considered block
        p, *_ = block.min(dim=0)
        q, *_ = block.max(dim=0)

        matp = M[:, p, p] - M[:, q, q]
        matm = M[:, p, q] + M[:, q, p]
        ton = torch.sum(matp * matp, dim=0) - torch.sum(matm * matm, dim=0)
        toff = 2 * torch.sum(matp * matm, dim=0)
        theta = 0.5 * torch.atan2(toff, ton + torch.sqrt(ton * ton + toff * toff))
        c = torch.cos(theta)
        s = torch.sin(theta)

        # Build the rotation matrix
        R = torch.eye(d, device=M.device, dtype=M.dtype)

        R[p, p] = +c
        R[q, p] = +s
        R[p, q] = -s
        R[q, q] = +c

        return R

    def _roll(block: torch.Tensor) -> torch.Tensor:
        """
        Perform a circular roll of input tensor elements

        # NOTE: The 0-th element stays anchored so that by
        #       repeated rolling we can pair every element
        #       with every other element
        [a, b, c] -> [a, d, b]
        [d, e, f] -> [e, f, c]

        Args:
            old: torch.Tensor of shape (2, d)

        Returns:
            rolled: torch.Tensor of shape (2, d) with entries
                circularly shifted by one step

        """
        k = block.shape[1]
        if k <= 1:
            return block.clone()

        rolled = torch.zeros_like(block)

        # NOTE: We need to anchor the 0-th element, otherwise
        # odd-positions won't ever pair with even-positions
        rolled[0, 0] = block[0, 0]  # anchor
        rolled[0, 1] = block[1, 0]  # jump one-ahead
        rolled[0, 2:] = block[0, 1:-1]  # rest is roll
        rolled[1, -1] = block[0, -1]
        rolled[1, :-1] = block[1, 1:]

        return rolled

    # Compute
    ref = mats[ref_index]
    P = (
        _whiter(ref, ridge=ridge_reg)
        if whiten
        else torch.eye(ref.shape[0], device=ref.device, dtype=ref.dtype)
    )
    mats = [_sym(P.T @ mat @ P) for mat in mats]  # type: ignore

    M = torch.stack(mats)  # (n, d, d)

    n, d, _ = M.shape
    padded = False
    if d % 2 == 1:
        padded = True
        M = pad(M, (0, 1, 0, 1), mode="constant", value=0.0)
    n, d, _ = M.shape

    # Joint basis - init at identity
    W = torch.eye(d, device=M.device, dtype=M.dtype)
    block = torch.randperm(d).reshape(2, d // 2)

    off = torch.ones(d, device=M.device, dtype=M.dtype) - torch.eye(
        d, device=M.device, dtype=M.dtype
    )

    err = torch.norm(M * off, p="fro").item()
    n_iter = 0
    while err > thr and n_iter < max_iter:
        # Rotate the subblocks to erase off-diagonal terms
        R = _get_rotation(M, block)

        # Rotate the matrices
        M = R.T @ M @ R
        W = W @ R

        # Go through the next block pairing
        block = _roll(block)

        # Compute the off-diagonal error term
        err = torch.norm(M * off, p="fro").item()
        n_iter += 1

    if n_iter == max_iter and verbose:
        warn(f"JADE did not converge within {max_iter} iterations. Final error: {err}")

    # Remove the padding if introduced
    W = W[: d - padded, : d - padded]
    M = M[:, : d - padded, : d - padded]

    return W, P, M, err


def njad(
    *mats: torch.Tensor,
    a_tol: float = 1e-5,
    r_tol: float = 1e-8,
    max_iter: int = 1000,
    for_iter: int = 2,
    verbose: bool = False,
    angle_range: Tuple[float, float] = (-math.pi / 4, math.pi / 4),
    shear_range: Tuple[float, float] = (-1, 1),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Non-orthogonal Joint Approximate Diagonalisation of a collection of
    (positive semi-definite) matrices.

    Args:
        M: A list of tensors of shape (d, d) representing the collection of matrices.
        a_tol: The absolute convergence threshold for the off-diagonal error.
        r_tol: The relative convergence threshold for the off-diagonal error.
        max_iter: The maximum number of iterations to run the algorithm.
        for_iter: The number of inner iterations to run for each pair of indices.
        angle_range: The range of angles to search for the rotation parameter θ.
        shear_range: The range of values to search for the shear parameters α, β.
        verbose: Whether to print warning messages.

    Returns:
        W: (d, d) transformation so that D_i = Wᵀ M_i W are (approximately) diagonal
        Ds: list of transformed matrices
    """
    M = torch.stack(mats).clone()
    kw = {"device": M.device, "dtype": M.dtype}

    n, d, _ = M.shape

    # List of pair indices (p, q) with p < q for Jacobi sweeps
    pairs = [(p, q) for p in range(d - 1) for q in range(p + 1, d)]

    W = torch.eye(d, **kw)
    off = torch.ones(d, **kw) - torch.eye(d, **kw)

    vwarn = warn if verbose else lambda *a, **k: None

    def _jacobi(theta: float, alpha: float, beta: float) -> torch.Tensor:
        """Build the 2 x 2 Jacobi matrix given the rotation angle theta
        and the shear parameters alpha, beta."""
        c = math.cos(theta)
        s = math.sin(theta)

        rot = torch.tensor([[c, s], [-s, c]], **kw)
        u_shear = torch.tensor([[1, alpha], [0, 1]], **kw)
        l_shear = torch.tensor([[1, 0], [beta, 1]], **kw)
        return rot @ u_shear @ l_shear

    def _embedn(d: int, p: int, q: int, J: torch.Tensor) -> torch.Tensor:
        """Embed a 2 x 2 Jacobi matrix J into a d x d identity matrix
        at the (p, q) indices."""
        Jn = torch.eye(d, **kw)
        Jn[[p, p, q, q], [p, q, p, q]] = J.flatten()
        return Jn

    def _bisect(
        f: Callable,
        a: float,
        b: float,
        tol: float = 1e-5,
        max_iter: int = 64,
        ratio: float = (math.sqrt(5) - 1) / 2,
    ) -> float:
        """Minimize a scalar function f in the interval [a, b]"""
        c = b - ratio * (b - a)
        d = a + ratio * (b - a)
        fc, fd = f(c), f(d)
        it = 0
        while abs(b - a) > tol and it < max_iter:
            if fd < fc:
                a, c, fc = c, d, fd
                d = a + ratio * (b - a)
                fd = f(d)
            else:
                b, d, fd = d, c, fc
                c = b - ratio * (b - a)
                fc = f(c)
            it += 1
        x = (a + b) / 2
        return x

    def _eval(theta: float, alpha: float, beta: float, p: int, q: int) -> float:
        """Evaluate the off-diagonal error after applying the Jacobi matrix
        with parameters theta, alpha, beta to the current collection of matrices M."""
        J = _jacobi(theta, alpha, beta)
        J = _embedn(d, p, q, J)
        D = J.T @ M @ J
        err = torch.norm(D * off)
        return err

    a_err = torch.norm(M * off)
    for it, (p, q) in zip(range(max_iter * len(pairs)), cycle(pairs)):
        # Coordinate descent over θ, α, β with short inner loop
        theta, alpha, beta = 0.0, 0.0, 0.0

        f = bind(_eval, p=p, q=q)
        # f = bind(_eval_fast, p=p, q=q)

        for _ in range(for_iter):
            # Optimize θ
            theta = _bisect(bind(f, ..., alpha, beta), *angle_range)
            # Optimize α
            alpha = _bisect(bind(f, theta, ..., beta), *shear_range)
            # Optimize β
            beta = _bisect(bind(f, theta, alpha, ...), *shear_range)

        # Commit the best local update
        J = _jacobi(theta, alpha, beta)
        J = _embedn(d, p, q, J)
        M = J.T @ M @ J  # Update the matrices
        W = W @ J  # Update the global transformation

        if it % len(pairs) == 0:
            err = torch.norm(M * off)
            r_err = (a_err - err) / (a_err + 1e-16)
            a_err = err
        if a_err < a_tol or r_err < r_tol:
            break
    else:
        msg = f"Final absolute error: {a_err}. Final relative error: {r_err}"
        vwarn(f"NJAD did not converge within {max_iter} iterations. {msg}.")

    return W, M
