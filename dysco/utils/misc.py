import importlib
import io
import os
import re
import subprocess
from collections.abc import Iterable
from functools import partial
from math import ceil
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Tuple

import torch
import torch.nn as nn
from einops import rearrange
from PIL import Image
from tensorboard.backend.event_processing import event_accumulator
from torch.func import functional_call
from torch.nn.functional import conv1d, pad
from torch.utils.data import get_worker_info
from tqdm import tqdm

# central mapping of canonical string → dtype
_DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float64": torch.float64,
    "double": torch.float64,
    "int64": torch.int64,
    "long": torch.int64,
    "int32": torch.int32,
    "int": torch.int32,
    "int16": torch.int16,
    "short": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


# Recursive dictionary update. Taken from:
# https://github.com/pydantic/pydantic/blob/fd2991fe6a73819b48c906e3c3274e8e47d0f761/pydantic/utils.py#L200
def deep_update(
    mapping: Dict[Any, Any], *updating_mappings: Dict[Any, Any]
) -> Dict[Any, Any]:
    updated_mapping = mapping.copy()
    for updating_mapping in updating_mappings:
        for k, v in updating_mapping.items():
            if (
                k in updated_mapping
                and isinstance(updated_mapping[k], dict)
                and isinstance(v, dict)
            ):
                updated_mapping[k] = deep_update(updated_mapping[k], v)
            else:
                updated_mapping[k] = v
    return updated_mapping


def parse_dtype(x: str | torch.dtype) -> torch.dtype:
    """
    Normalize config / CLI strings into a torch.dtype.
    """
    if isinstance(x, torch.dtype):
        return x

    if not isinstance(x, str):
        raise TypeError(f"Expected str or torch.dtype, got {type(x)}")

    key = x.strip().lower().replace(" ", "").replace("_", "")

    # 1. Try our explicit map (supports synonyms, etc.)
    if key in _DTYPE_MAP:
        return _DTYPE_MAP[key]

    # 2. Fallback: torch.float32-style attribute names, if present
    try:
        candidate = getattr(torch, key)
        if isinstance(candidate, torch.dtype):
            return candidate
    except AttributeError:
        pass

    raise ValueError(f"Unknown dtype string: {x!r}")


class TimeoutError(Exception):
    """Custom exception for handling timeout errors."""

    pass


def alarm_handler(signum, frame):
    """Signal handler for timeout."""
    raise TimeoutError(
        "ODE integration timed out. Consider increasing the timeout value."
    )


def functional(module: nn.Module) -> Callable:
    """
    Convert a PyTorch module to a functional form that can be used with torch.func.

    Args:
        module (nn.Module): The PyTorch module to convert.

    Returns:
        Callable: A function that takes inputs and returns the module's output.
    """
    params = dict(module.named_parameters())
    buffers = dict(module.named_buffers())

    def f_module(x: torch.Tensor) -> torch.Tensor:
        # identical to module(x) but takes params explicitly
        return functional_call(module, params | buffers, (x,))

    return f_module


def resolve_function(path):
    module_name, func_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, func_name)


def parse_config(config: dict) -> dict:
    """
    Parse a configuration dictionary to resolve function paths and convert them to callable functions.

    Args:
        config (dict): Configuration dictionary with function paths.

    Returns:
        dict: Updated configuration with callable functions.
    """
    # Resolve function paths in the config
    if "train_loader" in config:
        if "worker_init_fn" in config["train_loader"]:
            # Resolve the worker_init_fn if it is a string path
            if isinstance(config["train_loader"]["worker_init_fn"], str):
                config["train_loader"]["worker_init_fn"] = resolve_function(
                    config["train_loader"]["worker_init_fn"]
                )
    if "val_loader" in config:
        if "worker_init_fn" in config["val_loader"]:
            # Resolve the worker_init_fn if it is a string path
            if isinstance(config["val_loader"]["worker_init_fn"], str):
                config["val_loader"]["worker_init_fn"] = resolve_function(
                    config["val_loader"]["worker_init_fn"]
                )
    return config


@torch.no_grad()
def ode(
    t: float,
    y: torch.Tensor,
    f_t: torch.Tensor,
    steps: torch.Tensor,
    rhs_f: Callable,
) -> torch.Tensor:
    idx = torch.searchsorted(steps, t).clip(max=len(steps) - 1) - 1
    f_1 = f_t[idx]
    f_2 = f_t[idx + 1]

    d = (t - steps[idx]) / (steps[idx + 1] - steps[idx])
    f = (1 - d) * f_1 + f_2 * d

    rhs = rhs_f(y)
    return rhs + f


def delay_embed(y: torch.Tensor, m: int) -> torch.Tensor:
    """Delay embedding of a time series.
    Args:
        y: Tensor of shape (*any, T) where B is batch size and T is time steps.
        m: Embedding dimension (number of delays).
    Returns:
        Tensor of shape (*any, T-m, m+1) where each row contains the original time series
    """
    return torch.stack(
        [y[..., i : -(m - i) if i < m else None] for i in range(m + 1)], -1
    )


def polar(
    mat: torch.Tensor, normalize: bool = False, left: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute the polar decomposition of a matrix.

    The polar decomposition factorizes a matrix A into A = U @ P (right polar)
    or A = P @ U (left polar), where U is orthogonal and P is symmetric
    positive semi-definite.

    Args:
        mat: Tensor of shape (d, d) where d is the dimension of the matrix.
        normalize: If True, normalize the symmetric part to have determinant 1.
        left: If True, return left polar decomposition (A = P @ U).
              If False, return right polar decomposition (A = U @ P). Default: False.

    Returns:
        A tuple (U, P) where:
        - U is the orthogonal part
        - P is the symmetric positive semi-definite part
        - If left=False: mat = U @ P (right polar)
        - If left=True: mat = P @ U (left polar)
    """
    U, S, Vh = torch.linalg.svd(mat)
    u = U @ Vh  # Orthogonal part

    if left:
        # Left polar: A = P @ U, where P = U @ S @ U^T
        p = U @ S.diag().to(dtype=mat.dtype) @ U.T.conj()
    else:
        # Right polar: A = U @ P, where P = V @ S @ V^T
        p = Vh.T.conj() @ S.diag().to(dtype=mat.dtype) @ Vh

    if normalize:
        # Ensure the scaling part has determinant 1
        p = p / (torch.det(p).abs() ** (1 / p.size(0)))

    return u, p


def inv_softplus(x: torch.Tensor) -> torch.Tensor:
    """Compute the inverse softplus function."""
    return x + torch.log(-torch.expm1(-x))  # log(exp(x) - 1)


def robust_gradient(
    yt: torch.Tensor,
    dt: float,
    window_length: int = 7,
    polyorder: int = 3,
) -> torch.Tensor:
    """
    Estimate ∂y/∂t along the last axis using a Savitzky-Golay differentiator.

    Args:
        yt: (batch, channels, seq_len) signal tensor.
        dt: sampling interval (seconds).
        window_length: odd number of samples in the local fitting window.
        polyorder: polynomial degree used in the local least-squares fit.

    Returns:
        dy_dt: tensor with the same shape as y_t containing the robust derivative.
    """
    if yt.ndim != 3:
        raise ValueError(f"Expected a 3-D tensor, got shape {tuple(yt.shape)}.")
    if dt <= 0:
        raise ValueError("dt must be positive.")

    batch, channels, seq_len = yt.shape
    if seq_len < 3:
        return torch.zeros_like(yt)

    # Smallest odd window that can support the requested polynomial order.
    min_window = polyorder + 1 if (polyorder + 1) % 2 == 1 else polyorder + 2

    # Clamp to sequence length and keep the window odd.
    window_length = min(window_length, seq_len if seq_len % 2 == 1 else seq_len - 1)
    window_length = max(window_length, min_window)

    if window_length < min_window:
        # Not enough points for the SG fit – fall back to first-order finite differences.
        return torch.gradient(yt, spacing=dt, dim=-1, edge_order=1)[0]

    half_win = window_length // 2
    device = yt.device
    dtype = yt.dtype

    # Build Vandermonde design matrix for positions centered at zero.
    positions = torch.arange(
        -half_win, half_win + 1, dtype=torch.float64, device=device
    )
    exponents = torch.arange(0, polyorder + 1, dtype=torch.float64, device=device)
    design = positions.unsqueeze(1).pow(exponents)  # (window_length, polyorder + 1)

    # Pseudo-inverse projects samples onto polynomial coefficients; take the linear term.
    coeffs = torch.linalg.pinv(design)[1].to(dtype)  # derivative at the center (x=0)

    # Depth-wise convolution: one kernel per channel, shared across the batch.
    kernel = coeffs.view(1, 1, window_length).repeat(channels, 1, 1)
    padded = pad(yt, (half_win, half_win), mode="reflect")

    # Correct the padding values to avoid boundary artifacts
    padded[..., :half_win] = (
        2 * padded[..., half_win : half_win + 1] - padded[..., :half_win]
    )
    padded[..., -half_win:] = (
        2 * padded[..., -half_win - 1 : -half_win] - padded[..., -half_win:]
    )
    dy_dt = conv1d(padded, kernel, groups=channels) / dt
    return dy_dt


# Batch covariance computation since torch.cov does not support batching yet
def cov(data: torch.Tensor) -> torch.Tensor:
    """Compute the covariance matrix of a batch of point clouds.
    Args:
        data: (batch, num_samples, n_dim) tensor of point clouds,
        each with `num_samples` points in `n_dim` dimensions.
    Returns:
        bcov: (batch, n_dim, n_dim) tensor of covariance matrices for each point cloud.
    """
    b, n, d = data.shape

    mean = data.mean(dim=1, keepdim=True)
    diffs = data - mean
    fact1 = rearrange(diffs, "b n d -> (b n) d 1")
    fact2 = rearrange(diffs, "b n d -> (b n) 1 d")
    prods = (fact1 @ fact2).reshape(b, n, d, d)
    bcov = prods.sum(dim=1) / (n - 1)  # Unbiased estimate
    return bcov  # (b, d, d)


# Clever implemention of partial with support for Ellipsis as placeholder
# from: https://stackoverflow.com/questions/7811247/how-to-fill-specific-positional-arguments-with-partial-in-python
class bind(partial):
    """
    An improved version of partial which accepts Ellipsis (...) as a placeholder
    """

    def __call__(self, *args, **keywords):
        keywords = {**self.keywords, **keywords}
        iargs = iter(args)
        args = (next(iargs) if arg is ... else arg for arg in self.args)
        return self.func(*args, *iargs, **keywords)


# Custom Ridge solver
class _RidgeSolver(torch.autograd.Function):
    @staticmethod
    def forward(ctx, P, F, lam) -> torch.Tensor:
        # P: (*, n, f), F: (*, n, d), lam: (*, 1, 1) or scalar
        G = P.transpose(-2, -1) @ P  # (*, f, f)
        if lam is not None:
            G = G + lam * torch.eye(G.size(-1), device=G.device, dtype=G.dtype)
        # keep it symmetric
        G = 0.5 * (G + G.transpose(-2, -1))

        _id = torch.eye(G.size(-1), device=G.device, dtype=G.dtype)

        jitter = 1e-6
        for _ in range(5):  # try a few times
            try:
                chol = torch.linalg.cholesky(G + jitter * _id)
                break
            except torch._C._LinAlgError:
                jitter *= 10
        else:
            raise RuntimeError("Ridge solve failed to stabilise")

        rhs = P.transpose(-2, -1) @ F  # (*, f, d)
        C = torch.cholesky_solve(rhs, chol)  # solution
        ctx.save_for_backward(P, F, C, chol)
        return C

    @staticmethod
    def backward(ctx, grad_C):
        P, F, C, chol = ctx.saved_tensors
        tmp = torch.cholesky_solve(grad_C, chol)  # K · grad_C, K=(PᵀP+λI)⁻¹

        grad_F = P @ tmp  # (*, n, d)

        M = C @ tmp.transpose(-2, -1)  # (*, f, f)
        sym = M + M.transpose(-2, -1)

        grad_P = F @ tmp.transpose(-2, -1) - P @ sym  # (*, n, f)

        return grad_P, grad_F, None  # no grad for λ


ridge_solve = _RidgeSolver.apply


def superscriptify(text: str) -> str:
    """Convert ^N|**N patterns to superscript Unicode characters."""
    # Unicode superscript mapping
    superscript_map = {
        "0": "⁰",
        "1": "¹",
        "2": "²",
        "3": "³",
        "4": "⁴",
        "5": "⁵",
        "6": "⁶",
        "7": "⁷",
        "8": "⁸",
        "9": "⁹",
        "+": "⁺",
        "-": "⁻",
        "=": "⁼",
        "(": "⁽",
        ")": "⁾",
        # Add more mappings as needed
    }

    # Handle multi-character superscripts
    def replace_superscript(match: re.Match) -> str:
        chars: Iterable[str] = match.group(1)
        return "".join(superscript_map.get(char, char) for char in chars)

    return re.sub(r"\*\*([0-9\+\-\=\(\)]+)", replace_superscript, text)


def subscriptify(text: str) -> str:
    """Convert _N patterns to subscript Unicode characters."""
    # Unicode subscript mapping
    subscript_map = {
        "0": "₀",
        "1": "₁",
        "2": "₂",
        "3": "₃",
        "4": "₄",
        "5": "₅",
        "6": "₆",
        "7": "₇",
        "8": "₈",
        "9": "₉",
    }

    # Handle multi-digit subscripts
    def replace_subscript(match: re.Match) -> str:
        num: Iterable[str] = match.group(1)
        return "".join(subscript_map.get(digit, digit) for digit in num)

    return re.sub(r"_(\d+)", replace_subscript, text)


def prettify(text: str) -> str:
    """Convert _N and ^N|**N patterns to subscript and superscript Unicode characters."""
    text = subscriptify(text)
    text = superscriptify(text)

    text = text.replace("*", "")

    return text


def expand_as(
    out: torch.Tensor,
    repeat: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Expand a tensor to have at least b leading dimensions."""
    out = torch.as_tensor(out)
    out = torch.atleast_1d(out)
    out = out.to(dtype=dtype, device=device)

    if len(out) < repeat:
        out = out.repeat(repeat)
    return out


def bblock_diag(*blocks: torch.Tensor) -> torch.Tensor:
    """Construct a batch of block-diagonal matrices from input blocks.

    Args:
        *blocks: Tensors of shape (batch, n_i, m_i) representing the blocks.
    Returns:
        A tensor of shape (batch, sum(n_i), sum(m_i)) representing the block-diagonal matrices.
    """
    *b, _, _ = blocks[0].shape
    if b:
        return torch.vmap(torch.block_diag, in_dims=tuple(0 for _ in blocks),)(
            *blocks
        )  # (*batch, sum(n_i), sum(m_i))
    else:
        return torch.block_diag(*blocks)  # (sum(n_i), sum(m_i))


def _resolve_tb_event_path(
    event_path: str | None = None,
    root_path: str | None = None,
    system: str
    | Literal["van-der-pol", "lotka-volterra", "lorenz", "thomas"]
    | None = None,
    verbose: bool = False,
) -> str:
    """Resolve a TensorBoard event file path from either a run directory or a known system."""
    known_system = {
        "van-der-pol": "log/dysco-van-der-pol",
        "lotka-volterra": "log/dysco-lotka-volterra",
        "lorenz": "log/dysco-lorenz",
        "thomas": "log/dysco-thomas",
        # 'rossler': 'log/dysco-rossler',  # not available
    }

    assert (
        event_path is not None or system is not None
    ), "Either event_path or system must be provided."
    vprint = print if verbose else lambda *a, **k: None

    if system in known_system:
        event_path = known_system[system]
    assert event_path is not None, "event_path must be provided."

    event_path = os.path.join(root_path or "", event_path)

    if os.path.isdir(event_path):
        event_files = [
            os.path.join(dirpath, f)
            for dirpath, _, files in os.walk(event_path)
            for f in files
            if f.startswith("events.out.tfevents")
        ]
        if not event_files:
            raise ValueError(f"No event files found in directory: {event_path}")
        event_path = max(event_files, key=os.path.getmtime)

    vprint(f"Using event file: {event_path}")
    return event_path


def parse_tb(
    image_tag: str
    | Literal["coeff", "phase-train", "phase-val", "latent-train", "latent-val"],
    event_path: str | None = None,
    root_path: str | None = None,
    system: str
    | Literal["van-der-pol", "lotka-volterra", "lorenz", "thomas"]
    | None = None,
    verbose: bool = False,
) -> Tuple[List[Image.Image], str]:
    """
    Extracts all images for a given TensorBoard tag and saves them as PNGs.

    Args:
        event_path: Path to the TensorBoard event file.
        image_tag: The tag of the images to extract.
    Returns:
        A list of PIL Image objects corresponding to the extracted frames.
        The path to the event file used.
    Raises:
        ValueError: If the specified image_tag is not found in the event file.
        FileExistsError: If the output file already exists and overwrite is False.
    """
    known_tags = {
        "coeff": "Validation - Basis Coefficients",
        "phase-train": "Train - Phase Space Aligned",
        "phase-val": "Validation - Phase space Aligned",
        "latent-train": "Train - Latents Aligned",
        "latent-val": "Validation - Latents Aligned",
        "phase-train-raw": "Train - Phase Space Unaligned",
        "phase-val-raw": "Validation - Phase Space Unaligned",
        "latent-train-raw": "Train - Latents Unaligned",
        "latent-val-raw": "Validation - Latents Unaligned",
        "phase-manual": "Validation - Phase space Manual Aligned",
    }
    vprint = print if verbose else lambda *a, **k: None
    if image_tag in known_tags:
        # Replace tag with shorthand
        image_tag = known_tags[image_tag]
    event_path = _resolve_tb_event_path(
        event_path=event_path,
        root_path=root_path,
        system=system,
        verbose=verbose,
    )

    ea = event_accumulator.EventAccumulator(
        event_path,
        size_guidance={event_accumulator.IMAGES: 0},  # 0 => load all images
    )
    ea.Reload()

    image_tags = ea.Tags().get("images", [])
    if image_tag not in image_tags:
        raise ValueError(
            f"Tag '{image_tag}' not found in event file.\nAvailable image tags: {image_tags}"
        )

    images = ea.Images(image_tag)
    vprint(f"Found {len(images)} images for tag '{image_tag}'")

    # Convert images to PIL
    frames = []
    vprint("Converting images to PIL format...", end="")
    for idx, img_event in enumerate(images):
        img_bytes = img_event.encoded_image_string
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
        frames.append(pil_img)
    vprint(" Done.")

    return frames, event_path


def parse_tb_scalars(
    scalar_tags: str | Iterable[str] | None = None,
    event_path: str | None = None,
    root_path: str | None = None,
    system: str
    | Literal["van-der-pol", "lotka-volterra", "lorenz", "thomas"]
    | None = None,
    verbose: bool = False,
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], str]:
    """
    Extract scalar traces from a TensorBoard event file.

    Args:
        scalar_tags: Scalar tag or tags to extract. If None, all scalar tags are loaded.
        event_path: Path to the TensorBoard event file or run directory.
        root_path: Optional prefix joined to event_path.
        system: Optional shorthand for a known logging directory.
        verbose: If True, print progress information.

    Returns:
        A mapping ``tag -> {"step", "value", "wall_time"}``, where each entry is a 1-D tensor.
        The path to the event file used.

    Raises:
        ValueError: If no scalar tags are found, or if a requested tag is missing.
    """
    vprint = print if verbose else lambda *a, **k: None
    event_path = _resolve_tb_event_path(
        event_path=event_path,
        root_path=root_path,
        system=system,
        verbose=verbose,
    )

    ea = event_accumulator.EventAccumulator(
        event_path,
        size_guidance={event_accumulator.SCALARS: 0},  # 0 => load all scalar events
    )
    ea.Reload()

    available_tags = ea.Tags().get("scalars", [])
    if not available_tags:
        raise ValueError(f"No scalar tags found in event file: {event_path}")

    if scalar_tags is None:
        selected_tags = available_tags
    elif isinstance(scalar_tags, str):
        selected_tags = [scalar_tags]
    else:
        selected_tags = list(scalar_tags)

    missing_tags = [tag for tag in selected_tags if tag not in available_tags]
    if missing_tags:
        raise ValueError(
            "Requested scalar tag(s) not found in event file.\n"
            f"Missing: {missing_tags}\n"
            f"Available scalar tags: {available_tags}"
        )

    traces: Dict[str, Dict[str, torch.Tensor]] = {}
    for tag in selected_tags:
        scalar_events = ea.Scalars(tag)
        traces[tag] = {
            "step": torch.tensor(
                [event.step for event in scalar_events], dtype=torch.long
            ),
            "value": torch.tensor(
                [event.value for event in scalar_events], dtype=torch.float32
            ),
            "wall_time": torch.tensor(
                [event.wall_time for event in scalar_events], dtype=torch.float64
            ),
        }

    vprint(f"Loaded {len(traces)} scalar tag(s) from '{event_path}'")
    return traces, event_path


def save_frames(
    frames: List[Image.Image],
    save_mode: Literal["gif", "png"] = "png",
    out_dir: str | None = None,
    save_name: str | None = None,
    overwrite: bool = False,
    verbose: bool = False,
    **kwargs,
) -> None:
    """Save a list of PIL images as either an animated GIF or individual PNG files.

    Args:
        save_mode: 'gif' to save as animated GIF, 'png' to save individual PNGs.
        out_dir: Directory to save the extracted images. Defaults to current directory.
        save_name: Base name for the saved files. If None, uses the image_tag.
        overwrite: If True, overwrite existing files.
        **kwargs: Additional arguments passed to PIL.Image.save().
    """
    vprint = print if verbose else lambda *a, **k: None

    save_path = os.path.abspath(out_dir or ".")
    save_name = os.path.basename(save_name) if save_name else None
    os.makedirs(save_path, exist_ok=True)
    match save_mode:
        case "gif":
            # Store as animated GIF
            out_path = os.path.join(save_path, (save_name or "frames") + ".gif")
            if os.path.exists(out_path) and not overwrite:
                raise FileExistsError(
                    f"File '{out_path}' already exists. Pass overwrite=True if you want to overwrite."
                )
            vprint(
                f"Saving {len(frames)} frames as animated GIF to '{out_path}'...",
                end="",
            )
            frames[0].save(
                out_path,
                save_all=True,
                append_images=frames[1:],
                **kwargs,
            )
            vprint("Done")
        case "png":
            # Store as individual PNGs
            vprint(f"Saving {len(frames)} frames as individual PNGs to '{save_path}'")
            for idx, pil_img in enumerate(tqdm(frames, desc="Saving frames")):
                out_path = os.path.join(
                    save_path, (save_name or f"frame_{idx:04d}") + ".png"
                )
                if os.path.exists(out_path) and not overwrite:
                    raise FileExistsError(
                        f"File '{out_path}' already exists. Pass overwrite=True if you want to overwrite."
                    )
                pil_img.save(out_path)
            vprint(f"Saved frame to '{out_path}'")
        case _:
            raise ValueError(f"Invalid save_mode: {save_mode}")


def find_repo_root_from_package(package_name: str) -> Path:
    pkg = importlib.import_module(package_name)
    pkg_path = Path(pkg.__file__).resolve()  # type: ignore

    # Walk upwards until we find a .git directory
    for parent in [pkg_path.parent] + list(pkg_path.parents):
        if (parent / ".git").exists():
            return parent

    raise RuntimeError(
        f"Could not find .git root above package {package_name} at {pkg_path}"
    )


def get_git_commit_hash(repo_dir: str | Path | None = None) -> str:
    """
    Returns the full git commit hash for the repository containing repo_dir.
    If repo_dir is None, uses the current working directory.
    """
    repo_dir = Path(repo_dir or Path.cwd())

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def is_git_dirty(repo_dir: str | Path | None = None) -> bool:
    """
    Returns True if there are uncommitted changes.
    """
    repo_dir = Path(repo_dir or Path.cwd())

    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_dir),
            stderr=subprocess.STDOUT,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
    return len(status.strip()) > 0


def get_git_info(repo_dir: str | Path | None = None) -> Dict[str, str | bool]:
    return {"hash": get_git_commit_hash(repo_dir), "dirty": is_git_dirty(repo_dir)}


def worker_init_fn(worker_id: int) -> None:
    worker_info = get_worker_info()
    if worker_info is None:
        return
    dataset = worker_info.dataset

    start = dataset.start
    end = dataset.end
    assert start < end, "Start must be less than End"

    # split workload
    per_worker = int(ceil((end - start) / float(worker_info.num_workers)))
    worker_id = worker_info.id
    iter_start = start + worker_id * per_worker
    iter_end = min(iter_start + per_worker, end)

    dataset.start = iter_start
    dataset.end = iter_end
