from abc import ABC
from copy import deepcopy
from functools import partial
from itertools import zip_longest
from typing import Dict, Iterable, Literal, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from einops import rearrange, reduce
from torch.func import functional_call, stack_module_state, vmap
from torch.nn.utils.parametrizations import orthogonal

from dysco.model.parametrisations import SPDCholesky, SPDEigen
from dysco.model.registry import register_layer
from dysco.utils.data import sample_perm, sample_spd
from dysco.utils.misc import polar

register_layer(("none", "id"))(nn.Identity)


class Norm(ABC, nn.Module):
    """
    Base class for normalization layers.
    """

    def __init__(self, inp_dim: int):
        super().__init__()

        self.inp_dim = inp_dim


@register_layer("global-norm")
class GlobalNorm(Norm):
    def __init__(self, inp_dim: int, eps: float = 1e-5, affine: bool = True):
        """
        A layer that normalizes its input across all dimensions.
        """
        super().__init__(inp_dim)
        self.eps = eps

        if affine:
            self.scale = nn.Parameter(torch.ones(1))
            self.shift = nn.Parameter(torch.zeros(1))
        else:
            self.scale = 1.0
            self.shift = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Input tensor of shape (*any)
        """
        mean = x.mean()
        std = x.std()
        return (x - mean) / (std + self.eps) * self.scale + self.shift


@register_layer("poisson-norm")
class PoissonNorm(Norm):
    """Variance-stabilizing transform for Poisson-distributed data.
    This layer applies:
    1. Optional smoothing (e.g. moving average) to reduce noise before transformation.
    2. Variance-stabilizing transform, either:
      a) Anscombe transform: y = 2 * sqrt(x + 3/8)
      b) Freeman-Tukey transform: y = sqrt(x) + sqrt(x + 1)
    3. z-scoring (zero mean, unit variance) across the feature dimension.
    """

    def __init__(
        self,
        inp_dim: int,
        transform: Literal["anscombe", "freeman-tukey", "none", "id"] = "anscombe",
        normalize: bool = True,
        smoothing: int | None = None,
    ):
        super().__init__(inp_dim)

        match transform:
            case "none" | "id":
                self.transform = lambda x: x
            case "anscombe":
                self.transform = lambda x: 2.0 * torch.sqrt(x + 3.0 / 8.0)
            case "freeman-tukey":
                self.transform = lambda x: torch.sqrt(x) + torch.sqrt(x + 1.0)
            case _:
                raise ValueError(f"Unknown transform: {transform}")

        # NOTE: We add a +1 to the kernel size to ensure that the output of this layer
        # has the appropriate sequence length after convolution. This is because the dataset
        # constructs windows of shape (seq_len + smoothing, lat_dim) to allow for smoothing
        # with a kernel of size (smoothing + 1).
        self.smooth = (
            nn.Conv1d(inp_dim, inp_dim, smoothing + 1, padding="valid")
            if smoothing is not None
            else lambda x: x
        )

        self.norm = nn.BatchNorm1d(inp_dim, affine=False) if normalize else lambda x: x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes the variance-stabilizing transform for Poisson-data
        with optional smoothing and z-scoring.

        Args:
            x: Input tensor of shape (batch, seq_len, inp_dim)
        Returns:
            Transformed tensor of the same shape as input.
        """
        x = rearrange(x, "b l c -> b c l")
        x = self.transform(x)
        x = self.smooth(x)
        x = self.norm(x)
        x = rearrange(x, "b c l -> b l c")

        return x


@register_layer(("gaussian-norm", "gauss-norm"))
class GaussianNorm(Norm):
    """Normalization layer for additive Gaussian-like observations.

    For homoscedastic Gaussian noise, no variance-stabilizing transform is needed,
    so the default path is:
    1. Optional pointwise transform (identity by default, `asinh` optional for heavier tails).
    2. Optional temporal smoothing via a moving average.
    3. z-scoring across channels with BatchNorm1d (affine-free).
    """

    def __init__(
        self,
        inp_dim: int,
        transform: Literal["none", "id", "identity", "asinh"] = "id",
        normalize: bool = True,
        smoothing: int | None = None,
    ):
        super().__init__(inp_dim)

        match transform:
            case "none" | "id" | "identity":
                self.transform = lambda x: x
            case "asinh":
                self.transform = torch.asinh
            case _:
                raise ValueError(f"Unknown transform: {transform}")

        # NOTE: As in PoissonNorm, the dataset provides windows of shape
        # (seq_len + smoothing, lat_dim) so a stride-1 kernel of size
        # (smoothing + 1) restores the requested sequence length.
        self.smooth = (
            nn.Conv1d(inp_dim, inp_dim, smoothing + 1, padding="valid")
            if smoothing is not None
            else lambda x: x
        )

        self.norm = nn.BatchNorm1d(inp_dim, affine=False) if normalize else lambda x: x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize Gaussian-like observations.

        Args:
            x: Input tensor of shape (batch, seq_len, inp_dim)
        Returns:
            Transformed tensor of shape (batch, seq_len, inp_dim)
        """
        x = rearrange(x, "b l c -> b c l")
        x = self.transform(x)
        x = self.smooth(x)
        x = self.norm(x)
        x = rearrange(x, "b c l -> b l c")

        return x


@register_layer("yeo-johnson-norm")
class AdaptiveYeoJohnsonNorm(Norm):
    """
    Adaptive normalization layer:
      y = YeoJohnson(x; lambda)
      z = (y - mean) / sqrt(var + eps)
      out = gamma * z + beta   (optional)

    - Learns per-channel lambda.
    - Tracks running mean/var like BatchNorm.
    - Numerically robust Yeo-Johnson using log1p/expm1.

    Input: (N, C) or (N, C, ...)
    """

    def __init__(
        self,
        inp_dim: int,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        # Lambda parameterization:
        lambda_init: float = 1.0,
        lambda_max_abs: float = 5.0,
        lambda_eps: float = 1e-4,
    ):
        super().__init__(inp_dim)
        if inp_dim <= 0:
            raise ValueError("inp_dim must be positive.")
        if not (0.0 < momentum <= 1.0):
            raise ValueError("momentum must be in (0, 1].")

        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.lambda_max_abs = lambda_max_abs
        self.lambda_eps = lambda_eps

        # Learnable raw lambda parameter (unconstrained); optionally bounded via tanh.
        lam0 = torch.full((inp_dim,), float(lambda_init))
        if lambda_max_abs is not None:
            # Inverse tanh scaling to initialize raw parameter so that tanh(raw)*max ~= init
            # Clamp to avoid inf atanh when init == max.
            init_scaled = (lam0 / float(lambda_max_abs)).clamp(-0.999, 0.999)
            raw = 0.5 * (torch.log1p(init_scaled) - torch.log1p(-init_scaled))  # atanh
            self.lambda_raw = nn.Parameter(raw)
        else:
            self.lambda_raw = nn.Parameter(lam0)

        if affine:
            self.weight = nn.Parameter(torch.ones(inp_dim))
            self.bias = nn.Parameter(torch.zeros(inp_dim))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        self.running_mean: nn.Buffer
        self.running_var: nn.Buffer
        if track_running_stats:
            self.register_buffer("running_mean", torch.zeros(inp_dim))
            self.register_buffer("running_var", torch.ones(inp_dim))

    def _lambda(self) -> torch.Tensor:
        if self.lambda_max_abs is None:
            return self.lambda_raw
        return torch.tanh(self.lambda_raw) * float(self.lambda_max_abs)

    @staticmethod
    def _safe_expm1_div(
        a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12
    ) -> torch.Tensor:
        """
        Computes expm1(a) / b with good behavior when b is small,
        assuming a = b * t (so expm1(b*t)/b is well-defined).
        We still guard b extremely close to 0 by using series ~ t.
        """
        t = a / (b + (b.abs() < eps).to(b.dtype) * eps)
        out = torch.expm1(a) / (b + (b.abs() < eps).to(b.dtype) * eps)
        # Replace where b ~ 0 with t
        return torch.where(b.abs() < eps, t, out)

    def yeo_johnson(self, x: torch.Tensor) -> torch.Tensor:
        """
        Numerically robust Yeo-Johnson transform.

        Args:
            x: Input tensor of shape (*batch, seq_len, inp_dim)
        Returns:
            Transformed tensor of the same shape as input.
        """
        lam = self._lambda().to(dtype=x.dtype, device=x.device)  # (inp_dim,)

        x_pos = x >= 0
        # * Positive branch: ((x+1)^lam - 1)/lam ; if lam==0 => log(x+1)
        log1p_pos = torch.log1p(torch.clamp_min(x, 0))  # only meaningful for x>=0
        a_pos = lam * log1p_pos  # lam * log(1+x)
        pos_main = self._safe_expm1_div(a_pos, lam)  # expm1(lam*log1p)/lam

        pos_alt = log1p_pos  # lam -> 0 limit

        # * Negative branch: -(((1-x)^(2-lam) - 1)/(2-lam)) ; if lam==2 => -log(1-x)
        # For x<0, (1 - x) = 1 + (-x) >= 1, safe for log1p(-x)
        log1p_neg = torch.log1p(
            torch.clamp_min(-x, 0)
        )  # log(1 + (-x)) = log(1-x) when x<=0
        k = 2.0 - lam
        a_neg = k * log1p_neg
        neg_main = -self._safe_expm1_div(a_neg, k)
        neg_alt = -log1p_neg  # lam -> 2 limit (k -> 0)

        # Use thresholds for near-singular cases
        pos = torch.where(lam.abs() < self.lambda_eps, pos_alt, pos_main)
        neg = torch.where((2.0 - lam).abs() < self.lambda_eps, neg_alt, neg_main)

        return torch.where(x_pos, pos, neg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (*batch, seq_len, inp_dim)

        Returns:
            Normalized tensor of the same shape as input.
        """
        y = self.yeo_johnson(x)

        mean = reduce(y, "... c -> c", "mean")
        var = reduce(y, "... c -> c", torch.var)
        if self.training:
            if self.track_running_stats:
                with torch.no_grad():
                    m = self.momentum
                    self.running_mean.mul_(1 - m).add_(m * mean)  # type: ignore
                    self.running_var.mul_(1 - m).add_(m * var)  # type: ignore
        else:
            if self.track_running_stats:
                mean = self.running_mean
                var = self.running_var

        z = (y - mean) / torch.sqrt(var + 1e-5)

        if self.affine:
            z = z * self.weight + self.bias

        return z  # (*batch, seq_len, inp_dim)


class Interpolate(nn.Module):
    def __init__(self, align_corners=None):
        """
        A layer that resizes its input to a preset size or to
        match another tensor’s spatial dims at forward time.
        """
        super().__init__()
        self.align_corners = align_corners

    def forward(
        self, x: torch.Tensor, size: Tuple[int, ...], scale_factor: float | None = None
    ) -> torch.Tensor:
        """
        size: tuple or list of ints (H_out, W_out[, D_out])
        scale_factor: float or tuple; up/down-sampling multiplier
        """

        b, c, *dims = x.shape
        num_dims = len(dims)
        if num_dims == 1:  # (B, C, L) - 1D data
            mode = "linear"
        elif num_dims == 2:  # (B, C, H, W) - 2D data
            mode = "bilinear"
        elif num_dims == 3:  # (B, C, D, H, W) - 3D data
            mode = "trilinear"
        else:
            raise ValueError(
                f"Unsupported input dimensionality: {num_dims}. Expected 1D, 2D or 3D."
            )

        return F.interpolate(
            x,
            size=size,
            scale_factor=scale_factor,
            mode=mode,
            align_corners=self.align_corners,
        )


class ConvNd(nn.Module):
    """
    Convolutional layer with optional causal padding.
    Supports 1D, 2D and 3D convolutions.
    Args:
        dim (int): Dimensionality of the convolution (1, 2 or 3).
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (int or Sequence[int]): Size of the convolution kernel.
                Int or tuple of length `dim`.
        stride (int or Sequence[int], optional): Stride of the convolution.
                Int or tuple of length `dim`. Default: 1.
        dilation (int or Sequence[int], optional): Spacing between kernel elements.
                Int or tuple of length `dim`. Default: 1.
        padding (int or Sequence[int], optional): Padding added to both sides of the input.
        causal (bool, optional): Whether to use causal convolutions. Default: True.
        bias (bool, optional): Whether to include bias. Default: True.
    """

    def __init__(
        self,
        dim: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        dilation: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 1,
        causal: bool = True,
        bias: bool = True,
        device: torch.device | None = None,
        padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",
    ):
        super().__init__()
        assert dim in (1, 2, 3), "dim must be 1, 2 or 3"

        # Normalize arguments to tuples
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size,) * dim
        if isinstance(stride, int):
            stride = (stride,) * dim
        if isinstance(dilation, int):
            dilation = (dilation,) * dim

        self.dim = dim
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation

        # Create the underlying convolution with *zero* padding
        Conv = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}[dim]
        self.conv = Conv(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0 if causal else padding,
            dilation=dilation,
            bias=bias,
            device=device,
            padding_mode=padding_mode,
        )

        # Precompute how much to pad on “left” (beginning) of each dimension
        # pad_amount[i] = dilation[i] * (kernel_size[i] - 1)
        self.pad_amounts = (
            [d * (k - 1) for k, d in zip(kernel_size, dilation)] if causal else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Build padding tuple for F.pad:
        # For dim=1: pad = (left, right)
        # For dim=2: pad = (left_w, right_w, left_h, right_h)
        # For dim=3: pad = (l_w, r_w, l_h, r_h, l_d, r_d)
        # We want to pad *only* on the “lower”/“left” side of each axis:
        if self.pad_amounts is None:
            # No causal padding, so no need to pad
            return self.conv(x)

        pads = []
        for pad in reversed(self.pad_amounts):
            # for each axis: (pad_left, pad_right)
            pads.extend([pad, 0])
        # F.pad expects pads for last dims first (hence reversed above)
        x = F.pad(x, pads)
        return self.conv(x)


class Skip(nn.Module):
    def __init__(self, *modules: nn.Module, causal: bool = False):
        """
        Skip connection module with.

        Args:
                modules (nn.Module): A sequence of nn.Module layers to be applied in the main path.
        """
        super().__init__()
        self.main = nn.Sequential(*modules)

        self.causal = causal
        self._initialized = False

        self.skip: nn.Module  # Will be initialized on the first forward pass

    def _initialize(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        """
        Initializes the skip branch projection and target shape based on the first
        pass of tensors.
        """
        # Store target spatial shape from main path output
        b, inp_c, *inp_dims = inp.shape
        b, out_c, *out_dims = out.shape

        layers = []

        # 1. Adjust channels of the identity if needed
        if inp_c != out_c:
            num_dims = len(inp_dims)
            layers.append(
                ConvNd(
                    num_dims,
                    inp_c,
                    out_c,
                    kernel_size=1,
                    bias=False,
                    causal=self.causal,
                    device=inp.device,
                )
            )

        # 2. Adjust spatial/temporal dimensions if needed
        if len(inp_dims) != len(out_dims):
            layers.append(Interpolate())

        # Initialize the projection layer
        self.skip = nn.Sequential(*layers)

        self._initialized = True

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        out = self.main(inp)

        if not self._initialized:
            # Initialize the skip branch projection and target shape
            self._initialize(inp, out)

        return out + self.skip(inp)


class Gauge(torch.nn.Module):
    """
    Ensemble-ready gauge transformation layer.
    """

    def __init__(
        self,
        dim: int,
        spd: bool = False,
        bias: bool = False,
        normalize: bool = False,
        spd_mode: Literal["eigen", "cholesky"] = "cholesky",
        init_mode: Literal["identity", "random"] = "identity",
        **kwargs,
    ) -> None:
        super().__init__()
        eye = torch.eye(dim)
        zero = torch.zeros(dim)
        self.dim = dim
        self.rot = torch.nn.Parameter(eye)
        self.spd = torch.nn.Parameter(eye) if spd else nn.Buffer(eye)
        self.bias = torch.nn.Parameter(zero) if bias else nn.Buffer(zero)

        match spd_mode:
            case "eigen":
                SPD = partial(SPDEigen, **kwargs)
            case "cholesky":
                SPD = partial(SPDCholesky, **kwargs)
            case _:
                raise ValueError(f"Unknown spd_mode: {spd_mode}")

        # Parametrize the rotation matrix to be orthogonal
        # and the scaling matrix to be symmetric positive definite
        orthogonal(self, "rot")  # orhogonal parametrization from torch
        if spd:
            parametrize.register_parametrization(self, "spd", SPD(dim))

        # Store input arguments for template reference
        self._template = {
            "dim": dim,
            "spd": spd,
            "bias": bias,
            "spd_mode": spd_mode,
            **kwargs,
        }

        # Initialize matrices
        match init_mode:
            case "identity":
                pass
            case "pspd":
                p = sample_perm(dim)
                spd = sample_spd(dim)
                linear = p @ spd @ p.t()
                offset = torch.randn(dim)
                self.init(linear, offset, normalize=normalize)
            case "random":
                linear = torch.randn(dim, dim)
                offset = torch.randn(dim)
                self.init(linear, offset, normalize=normalize)
            case _:
                raise ValueError(f"Unknown init_mode: {init_mode}")

    @property
    def linear(self) -> torch.Tensor:
        """
        Returns the linear matrix (i.e. the product of rotation and scaling).
        """
        W = self.spd @ self.rot  # (dim, dim)
        return W

    def reset(self) -> None:
        """
        Reset the gauge to the identity transformation.
        """
        device = next(self.parameters()).device

        eye = torch.eye(self.dim, device=device)
        zero = torch.zeros(self.dim, device=device)

        self.rot = eye
        if hasattr(self, "spd"):
            self.spd = eye
        if hasattr(self, "bias"):
            self.bias.data.copy_(zero)

    @torch.no_grad()
    def init(
        self,
        linear: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
        normalize: bool = False,
    ) -> None:
        """
        Initialize the gauge matrices to provided arguments.
        If an argument is None, the corresponding matrix is left unchanged.

        Args:
            linear: Linear matrix of shape (dim, dim)
            offset: Offset vector of shape (dim,)
            normalize: Whether to normalize the rotation and scaling matrices
                from the polar decomposition of the linear matrix.
        """
        device = next(self.parameters()).device

        if linear is not None:
            rot, spd = polar(linear, left=True, normalize=normalize)

            # NOTE: The following assignment to rot & spd leverages the
            # right_inverse property of the orthogonal/spd parametrizations
            self.rot = rot.to(device)
            self.spd = spd.to(device)

        if offset is not None:
            self.bias.data.copy_(offset.to(device))

    @torch.no_grad()
    def update(
        self,
        linear: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
    ) -> None:
        """
        Update the gauge matrices to provided arguments.
        If an argument is None, the corresponding matrix is left unchanged.

        Args:
            linear: Linear matrix of shape (dim, dim)
            offset: Offset vector of shape (dim,)
        """
        device = next(self.parameters()).device

        linear = linear if linear is not None else torch.eye(self.dim, device=device)
        offset = offset if offset is not None else torch.zeros(self.dim, device=device)

        self.init(self.linear @ linear, self.bias @ linear + offset)

    def forward(
        self,
        x: torch.Tensor,
        use_linear: bool = True,
        use_offset: bool = True,
        channel_last: bool = True,
    ) -> torch.Tensor:
        if not channel_last:
            x = rearrange(x, "... c d -> ... d c")

        b = (
            self.bias if use_offset else torch.zeros(self.dim, device=x.device)
        )  # (dim,)
        L = (
            self.linear if use_linear else torch.eye(self.dim, device=x.device)
        )  # (dim, dim)
        out = x.to(L.dtype) @ L + b  # (..., dim)

        if not channel_last:
            out = rearrange(out, "... d c -> ... c d")
        return out

    def inverse(
        self,
        x: torch.Tensor,
        use_linear: bool = True,
        use_offset: bool = True,
        channel_last: bool = True,
    ) -> torch.Tensor:
        if not channel_last:
            x = rearrange(x, "... c d -> ... d c")

        b = (
            self.bias if use_offset else torch.zeros(self.dim, device=x.device)
        )  # (dim,)
        L = (
            torch.linalg.pinv(self.linear)
            if use_linear
            else torch.eye(self.dim, device=x.device)
        )  # (dim, dim)
        out = (x.to(L.dtype) - b) @ L  # (..., dim)

        if not channel_last:
            out = rearrange(out, "... d c -> ... c d")
        return out

    def __repr__(self) -> str:
        return f"Gauge(dim={self.dim}, spd={hasattr(self, 'spd')}, bias={hasattr(self, 'bias')})"

    def __str__(self) -> str:
        return f"Linear:\n{self.linear}\nBias:\n{self.bias}"


class EnsembleGauge(nn.Module):
    """
    Ensemble of gauge transformations.
    """

    @classmethod
    def from_transforms(
        cls,
        dim: int,
        linear: Iterable[torch.Tensor] | None = None,
        offset: Iterable[torch.Tensor] | None = None,
        **kwargs,
    ) -> "EnsembleGauge":
        if offset is None and linear is None:
            raise ValueError("At least one of 'bias' or 'linear' must be provided.")
        gauges = []
        linear = linear if linear is not None else []
        offset = offset if offset is not None else []
        for L, b in zip_longest(linear, offset, fillvalue=None):
            g = Gauge(dim, **kwargs)
            g.init(linear=L, offset=b)
            gauges.append(g)
        return cls(gauges)

    def __init__(self, gauges: Sequence[Gauge]):
        super().__init__()
        self.dim = gauges[0].dim
        self.num_models = len(gauges)

        # Stateless template for functional calls
        self._template: Tuple[Gauge]

        # Build an ensemble of independent models
        params, buffer = self.init(gauges, update=True)

        # Register buffers and parameters for proper tracking
        # by the optimizer and device transfers
        for n, b in buffer.items():
            self.register_buffer(n.replace(".", "__"), b)
        for n, p in params.items():
            self.register_parameter(n.replace(".", "__"), nn.Parameter(p))

        self.params = tuple(params.keys())
        self.buffer = tuple(buffer.keys())

    def __len__(self) -> int:
        return self.num_models

    @torch.no_grad()
    def init(
        self,
        gauges: Sequence[Gauge],
        *,
        strict: bool = False,
        update: bool = False,
    ) -> Tuple[Dict[str, nn.Parameter], Dict[str, torch.Tensor]]:
        if len(gauges) != self.num_models:
            raise ValueError(f"Expected {self.num_models} gauges, got {len(gauges)}")

        # Stack params/buffers from the provided modules
        _params: Dict[str, nn.Parameter]
        _buffers: Dict[str, torch.Tensor]

        # Manually check that all gauges have the same structure,
        # then if strict is False we hack around the parametrisation
        # dynamic class creation by replacing the __class__ attribute.
        ref_cls = gauges[0].__class__
        for g in gauges:
            if not isinstance(g, Gauge):
                raise ValueError("All modules must be instances of Gauge.")
            if not strict and g.__class__ != ref_cls:
                # Force all gauges to share the same dynamic class object
                # This tricks stack_module_state into accepting them.
                # NOTE: Unsafe patch. Force class identity
                g.__class__ = ref_cls

        # Now the native function will pass
        _params, _buffers = stack_module_state(gauges)

        _params, _buffers = stack_module_state(gauges)

        params_names = getattr(self, "params", tuple(_params.keys()))
        buffer_names = getattr(self, "buffer", tuple(_buffers.keys()))

        # Ensure names are compatible with the template
        if strict:
            if tuple(_params.keys()) != params_names:
                raise ValueError("Parameter template mismatch.")
            if tuple(_buffers.keys()) != buffer_names:
                raise ValueError("Buffer template mismatch.")

        if update:
            # Refresh stateless template if structure changed upstream
            # === HACK ===
            # We assign a one-element tuple to self._template to bypass
            # the check in nn.Module.to() that prevents moving a module
            # to a different device if it is already on one.
            self._template = (deepcopy(gauges[0]).to("meta"),)
            # === END HACK ===

        # Copy values in-place (preserve Parameter objects / optimizer state)
        dst: torch.Tensor
        for name, src in _params.items():
            dst = src if update else getattr(self, name.replace(".", "__"))
            dst.data.copy_(src.to(device=dst.device, dtype=dst.dtype))

        for name, src in _buffers.items():
            dst = src if update else getattr(self, name.replace(".", "__"))
            dst.data.copy_(src.to(device=dst.device, dtype=dst.dtype))

        return _params, _buffers

    def forward(
        self,
        data: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass through the ensemble of gauge transformations.

        Args:
            data: Input tensor of shape (*any, dim)
            channel_last: If True, the last dimension of `data` is treated
                as the feature dimension. If False, the second-to-last dimension
                is treated as the feature dimension.
        Returns:
            Output tensor of shape (num_models, *any, dim) for mode="transform"
            or (num_models, *any, dim, dim) for mode="restore", where num_models
            is the number of gauges in the ensemble (i.e. len(ensemble)).
        """

        def _f(p, b, d):
            return functional_call(self._template[0], (p, b), (d,), kwargs)

        params = {n: getattr(self, f"{n.replace('.', '__')}") for n in self.params}
        buffer = {n: getattr(self, f"{n.replace('.', '__')}") for n in self.buffer}

        return vmap(_f, (0, 0, None))(params, buffer, data)

    @property
    def template(self) -> Gauge:
        """
        Returns a template Gauge instance representing the configuration
        of the gauges in the ensemble.
        """
        gauge = self._template[0]
        device = next(iter(self.parameters())).device
        return gauge.to_empty(device=device)

    @property
    def linear(self) -> torch.Tensor:
        """
        Returns the stacked collection of linear terms of the gauges
        (i.e. the product of rotation and scaling) in the ensemble.
        Output shape is (num_models, dim, dim).
        """
        p = next(iter(self.parameters()))
        b = next(iter(self.buffers()))
        d, device = p.shape[-1], b.device
        Id = torch.eye(d, device=device)
        return self(Id, use_linear=True, use_offset=False)

    @property
    def offset(self) -> torch.Tensor:
        """
        Returns the stacked collection of bias terms of the gauges in the ensemble.
        Output shape is (num_models, dim).
        """
        p = next(iter(self.parameters()))
        b = next(iter(self.buffers()))
        d, device = p.shape[-1], b.device
        zero = torch.zeros(d, device=device)
        return self(zero, use_linear=False, use_offset=True)

    def __getitem__(self, idx: int | torch.Tensor) -> Gauge:
        """
        Returns the gauge at the specified index in the ensemble.
        Args:
            idx: Index of the gauge to retrieve.
        """
        gauge = self.template
        gauge.init(
            linear=self.linear[idx],
            offset=self.offset[idx],
        )
        return gauge

    def get(self, attr: str) -> Sequence[torch.Tensor]:
        """
        Returns the collection of a specific attribute in the ensemble.
        Args:
            attr: Attribute name (e.g. 'rot.weight', 'shear', 'bias', 'scale')
        """
        return getattr(self, f"{attr.replace('.', '__')}").unbind()
