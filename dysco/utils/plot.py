import colorsys
import logging
from itertools import repeat
from typing import Literal, Sequence, Tuple, TypeAlias

import matplotlib.colors as mc
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap, LogNorm, Normalize
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from dysco.utils.misc import prettify

logger = logging.getLogger(__name__)

QUIVER_STYLE_2D = {
    "scale": 25,
    "width": 0.002,
    "angles": "xy",
    "scale_units": "xy",
    "zorder": 10,
}
QUIVER_STYLE_3D = {
    "length": 0.01,
    "linewidths": 0.5,
    "arrow_length_ratio": 0.2,
    "zorder": 10,
}

ArrayLike: TypeAlias = np.ndarray | torch.Tensor


def _to_numpy(x: ArrayLike | None) -> np.ndarray | None:
    """Convert NumPy/Torch input to a NumPy array without breaking autograd upstream."""
    if x is None:
        return None
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def shade(color: str, factor: float = 1.0) -> Tuple[float, float, float]:
    """Lighten or darken a matplotlib color.

    Args:
        color: A matplotlib color string (e.g., "steelblue", "#1f77b4", (r, g, b)).
        factor: A positive float where >1 lightens the color and <1 darkens it. For example, 1.2 lightens by 20%, while 0.8 darkens by 20%.

    Returns:
        A tuple of (r, g, b) values in the range [0, 1] representing the shaded color.
    """
    try:
        c = mc.cnames[color]
    except KeyError:
        c = color

    r, g, b = mc.to_rgb(c)
    h, l, s = colorsys.rgb_to_hls(r, g, b)

    l = max(0, min(1, l * factor))

    r_new, g_new, b_new = colorsys.hls_to_rgb(h, l, s)
    return (r_new, g_new, b_new)


def freeze_ticks_and_trim(ax: plt.Axes, which=("left", "bottom")) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    xlo, xhi = sorted(ax.get_xlim())
    ylo, yhi = sorted(ax.get_ylim())

    xticks = np.asarray(ax.get_xticks(), dtype=float)
    yticks = np.asarray(ax.get_yticks(), dtype=float)

    xticks = xticks[np.isfinite(xticks) & (xticks >= xlo) & (xticks <= xhi)]
    yticks = yticks[np.isfinite(yticks) & (yticks >= ylo) & (yticks <= yhi)]

    # Freeze the exact tick set currently shown
    ax.xaxis.set_major_locator(mticker.FixedLocator(xticks))
    ax.yaxis.set_major_locator(mticker.FixedLocator(yticks))

    if "bottom" in which and xticks.size:
        ax.spines["bottom"].set_bounds(float(xticks[0]), float(xticks[-1]))

    if "left" in which and yticks.size:
        ax.spines["left"].set_bounds(float(yticks[0]), float(yticks[-1]))


def cmap_line(
    data: ArrayLike,
    values: ArrayLike | None = None,
    cmap: str | Colormap = "viridis",
    lw: float = 3.0,
    alpha: float = 1.0,
    norm: Normalize | None = None,
) -> LineCollection | Line3DCollection:
    """
    Create a 2D or 3D line collection with segment-wise colormapping.

    Args:
        data: Point coordinates with shape (n, d) or (d, n), where d is 2 or 3.
        values: Optional scalar values used to color segments.

        Accepted shapes:
        - (n - 1,): one value per segment
        - (n,): one value per point; converted to segment values by averaging neighbors

        If None, segments are colored by their index: 0, 1, ..., n - 2.

        cmap: Matplotlib colormap name or Colormap instance.
        lw: Line width.
        alpha: Line alpha.
        norm: Optional matplotlib Normalize instance. If None, one is created from `values`.

    Returns:
        LineCollection | Line3DCollection: A collection ready to be added to an
            axes via `ax.add_collection(...)` or `ax.add_collection3d(...)`.
    """
    data = _to_numpy(data)  # type: ignore
    vals = _to_numpy(values)  # type: ignore

    n_points, dim = data.shape
    n_segments = n_points - 1

    segments = np.stack([data[:-1], data[1:]], axis=1)  # (n_segments, 2, dim)

    if vals is None:
        vals = np.arange(n_segments, dtype=float)
    else:
        vals = np.asarray(vals).squeeze()
        if vals.ndim != 1:
            raise ValueError(f"`values` must be 1D, got shape {vals.shape}.")

        if len(vals) == n_segments:
            vals = vals.astype(float, copy=False)
        elif len(vals) == n_points:
            vals = 0.5 * (vals[:-1] + vals[1:])
        else:
            raise ValueError(
                "`values` must have length n_points or n_points - 1. "
                f"Got len(values)={len(vals)}, n_points={n_points}."
            )

    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)

    if norm is None:
        vmin = float(np.nanmin(vals))
        vmax = float(np.nanmax(vals))
        if vmin == vmax:
            vmax = vmin + 1e-12
        norm = Normalize(vmin=vmin, vmax=vmax)

    collection_cls = LineCollection if dim == 2 else Line3DCollection
    lc = collection_cls(segments, cmap=cmap, norm=norm)  # type: ignore
    lc.set_array(vals)
    lc.set_linewidth(lw)
    lc.set_alpha(alpha)

    return lc


def fig_to_tensor(fig: Figure) -> torch.Tensor:
    """
    Convert a matplotlib figure to a PyTorch tensor.
    """
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    img = torch.from_numpy(img).permute(2, 0, 1)  # Change to CxHxW
    return img.float() / 255.0  # Normalize to [0, 1]


def stylized(func):
    def wrapper(
        *args, style: str | None = None, fontsize: int = 8, show: bool = True, **kwargs
    ) -> Figure:
        style = style or "default"
        with plt.style.context(style):
            with plt.rc_context({"font.size": fontsize}):
                fig: Figure = func(*args, **kwargs)

                # Final layout pass
                fig.tight_layout()

                # Force final tick computation
                fig.canvas.draw()

                # Now trim using the final drawn tick positions
                for ax in fig.axes:
                    freeze_ticks_and_trim(ax)

                # Render trimmed spines
                fig.canvas.draw()

                if show:
                    plt.show()
                else:
                    plt.close(fig)

                return fig

    return wrapper


@stylized
def plot_coefficients(
    coeffs: torch.Tensor | Sequence[torch.Tensor],
    xlabels: Sequence[str] | None = None,
    ylabels: Sequence[str] | None = None,
    min_val: float | None = 0.1,
    balanced: bool = True,
    texton: bool = True,
    size: float = 0.5,
    colorbar: bool = False,
    layout: str = "vertical",
    fontsize: int = 6,
    colorscale: Literal["linear", "log"] = "linear",
    **kwargs,
) -> Figure:
    if isinstance(coeffs, torch.Tensor):
        coeffs = [coeffs]
    num_coeff = len(coeffs)
    basis_dim, n_dim = coeffs[0].shape

    w, h = n_dim * size, basis_dim * size
    sharex, sharey = False, True
    nrows, ncols = (1, num_coeff)

    if layout == "horizontal":
        basis_dim, n_dim = n_dim, basis_dim
        xlabels, ylabels = ylabels, xlabels
        # w, h = h, w
        nrows, ncols = (num_coeff, 1)
        sharex, sharey = True, False

    fig, axs = plt.subplots(
        ncols=ncols,
        nrows=nrows,
        figsize=(w * num_coeff + (1 + colorbar) * size, h),
        sharey=sharey,
        sharex=sharex,
        dpi=200,
    )

    # Threshold small values for better visualization
    min_val = min_val or 0
    xlabels = xlabels or [f"$x_{{{i}}}$" for i in range(n_dim)]
    ylabels = ylabels or [" " for i in range(basis_dim)]

    for ax, coeff in zip(axs if num_coeff > 1 else [axs], coeffs):
        coeff = torch.where(torch.abs(coeff) <= min_val, torch.nan, coeff)
        coeff = coeff.cpu().detach()

        cmax, cmin = np.nanmax(coeff), np.nanmin(coeff)
        vmax, vmin = max(abs(cmax), abs(cmin)), -max(abs(cmax), abs(cmin))
        lmin, lmax = np.nanmin(np.abs(coeff)), np.nanmax(np.abs(coeff))

        if layout == "horizontal":
            coeff = coeff.T

        match colorscale:
            case "linear":
                norm = (
                    Normalize(vmin=vmin, vmax=vmax)
                    if balanced
                    else Normalize(vmin=cmin, vmax=cmax)
                )
            case "log":
                norm = LogNorm(vmin=lmin, vmax=lmax)
            case _:
                raise ValueError(f"Unsupported colorscale: {colorscale}")

        img = ax.matshow(
            np.abs(coeff) if colorscale == "log" else coeff,
            norm=norm,
            **kwargs,
        )
        ax.set_xticks(range(n_dim))
        ax.set_yticks(range(basis_dim))
        ax.set_xticklabels([prettify(str(lbl)) for lbl in xlabels])
        ax.set_yticklabels([prettify(str(lbl)) for lbl in ylabels])

        if texton:
            cmap = kwargs.get("cmap", "viridis")
            cmap = plt.get_cmap(cmap)  # type: ignore
            for i in range(basis_dim):
                for j in range(n_dim):
                    val = coeff[i, j].item()
                    if colorscale == "log":
                        nval = norm(abs(val))
                    else:
                        nval = norm(val)  # Normalize to [0, 1]

                    # Get the corresponding color from the colormap
                    color = cmap(nval)

                    # Decide whether to use white or black text based on brightness
                    brightness = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
                    text_color = "white" if brightness < 0.5 else "black"

                    if not np.isnan(val):
                        ax.text(
                            j,
                            i,
                            f"{val:.2f}",
                            ha="center",
                            va="center",
                            fontsize=fontsize,
                            color=text_color,
                        )
        if colorbar:
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="8%", pad=0.05)

            fig.colorbar(img, cax=cax)

        for i in range(basis_dim + 1):
            ax.axhline(i - 0.5, lw=0.5)
        for j in range(n_dim + 1):
            ax.axvline(j - 0.5, lw=0.5)

    return fig


@stylized
def plot_coordinates(
    t: torch.Tensor | np.ndarray,
    sys_coord: torch.Tensor | np.ndarray,
    sys_field: torch.Tensor | np.ndarray,
    lat_coord: torch.Tensor | np.ndarray | None = None,
    lat_field: torch.Tensor | np.ndarray | None = None,
    lat_pred: torch.Tensor | np.ndarray | None = None,
    sys_colors: Tuple[str, str] = ("dimgrey", "grey"),
    lat_colors: Tuple[str, str] = ("r", "indianred"),
    ctrl_signal: torch.Tensor | np.ndarray | None = None,
    coord_subsample: int | Tuple[int, ...] | slice | None = None,
    field_subsample: int | Tuple[int, ...] | slice | None = None,
    labels: Sequence[str] | None = None,
    cmap: str = "managua",
    scale: float = 1.0,
    width: float = 0.003,
    alpha: float = 0.50,
    strict: bool = False,
    channel_last: bool = True,
) -> Figure:
    if channel_last:
        sys_coord = sys_coord.T
        sys_field = sys_field.T
        if lat_coord is not None:
            lat_coord = lat_coord.T
        if lat_field is not None:
            lat_field = lat_field.T
        if lat_pred is not None:
            lat_pred = lat_pred.T
        if ctrl_signal is not None:
            ctrl_signal = ctrl_signal.T

    r, n = sys_coord.shape

    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().numpy()
    if isinstance(sys_coord, torch.Tensor):
        sys_coord = sys_coord.detach().cpu().numpy()
    if isinstance(sys_field, torch.Tensor):
        sys_field = sys_field.detach().cpu().numpy()
    if lat_coord is not None and isinstance(lat_coord, torch.Tensor):
        lat_coord = lat_coord.detach().cpu().numpy()
    if lat_field is not None and isinstance(lat_field, torch.Tensor):
        lat_field = lat_field.detach().cpu().numpy()
    if lat_pred is not None and isinstance(lat_pred, torch.Tensor):
        lat_pred = lat_pred.detach().cpu().numpy()
    if ctrl_signal is not None and isinstance(ctrl_signal, torch.Tensor):
        ctrl_signal = ctrl_signal.detach().cpu().numpy()

    try:
        assert np.isfinite(
            sys_coord
        ).all(), "System coordinates contain non-finite values."
        assert np.isfinite(sys_field).all(), "System field contain non-finite values."
        assert (
            lat_coord is None or np.isfinite(lat_coord).all()
        ), "Latent coordinates contain non-finite values."
        assert (
            lat_field is None or np.isfinite(lat_field).all()
        ), "Latent field contain non-finite values."
        assert (
            lat_pred is None or np.isfinite(lat_pred).all()
        ), "Latent predictions contain non-finite values."
    except AssertionError as e:
        if strict:
            raise e
        else:
            logger.warning(f"Non-finite values detected in plot_coordinates: {e}")
            sys_coord = np.nan_to_num(sys_coord, nan=0.0)
            sys_field = np.nan_to_num(sys_field, nan=0.0)
            if lat_coord is not None:
                lat_coord = np.nan_to_num(lat_coord, nan=0.0)
            if lat_field is not None:
                lat_field = np.nan_to_num(lat_field, nan=0.0)
            if lat_pred is not None:
                lat_pred = np.nan_to_num(lat_pred, nan=0.0)
            if ctrl_signal is not None:
                ctrl_signal = np.nan_to_num(ctrl_signal, nan=0.0)

    if isinstance(coord_subsample, int):
        coord_subsample = slice(None, None, coord_subsample)
    if isinstance(field_subsample, int):
        field_subsample = slice(None, None, field_subsample)
    if isinstance(coord_subsample, tuple):
        coord_subsample = slice(*coord_subsample)
    if isinstance(field_subsample, tuple):
        field_subsample = slice(*field_subsample)

    sys_c_col, sys_f_col = sys_colors
    lat_c_col, lat_f_col = lat_colors
    lat_pred = repeat(lat_pred) if lat_pred is None else lat_pred  # type: ignore
    c_sub = coord_subsample or slice(None, None, None)
    f_sub = field_subsample or slice(None, None, None)

    lat_coord = repeat(lat_coord) if lat_coord is None else lat_coord  # type: ignore
    lat_field = repeat(lat_field) if lat_field is None else lat_field  # type: ignore
    labels = labels or [prettify(f"x_{i}") for i in range(r)]

    has_ctrl = ctrl_signal is not None and np.size(ctrl_signal) > 0

    fig, axs = plt.subplots(nrows=r + has_ctrl, figsize=(5, 4), sharex=True, dpi=200)
    for ax, x_t, f_t, z_t, f_z, p, lbl in zip(
        axs,
        sys_coord,
        sys_field,
        lat_coord,  # type: ignore
        lat_field,  # type: ignore
        lat_pred,  # type: ignore
        labels,
    ):
        # Plot system coordinates
        ax.plot(t[c_sub], x_t[c_sub], c=sys_c_col, lw=0.5)
        ax.quiver(
            t[f_sub],
            x_t[f_sub],
            np.ones_like(f_t[f_sub]),
            f_t[f_sub],
            angles="xy",
            scale_units="xy",
            scale=scale,
            color=sys_f_col,
            width=width,
            alpha=alpha,
        )
        # Plot latent coordinates (if provided)
        if z_t is not None:
            ax.plot(t[c_sub], z_t[c_sub], c=lat_c_col, lw=0.5)
        if z_t is not None and f_z is not None:
            ax.quiver(
                t[f_sub],
                z_t[f_sub],
                np.ones_like(f_z[f_sub]),
                f_z[f_sub],
                angles="xy",
                scale_units="xy",
                scale=scale,
                color=lat_f_col,
                width=width,
                alpha=alpha,
            )
        # ODE Prediction
        if p is not None:
            lc = cmap_line(
                p[c_sub],
                time=t[c_sub],
                cmap=cmap,
                lw=1.5,
                alpha=0.75,
            )
            ax.add_collection(lc)
        z_min = z_t.min() if z_t is not None else x_t.min()
        z_max = z_t.max() if z_t is not None else x_t.max()
        ax.set_xlabel("time")
        ax.set_ylabel(lbl)
        ax.set_ylim(min(x_t.min(), z_min), max(x_t.max(), z_max))

    if has_ctrl and ctrl_signal is not None:
        ctrl_ax = axs[-1]
        vals = np.linspace(0.5, 1.0, len(ctrl_signal))
        for ctrl, val in zip(ctrl_signal, vals):
            ctrl_ax.plot(t, ctrl, c=shade("steelblue", val), lw=1.0)
        ctrl_ax.set_xlabel("time")
        ctrl_ax.set_ylabel("control")
        ymin = np.min(ctrl_signal)
        ymax = np.max(ctrl_signal)
        pad = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
        ctrl_ax.set_ylim(ymin - pad, ymax + pad)

    return fig


@stylized
def plot_phase_space(
    sys_coord: torch.Tensor | np.ndarray,
    sys_field: torch.Tensor | np.ndarray,
    lat_coord: torch.Tensor | np.ndarray | None = None,
    lat_field: torch.Tensor | np.ndarray | None = None,
    ext_force: torch.Tensor | np.ndarray | None = None,
    sys_colors: Tuple[str, str] = ("indianred", "r"),
    lat_colors: Tuple[str, str] = ("mediumorchid", "darkorchid"),
    coord_subsample: int | Tuple[int, ...] | slice | None = None,
    field_subsample: int | Tuple[int, ...] | slice | None = None,
    labels: Sequence[str] | None = None,
    cmap: str | None = None,
    lw: float = 0.25,
    grid: bool = False,
    use_ticks: bool = False,
    axis_off: bool = False,
    azimuth: float = 30,
    elevation: float = 30,
    strict: bool = False,
    labelpad: float = 0.0,
    channel_last: bool = True,
    **kwargs,
) -> Figure:
    if channel_last:
        sys_coord = sys_coord.T
        sys_field = sys_field.T
        if lat_coord is not None:
            lat_coord = lat_coord.T
        if lat_field is not None:
            lat_field = lat_field.T
        if ext_force is not None:
            ext_force = ext_force.T

    r, n = sys_coord.shape

    if isinstance(sys_coord, torch.Tensor):
        sys_coord = sys_coord.detach().cpu().numpy()
    if isinstance(sys_field, torch.Tensor):
        sys_field = sys_field.detach().cpu().numpy()
    if lat_coord is not None and isinstance(lat_coord, torch.Tensor):
        lat_coord = lat_coord.detach().cpu().numpy()
    if lat_field is not None and isinstance(lat_field, torch.Tensor):
        lat_field = lat_field.detach().cpu().numpy()
    if ext_force is not None and isinstance(ext_force, torch.Tensor):
        ext_force = ext_force.detach().cpu().numpy()
    try:
        assert np.isfinite(
            sys_coord
        ).all(), "System coordinates contain non-finite values."
        assert np.isfinite(sys_field).all(), "System field contain non-finite values."
        assert (
            lat_coord is None or np.isfinite(lat_coord).all()
        ), "Latent coordinates contain non-finite values."
        assert (
            lat_field is None or np.isfinite(lat_field).all()
        ), "Latent field contain non-finite values."
    except AssertionError as e:
        if strict:
            raise e
        else:
            logger.warning(f"Non-finite values detected in plot_phase_space: {e}")
            sys_coord = np.nan_to_num(sys_coord, nan=0.0)
            sys_field = np.nan_to_num(sys_field, nan=0.0)
            if lat_coord is not None:
                lat_coord = np.nan_to_num(lat_coord, nan=0.0)
            if lat_field is not None:
                lat_field = np.nan_to_num(lat_field, nan=0.0)

    if isinstance(coord_subsample, int):
        coord_subsample = slice(None, None, coord_subsample)
    if isinstance(field_subsample, int):
        field_subsample = slice(None, None, field_subsample)
    if isinstance(coord_subsample, tuple):
        coord_subsample = slice(*coord_subsample)
    if isinstance(field_subsample, tuple):
        field_subsample = slice(*field_subsample)

    style = (QUIVER_STYLE_3D if r > 2 else QUIVER_STYLE_2D).copy()
    style.update(kwargs)

    sys_c_col, sys_f_col = sys_colors
    lat_c_col, lat_f_col = lat_colors
    c_sub = coord_subsample or slice(None, None, None)
    f_sub = field_subsample or slice(None, None, None)
    labels = labels or [prettify(f"x_{i}") for i in range(r)]

    fig = plt.figure(figsize=(5, 4), dpi=200)
    ax = (
        fig.add_subplot(111)
        if r < 3
        else fig.add_subplot(111, projection="3d", computed_zorder=False)
    )
    if cmap is None:
        ax.plot(*sys_coord[:3, c_sub], c=sys_c_col, lw=lw)
    else:
        values = (
            np.linalg.norm(ext_force[:3, c_sub], axis=0)
            if ext_force is not None
            else None
        )
        lc = cmap_line(
            sys_coord[:3, c_sub].T,
            values=values,
            cmap=cmap,
            lw=lw,
        )
        lc.set_zorder(1)  # ensure it's below
        ax.add_collection(
            lc,
        )  # type: ignore
    ax.quiver(
        *sys_coord[:3, f_sub],
        *sys_field[:3, f_sub],
        color=sys_f_col,
        **style,
    )
    if lat_coord is not None:
        ax.plot(*lat_coord[:3, c_sub], c=lat_c_col, lw=lw)
    if lat_coord is not None and lat_field is not None:
        ax.quiver(
            *lat_coord[:3, f_sub],
            *lat_field[:3, f_sub],
            color=lat_f_col,
            **style,
        )

    # Set limits and aspect, defaulting to sys-coord if lat-coord is None
    lat_coord = sys_coord if lat_coord is None else lat_coord  # type: ignore

    ax.set_aspect("equal")
    for lbl, dim in zip(labels[:3], ("x", "y", "z")):
        getattr(ax, f"set_{dim}label")(lbl, labelpad=labelpad)

    if not use_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
        if r > 2:
            ax.set_zticks([])

    if r > 2:
        ax: Axes3D
        ax.zaxis.label.set_visible(True)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

        ax.xaxis.pane.set_edgecolor("none")
        ax.yaxis.pane.set_edgecolor("none")
        ax.zaxis.pane.set_edgecolor("none")

        ax.view_init(elev=elevation, azim=azimuth)
    ax.grid(grid)

    if axis_off:
        ax.axis("off")

    return fig


@stylized
def plot_observation(
    t: torch.Tensor,
    y: torch.Tensor,
    cmap: str = "managua",
    **kwargs,
) -> Figure:
    r, n = y.shape

    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().numpy()  # type: ignore
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()  # type: ignore

    assert np.isfinite(y).all(), "Observations contain non-finite values."

    fig, ax = plt.subplots(figsize=(5, 3), dpi=200)

    img = ax.imshow(y, aspect="auto", cmap=cmap, extent=[t.min(), t.max(), 0, r], **kwargs)  # type: ignore
    fig.colorbar(img, ax=ax)
    ax.set_xlabel("time")
    fig.tight_layout()

    return fig
