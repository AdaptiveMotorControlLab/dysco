from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from dysco.data.registry import register_actuator, register_control_generator
from dysco.model.layers import Gauge


@dataclass
class ControlSignal:
    """Sampled control path with linear interpolation over a fixed time grid."""

    t: torch.Tensor
    u: torch.Tensor

    def __post_init__(self) -> None:
        if self.t.ndim != 1:
            raise ValueError(
                f"Expected one-dimensional time grid, got shape {self.t.shape}."
            )

        if self.u.ndim == 1:
            self.u = self.u.unsqueeze(-1)

        if self.u.shape[-2] != self.t.shape[0]:
            raise ValueError(
                f"Control sequence length {self.u.shape[-2]} does not match time grid length {self.t.shape[0]}."
            )

    @classmethod
    def from_file(cls, file_path: str) -> "ControlSignal":
        state_dict = torch.load(file_path, map_location="cpu")
        return cls(t=state_dict["t"], u=state_dict["u"])

    @property
    def ctrl_dim(self) -> int:
        return int(self.u.shape[-1])

    @property
    def seq_len(self) -> int:
        return int(self.u.shape[-2])

    def dump(self, file_path: str) -> None:
        torch.save({"t": self.t, "u": self.u}, file_path)

    def _sample(self, idx: torch.Tensor) -> torch.Tensor:
        idx = idx.long()
        if idx.ndim == 0:
            return self.u[..., int(idx.item()), :]

        flat = idx.reshape(-1)
        samp = self.u.index_select(-2, flat)
        return samp.reshape(*self.u.shape[:-2], *idx.shape, self.ctrl_dim)

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(t, device=self.t.device, dtype=self.t.dtype)
        t = t.clamp(min=self.t[0], max=self.t[-1])

        idx_r = torch.searchsorted(self.t, t, right=False).clamp(max=self.seq_len - 1)
        idx_l = (idx_r - 1).clamp(min=0)

        u_l = self._sample(idx_l)
        u_r = self._sample(idx_r)
        t_l = self.t[idx_l]
        t_r = self.t[idx_r]
        den = (t_r - t_l).clamp_min(1e-8)
        weight = ((t - t_l) / den).to(dtype=u_l.dtype)

        while weight.ndim < u_l.ndim - 1:
            weight = weight.unsqueeze(0)
        weight = weight.unsqueeze(-1)

        return torch.lerp(u_l, u_r, weight)


class ControlGenerator(ABC):
    """Factory for per-trajectory control paths."""

    def __init__(self, ctrl_dim: int):
        self.ctrl_dim = ctrl_dim

    @abstractmethod
    def sample(
        self,
        t: torch.Tensor,
        traj_idx: int = 0,
        x0: torch.Tensor | None = None,
    ) -> ControlSignal:
        raise NotImplementedError


@register_control_generator("file")
class FileControlGenerator(ControlGenerator):
    def __init__(self, file_path: str):
        self.signal = ControlSignal.from_file(file_path)
        super().__init__(ctrl_dim=self.signal.ctrl_dim)

    def sample(
        self,
        t: torch.Tensor,
        traj_idx: int = 0,
        x0: torch.Tensor | None = None,
    ) -> ControlSignal:
        t = torch.as_tensor(t, dtype=self.signal.t.dtype)
        u = self.signal(t)
        return ControlSignal(t=t, u=u)


class _ChannelControlGenerator(ControlGenerator):
    def __init__(
        self,
        ctrl_dim: int,
        channel: int | Sequence[int] | None = None,
        channel_mode: str = "fixed",
        start_jitter: float = 0.0,
        seed: int = 0,
    ):
        super().__init__(ctrl_dim=ctrl_dim)
        self.channel = channel
        self.channel_mode = channel_mode
        self.start_jitter = start_jitter
        self.seed = seed
        self.channels = self._normalize_channels(channel)

        if self.channel_mode not in {"fixed", "cycle", "random"}:
            raise ValueError(
                f"Invalid channel_mode {self.channel_mode!r}. Expected one of ('fixed', 'cycle', 'random')."
            )

    def _normalize_channels(
        self, channel: int | Sequence[int] | None
    ) -> tuple[int, ...]:
        if channel is None:
            return tuple(range(self.ctrl_dim))

        if isinstance(channel, int):
            channels = (int(channel),)
        else:
            channels = tuple(int(ch) for ch in channel)
            if not channels:
                raise ValueError("channel must not be empty.")

        for ch in channels:
            if ch < 0 or ch >= self.ctrl_dim:
                raise ValueError(
                    f"Channel index {ch} is out of bounds for ctrl_dim={self.ctrl_dim}."
                )

        return channels

    def _sample_jitter(self, traj_idx: int) -> float:
        if self.start_jitter <= 0:
            return 0.0
        gen = torch.Generator().manual_seed(self.seed + traj_idx)
        jitter = torch.empty(1).uniform_(
            -self.start_jitter, self.start_jitter, generator=gen
        )
        return float(jitter.item())

    def _resolve_channel(self, traj_idx: int) -> int | None:
        if self.channel is None and self.channel_mode == "fixed" and self.ctrl_dim > 1:
            return None

        if self.channel_mode == "random":
            gen = torch.Generator().manual_seed(self.seed + traj_idx)
            idx = int(torch.randint(len(self.channels), (1,), generator=gen).item())
            return int(self.channels[idx])

        if self.channel_mode == "cycle":
            return int(self.channels[traj_idx % len(self.channels)])

        return int(self.channels[0])

    def _uses_channel_selection(self) -> bool:
        return not (
            self.channel is None and self.channel_mode == "fixed" and self.ctrl_dim > 1
        )

    def _resolve_cycle_channels(
        self,
        cycle_idx: torch.Tensor,
        traj_idx: int,
    ) -> torch.Tensor | None:
        if cycle_idx.numel() == 0:
            return torch.empty_like(cycle_idx)

        if self.channel is None and self.channel_mode == "fixed" and self.ctrl_dim > 1:
            return None

        table = torch.as_tensor(
            self.channels, device=cycle_idx.device, dtype=torch.long
        )

        if self.channel_mode == "fixed":
            channel = self._resolve_channel(traj_idx)
            if channel is None:
                return None
            return torch.full_like(cycle_idx, fill_value=channel)

        if self.channel_mode == "cycle":
            return table[(traj_idx + cycle_idx) % len(self.channels)]

        n_cycles = int(cycle_idx.max().item()) + 1
        gen = torch.Generator().manual_seed(self.seed + traj_idx)
        draws = torch.randint(len(self.channels), (n_cycles,), generator=gen)
        return table[draws.to(device=cycle_idx.device)][cycle_idx]

    def _vector(
        self,
        value: float | Sequence[float],
        channel: int | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        vec = torch.as_tensor(value, device=device, dtype=dtype)
        if vec.numel() == 1:
            out = torch.zeros(self.ctrl_dim, device=device, dtype=dtype)
            if channel is None:
                out.fill_(float(vec.item()))
            else:
                out[channel] = float(vec.item())
            return out
        if vec.shape != (self.ctrl_dim,):
            raise ValueError(
                f"Expected control vector of shape ({self.ctrl_dim},), got {tuple(vec.shape)}."
            )
        return vec


@register_control_generator(("const", "constant"))
class ConstantControlGenerator(_ChannelControlGenerator):
    def __init__(
        self,
        ctrl_dim: int,
        amplitude: float | Sequence[float] = 1.0,
        channel: int | Sequence[int] | None = None,
        channel_mode: str = "fixed",
        start_jitter: float = 0.0,
        seed: int = 0,
    ):
        super().__init__(
            ctrl_dim=ctrl_dim,
            channel=channel,
            channel_mode=channel_mode,
            start_jitter=start_jitter,
            seed=seed,
        )
        self.amplitude = amplitude

    def sample(
        self,
        t: torch.Tensor,
        traj_idx: int = 0,
        x0: torch.Tensor | None = None,
    ) -> ControlSignal:
        t = torch.as_tensor(t)
        u = (
            self._vector(
                self.amplitude,
                self._resolve_channel(traj_idx),
                t.device,
                t.dtype,
            )
            .expand(t.shape[0], -1)
            .clone()
        )
        return ControlSignal(t=t, u=u)


@register_control_generator("step")
class StepControlGenerator(_ChannelControlGenerator):
    def __init__(
        self,
        ctrl_dim: int,
        amplitude: float | Sequence[float] = 1.0,
        start: float = 0.0,
        duration: float | None = None,
        baseline: float | Sequence[float] = 0.0,
        channel: int | Sequence[int] | None = None,
        channel_mode: str = "fixed",
        start_jitter: float = 0.0,
        seed: int = 0,
    ):
        super().__init__(
            ctrl_dim=ctrl_dim,
            channel=channel,
            channel_mode=channel_mode,
            start_jitter=start_jitter,
            seed=seed,
        )
        self.amplitude = amplitude
        self.start = start
        self.duration = duration
        self.baseline = baseline

    def sample(
        self,
        t: torch.Tensor,
        traj_idx: int = 0,
        x0: torch.Tensor | None = None,
    ) -> ControlSignal:
        t = torch.as_tensor(t)
        u = (
            self._vector(self.baseline, None, t.device, t.dtype)
            .expand(t.shape[0], -1)
            .clone()
        )
        onset = self.start + self._sample_jitter(traj_idx)
        offset = float("inf") if self.duration is None else onset + self.duration
        mask = (t >= onset) & (t < offset)
        u[mask] += self._vector(
            self.amplitude,
            self._resolve_channel(traj_idx),
            t.device,
            t.dtype,
        )
        return ControlSignal(t=t, u=u)


@register_control_generator(
    (
        "square",
        "square-wave",
        "uniform-square",
        "uniform-square-wave",
        "random-square-wave",
    )
)
class SquareWaveControlGenerator(_ChannelControlGenerator):
    def __init__(
        self,
        ctrl_dim: int,
        amplitude: float | Sequence[float] = 1.0,
        period: float | Sequence[float] = 1.0,
        duty_cycle: float | Sequence[float] = 0.5,
        start: float = 0.0,
        duration: float | None = None,
        baseline: float | Sequence[float] = 0.0,
        channel: int | Sequence[int] | None = None,
        channel_mode: str = "fixed",
        start_jitter: float = 0.0,
        seed: int = 0,
    ):
        super().__init__(
            ctrl_dim=ctrl_dim,
            channel=channel,
            channel_mode=channel_mode,
            start_jitter=start_jitter,
            seed=seed,
        )
        if duration is not None and duration < 0:
            raise ValueError(f"duration must be non-negative, got {duration}.")

        self.amplitude, self.amplitude_range = self._parse_amplitude(amplitude)
        self.period = self._parse_cycle_spec("period", period, positive=True)
        self.duty_cycle = self._parse_cycle_spec(
            "duty_cycle", duty_cycle, unit_interval=True
        )
        self.start = start
        self.duration = duration
        self.baseline = baseline

    def _parse_amplitude(
        self,
        amplitude: float | Sequence[float],
    ) -> tuple[float | Sequence[float], tuple[float, float] | None]:
        if not isinstance(amplitude, Sequence):
            return amplitude, None

        if len(amplitude) == 2 and (
            self.ctrl_dim == 1 or self._uses_channel_selection()
        ):
            return 0.0, self._parse_range("amplitude", amplitude, positive=False)

        return amplitude, None

    @staticmethod
    def _parse_range(
        name: str,
        bounds: Sequence[float],
        *,
        positive: bool = False,
        unit_interval: bool = False,
    ) -> tuple[float, float]:
        if len(bounds) != 2:
            raise ValueError(f"{name} must contain exactly two values, got {bounds}.")
        low = float(bounds[0])
        high = float(bounds[1])
        if high < low:
            raise ValueError(f"{name} must satisfy min <= max, got {bounds}.")
        if positive and low <= 0.0:
            raise ValueError(f"{name} must be strictly positive, got {bounds}.")
        if unit_interval and not (0.0 <= low <= high <= 1.0):
            raise ValueError(f"{name} must lie in [0, 1], got {bounds}.")
        return low, high

    @classmethod
    def _parse_cycle_spec(
        cls,
        name: str,
        value: float | Sequence[float],
        *,
        positive: bool = False,
        unit_interval: bool = False,
    ) -> float | tuple[float, float]:
        if isinstance(value, Sequence):
            return cls._parse_range(
                name,
                value,
                positive=positive,
                unit_interval=unit_interval,
            )

        scalar = float(value)
        if positive and scalar <= 0.0:
            raise ValueError(f"{name} must be strictly positive, got {value}.")
        if unit_interval and not 0.0 <= scalar <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}.")
        return scalar

    def _uniform_samples(
        self,
        bounds: tuple[float, float],
        count: int,
        traj_idx: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        seed_offset: int = 0,
    ) -> torch.Tensor:
        low, high = bounds
        if low == high:
            return torch.full((count,), low, device=device, dtype=dtype)

        gen = torch.Generator().manual_seed(self.seed + traj_idx + seed_offset)
        return torch.empty(count, device=device, dtype=dtype).uniform_(
            low,
            high,
            generator=gen,
        )

    def _sample_cycle_values(
        self,
        spec: float | tuple[float, float],
        n_cycles: int,
        traj_idx: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        seed_offset: int = 0,
    ) -> torch.Tensor:
        if isinstance(spec, tuple):
            return self._uniform_samples(
                spec,
                n_cycles,
                traj_idx,
                device,
                dtype,
                seed_offset=seed_offset,
            )

        return torch.full((n_cycles,), spec, device=device, dtype=dtype)

    def _sample_cycle_periods(
        self,
        horizon: float,
        traj_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not isinstance(self.period, tuple):
            n_cycles = int(horizon // self.period) + 1
            return torch.full((n_cycles,), self.period, device=device, dtype=dtype)

        periods: list[float] = []
        covered = 0.0
        cycle = 0
        while covered <= horizon:
            period = float(
                self._uniform_samples(
                    self.period,
                    1,
                    traj_idx,
                    device,
                    dtype,
                    seed_offset=100_000 + cycle,
                ).item()
            )
            periods.append(period)
            covered += period
            cycle += 1

        return torch.as_tensor(periods, device=device, dtype=dtype)

    def sample(
        self,
        t: torch.Tensor,
        traj_idx: int = 0,
        x0: torch.Tensor | None = None,
    ) -> ControlSignal:
        t = torch.as_tensor(t)
        u = (
            self._vector(self.baseline, None, t.device, t.dtype)
            .expand(t.shape[0], -1)
            .clone()
        )

        onset = self.start + self._sample_jitter(traj_idx)
        t_rel = t - onset
        window_mask = t_rel >= 0
        if self.duration is not None:
            window_mask &= t_rel < self.duration
        if not window_mask.any():
            return ControlSignal(t=t, u=u)

        active_idx = window_mask.nonzero(as_tuple=False).squeeze(-1)
        active_rel = t_rel[active_idx]
        horizon = float(active_rel.max().item()) if active_rel.numel() else 0.0
        cycle_periods = self._sample_cycle_periods(horizon, traj_idx, t.device, t.dtype)
        cycle_edges = cycle_periods.cumsum(0)
        cycle_idx = torch.searchsorted(cycle_edges, active_rel, right=True)
        cycle_starts = cycle_edges - cycle_periods
        phase = active_rel - cycle_starts[cycle_idx]

        cycle_duty = self._sample_cycle_values(
            self.duty_cycle,
            int(cycle_periods.shape[0]),
            traj_idx,
            t.device,
            t.dtype,
            seed_offset=200_000,
        )
        pulse_mask = phase < cycle_duty[cycle_idx] * cycle_periods[cycle_idx]
        if not pulse_mask.any():
            return ControlSignal(t=t, u=u)
        active_idx = active_idx[pulse_mask]
        cycle_idx = cycle_idx[pulse_mask]

        channels = self._resolve_cycle_channels(cycle_idx, traj_idx)
        if self.amplitude_range is not None:
            cycle_amp = self._sample_cycle_values(
                self.amplitude_range,
                int(cycle_periods.shape[0]),
                traj_idx,
                t.device,
                t.dtype,
                seed_offset=300_000,
            )
            active_amp = cycle_amp[cycle_idx]
            if channels is None:
                u[active_idx] += active_amp.unsqueeze(-1)
                return ControlSignal(t=t, u=u)

            for channel in channels.unique(sorted=True).tolist():
                mask = channels == channel
                u[active_idx[mask], int(channel)] += active_amp[mask]
            return ControlSignal(t=t, u=u)

        if channels is None:
            u[active_idx] += self._vector(self.amplitude, None, t.device, t.dtype)
            return ControlSignal(t=t, u=u)

        for channel in channels.unique(sorted=True).tolist():
            mask = channels == channel
            u[active_idx[mask]] += self._vector(
                self.amplitude, int(channel), t.device, t.dtype
            )

        return ControlSignal(t=t, u=u)


@register_control_generator("sinusoid")
class SinusoidControlGenerator(ControlGenerator):
    def __init__(
        self,
        ctrl_dim: int,
        amplitude: float | Sequence[float] = 1.0,
        frequency: float = 1.0,
        phase: float = 0.0,
        offset: float | Sequence[float] = 0.0,
    ):
        super().__init__(ctrl_dim=ctrl_dim)
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase
        self.offset = offset

    def sample(
        self,
        t: torch.Tensor,
        traj_idx: int = 0,
        x0: torch.Tensor | None = None,
    ) -> ControlSignal:
        t = torch.as_tensor(t)
        amp = self._vector(self.amplitude, t.device, t.dtype)
        off = self._vector(self.offset, t.device, t.dtype)
        angle = 2 * torch.pi * self.frequency * t + self.phase
        u = off + torch.sin(angle).unsqueeze(-1) * amp
        return ControlSignal(t=t, u=u)

    def _vector(
        self,
        value: float | Sequence[float],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        vec = torch.as_tensor(value, device=device, dtype=dtype)
        if vec.numel() == 1:
            return vec.expand(self.ctrl_dim)
        if vec.shape != (self.ctrl_dim,):
            raise ValueError(
                f"Expected control vector of shape ({self.ctrl_dim},), got {tuple(vec.shape)}."
            )
        return vec


class Actuator(nn.Module):
    def __init__(self, inp_dim: int, out_dim: int, freeze: bool = False):
        super().__init__()
        self.inp_dim = inp_dim
        self.out_dim = out_dim
        self.freeze = freeze

    def _finilize_init(self):
        self.requires_grad_(not self.freeze)

    @abstractmethod
    def forward(self, u_t: torch.Tensor, gauge: Gauge | None = None) -> torch.Tensor:
        if gauge is None:
            return u_t

        return u_t @ gauge.linear


@register_actuator(("identity", "none"))
class IdentityActuator(Actuator):
    def __init__(self, inp_dim: int, out_dim: int | None = None, freeze: bool = False):
        out_dim = inp_dim if out_dim is None else out_dim
        if inp_dim != out_dim:
            raise ValueError(
                f"Identity actuator requires inp_dim == out_dim, got {inp_dim} != {out_dim}."
            )
        super().__init__(inp_dim=inp_dim, out_dim=out_dim, freeze=freeze)

        self._finilize_init()

    def forward(self, u_t: torch.Tensor, gauge: Gauge | None = None) -> torch.Tensor:
        return super().forward(u_t, gauge)


@register_actuator("linear")
class LinearActuator(Actuator):
    def __init__(
        self,
        inp_dim: int,
        out_dim: int,
        bias: bool = False,
        freeze: bool = False,
        weight: Sequence[Sequence[float]] | None = None,
        offset: Sequence[float] | None = None,
    ):
        super().__init__(inp_dim=inp_dim, out_dim=out_dim, freeze=freeze)
        self.map = nn.Linear(inp_dim, out_dim, bias=bias)

        if weight is not None:
            weight_t = torch.as_tensor(weight, dtype=self.map.weight.dtype)
            if weight_t.shape != self.map.weight.shape:
                raise ValueError(
                    f"Expected weight of shape {tuple(self.map.weight.shape)}, got {tuple(weight_t.shape)}."
                )
            self.map.weight.data.copy_(weight_t)

        if offset is not None:
            if self.map.bias is None:
                raise ValueError("offset requires bias=True for the linear actuator.")
            offset_t = torch.as_tensor(offset, dtype=self.map.bias.dtype)
            if offset_t.shape != self.map.bias.shape:
                raise ValueError(
                    f"Expected offset of shape {tuple(self.map.bias.shape)}, got {tuple(offset_t.shape)}."
                )
            self.map.bias.data.copy_(offset_t)

        self._finilize_init()

    def forward(self, u_t: torch.Tensor, gauge: Gauge | None = None) -> torch.Tensor:
        u_t = self.map(u_t)

        return super().forward(u_t, gauge)
