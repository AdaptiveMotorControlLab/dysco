from __future__ import annotations

import logging
from typing import Dict, TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange

from dysco.data.utils import Trajectory

if TYPE_CHECKING:
    from dysco.data.measure import MeasurementModel
    from dysco.data.mixing import MixingFunction

logger = logging.getLogger(__name__)


class ObserverModel(nn.Module):
    @classmethod
    def make(
        cls,
        mixing_function: dict,
        measurement_model: dict,
        delay_embedding: dict | None = None,
    ) -> ObserverModel:
        # Import lazily to avoid circular imports at module load time.
        from dysco.data.registry import make_measurement_model, make_mixing_function

        return cls(
            mixer=make_mixing_function(**mixing_function),
            measure=make_measurement_model(**measurement_model),
            delay_embedding=delay_embedding,
        )

    def __init__(
        self,
        mixer: MixingFunction,
        measure: MeasurementModel,
        delay_embedding: dict | None = None,
    ):
        super().__init__()
        self.mixer = mixer
        self.measure = measure
        self.delay_embedding = self._resolve_delay_embedding(delay_embedding)

    @property
    def max_lag(self) -> int:
        """Maximum lag in time steps introduced by the observer model."""
        return self.delay_embedding["window_size"] - 1

    @torch.no_grad()
    def prepare(
        self,
        traj: Trajectory,
        split: str = "train",
        fit: bool = True,
    ) -> None:
        """Prepare the observer model before training or evaluation."""
        try:
            device = next(self.parameters()).device
        except StopIteration:
            device = traj.x.device

        t = traj.t.to(device)
        x = traj.x.to(device)

        if fit:
            self.mixer.prepare(t, x)
        signal = self.mixer(t, x)

        self.measure.prepare(t, signal, split=split, fit=fit)

    @torch.no_grad()
    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        split: str = "train",
    ) -> Dict[str, torch.Tensor]:
        """Forward pass of the observer model."""
        idx = batch["idx"]  # (batch,)
        t_p = batch["time"]  # (batch, seq_len + pad_len)
        x_t = batch["padded"]  # (batch, seq_len + pad_len, lat_dim)
        u_t = batch["control"]  # (batch, seq_len, ctrl_dim)

        sig = self.mixer(t_p, x_t)  # (batch, seq_len + pad_len, mix_dim)
        obs = self.measure(
            t_p, sig, idx=idx, split=split
        )  # (batch, num_views, seq_len + pad_len, obs_dim)

        obs = self.delay_embed(obs)

        batch["observed"] = obs  # (batch, num_views, seq_len, obs_dim x num_samples)
        batch["control"] = u_t.unsqueeze(1)  # (batch, 1, seq_len, ctrl_dim)

        return batch

    def delay_embed(self, y: torch.Tensor) -> torch.Tensor:
        window_size = self.delay_embedding["window_size"]
        num_samples = self.delay_embedding["num_samples"]

        if window_size == 1:
            return y

        # We sample *lags* in causal order (lag=0 is current time, increasing lags
        # move further into the past), then map them to indices within the unfold
        # window, which is ordered from oldest -> newest.
        lag_idxs = torch.round(
            torch.linspace(0, window_size - 1, num_samples, device=y.device)
        ).long()

        assert (
            len(set(lag_idxs.tolist())) == num_samples
        ), "Window size is too small for the number of samples requested. Please increase the window size or reduce the number of samples."
        sample_idxs = (window_size - 1) - lag_idxs

        # Create causal delayed embeddings. `unfold(..., step=1)` already aligns the
        # padded observation axis with the current sample after the causal window is
        # formed, so we must not flip the time dimension.
        y_emb = y.unfold(-2, window_size, 1)[
            ..., sample_idxs
        ]  # (num_views, seq_len, obs_dim, num_samples)
        y_emb = rearrange(
            y_emb, "... d w -> ... (d w)"
        )  # (*batch, seq_len, obs_dim x num_samples)

        return y_emb

    def _resolve_delay_embedding(
        self, delay_embedding: Dict | None
    ) -> Dict[str, int | bool]:
        conf = dict(delay_embedding or {})

        enabled = conf.get("enabled", None)
        if enabled is None:
            enabled = (
                int(conf.get("window_size", 1)) > 1
                or int(conf.get("num_samples", 1)) > 1
            )

        if not enabled:
            return {"enabled": False, "window_size": 1, "num_samples": 1}

        window_size = int(conf.get("window_size", 1))
        num_samples = int(conf.get("num_samples", 1))
        if window_size < 1:
            raise ValueError(
                f"delay_embedding.window_size must be >= 1, got {window_size}."
            )
        if num_samples < 1:
            raise ValueError(
                f"delay_embedding.num_samples must be >= 1, got {num_samples}."
            )
        if num_samples > window_size:
            raise ValueError(
                "delay_embedding.num_samples must be <= delay_embedding.window_size "
                f"(got {num_samples} > {window_size})."
            )

        return {
            "enabled": True,
            "window_size": window_size,
            "num_samples": num_samples,
        }
