from abc import ABC, abstractmethod
from math import log
from typing import Dict, Literal

import torch
from einops import rearrange, repeat
from torch import nn

from dysco.data.registry import register_measure


class MeasurementModel(ABC, nn.Module):
    def __init__(self, inp_dim: int):
        super().__init__()
        self.inp_dim = inp_dim

    @torch.no_grad()
    def prepare(
        self,
        time: torch.Tensor,
        traj: torch.Tensor,
        split: str = "train",
        fit: bool = True,
    ) -> None:
        """Prepare the measurement model before training or evaluation."""
        pass

    @abstractmethod
    @torch.no_grad()
    def forward(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
        noise_key: torch.Tensor | None = None,
        split: str = "train",
    ) -> torch.Tensor:
        """Forward pass of the measurement model."""
        raise NotImplementedError("Subclasses must implement the forward method.")


class StochasticMeasurementModel(MeasurementModel):
    def __init__(
        self,
        inp_dim: int,
        num_views: int = 1,
        noise_mode: Literal["quenched", "annealed"] = "annealed",
        noise_seed: int = 0,
    ):
        super().__init__(inp_dim)
        self.num_views = num_views
        self.noise_seed = noise_seed
        self.noise_mode = noise_mode

        assert noise_mode in (
            "quenched",
            "annealed",
        ), "noise_mode must be either 'quenched' or 'annealed'."

        self.cache: Dict[str, torch.Tensor] = {}
        self.cache_dtype = torch.float32

    @property
    def quenched(self) -> bool:
        return self.noise_mode == "quenched"

    @property
    def annealed(self) -> bool:
        return self.noise_mode == "annealed"

    @torch.no_grad()
    def prepare(
        self,
        time: torch.Tensor,
        traj: torch.Tensor,
        split: str = "train",
        fit: bool = True,
    ) -> None:
        """Build the cached noise if `quenched` noise mode for fast lookup.

        Args:
            time: time tensor of shape (toal_seq_len,)
            traj: latent trajectory of shape (total_seq_len, inp_dim)
        """
        if not self.quenched:
            return

        self.cache[split] = self.sample(time, traj).to(
            dtype=self.cache_dtype
        )  # (num_views, tot_seq_len, inp_dim)

    @abstractmethod
    @torch.no_grad()
    def sample(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError("Subclasses must implement sample.")

    @torch.no_grad()
    def forward(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
        idx: torch.Tensor | None = None,
        split: str = "train",
    ) -> torch.Tensor:
        """Apply stochastic measurement to observed states.

        Args:
            t: time tensor of shape (batch, seq_len)
            x_t: observed states tensor of shape (batch, seq_len, inp_dim)
            idx: optional index tensor of shape (batch, seq_len) containing the
                corresponding indices on the full data overview. This is used
                for cache lookup for quenched noise mode.
        Returns:
            Tensor of shape (batch, num_views, seq_len, inp_dim) containing the
                observed measurements.
        """
        if self.annealed:
            # Resample fresh noise at every measurement call
            out = self.sample(t, x_t)
        else:
            # Use indices to access the cached quenched observations
            assert (
                idx is not None
            ), "Index tensor must be provided for quenched noise mode."
            assert (
                split in self.cache
            ), f"No quenched cache prepared for split {split!r}."
            out = self.cache[split][:, idx]  # (num_views, batch, seq_len, inp_dim)

        return rearrange(
            out, "v b s d -> b v s d"
        )  # (batch, num_views, seq_len, inp_dim)


@register_measure(("none", "identity"))
class IdentityMeasure(MeasurementModel):
    def __init__(self, inp_dim: int, **kwargs):
        super().__init__(inp_dim)

    def forward(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
        idx: torch.Tensor | None = None,
        split: str = "train",
    ) -> torch.Tensor:
        """
        Identity measurement function, returns the input as is, with
        a dummy view dimension of size 1 added.
        """
        return x_t.unsqueeze(1)  # (batch, 1, seq_len, inp_dim)


@register_measure("spike")
class SpikeMeasure(StochasticMeasurementModel):
    def __init__(
        self,
        inp_dim: int,  # Visible dimension
        dt: float,  # Time step in seconds
        min_firing_rate: float = 3.0,  # Hz
        max_firing_rate: float = 30.0,  # Hz
        rectification: Literal["exp", "relu"] = "exp",
        avg_samples: int = 1,
        num_views: int = 1,
        noise_mode: Literal["quenched", "annealed"] = "annealed",
        noise_seed: int = 0,
    ):
        """
        Spike-based measurement function that converts continuous latent variables
        into spike trains using a non-homogeneous Poisson process.

        Args:
            inp_dim (int): Dimension of the input signal.
            dt (float): Time step in seconds.
            min_firing_rate (float): Minimum firing rate in Hz.
            max_firing_rate (float): Maximum firing rate in Hz.
            rectification (str): Rectification function to use for firing rate computation.
                Options are "exp" for exponential and "relu" for ReLU.
            avg_samples (int): Number of samples to average over when computing output
                bin counts. If greater than 1, the output will be averaged over multiple
                Poisson samples to reduce variability.
            num_views (int): Number of independent views to generate. If greater than 1, the
                output will have shape (num_views, seq_len, out_dim) with independent
                Poisson samples for each view.
            noise_mode (str): Whether to re-sample noise every time ("resample") or use
                deterministic per-time-point noise realizations ("quenched").
            noise_seed (int): Base seed used to derive deterministic quenched generators.
        """
        super().__init__(
            inp_dim,
            num_views=num_views,
            noise_mode=noise_mode,
            noise_seed=noise_seed,
        )

        self.dt = dt
        self.avg_samples = avg_samples
        self.rectification = rectification
        self.min_firing_rate = min_firing_rate
        self.max_firing_rate = max_firing_rate

        match rectification:
            case "exp":
                self.min_fr = log(min_firing_rate)
                self.max_fr = log(max_firing_rate)
                self.fr_fn = torch.exp
            case "relu":
                self.min_fr = min_firing_rate
                self.max_fr = max_firing_rate
                self.fr_fn = torch.relu
            case _:
                raise ValueError(f"Invalid rectification function: {rectification}")

        self.m = nn.Buffer(torch.zeros(inp_dim))
        self.q = nn.Buffer(torch.zeros(inp_dim))

    @torch.no_grad()
    def prepare(
        self,
        t: torch.Tensor,
        signal: torch.Tensor,
        split: str = "train",
        fit: bool = True,
    ) -> None:
        """Inspect trajectory variability to map firing rates to the target range."""
        if fit:
            data_min = torch.quantile(signal, 0.05, dim=0)
            data_max = torch.quantile(signal, 0.95, dim=0)

            self.m.copy_((self.max_fr - self.min_fr) / (data_max - data_min + 1e-6))
            self.q.copy_(self.max_fr - self.m * data_max)

        return super().prepare(t, signal, split=split, fit=fit)

    def sample(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
    ) -> torch.Tensor:
        x_t = repeat(x_t, "... -> v ...", v=self.num_views)
        fr = self.fr_fn(self.m * x_t + self.q)
        lam = fr * self.dt * self.avg_samples
        return torch.poisson(lam) / self.avg_samples


@register_measure("gaussian")
class GaussianMeasure(StochasticMeasurementModel):
    def __init__(
        self,
        inp_dim: int,
        sigma: float,
        num_views: int = 1,
        noise_mode: Literal["quenched", "annealed"] = "annealed",
        noise_seed: int = 0,
        standardize: bool = False,
    ):
        super().__init__(
            inp_dim,
            num_views=num_views,
            noise_mode=noise_mode,
            noise_seed=noise_seed,
        )
        self.standardize = standardize
        self.sigma = nn.Buffer(torch.tensor(float(sigma)))

        self.mu = nn.Buffer(torch.zeros(inp_dim))
        self.sig = nn.Buffer(torch.ones(inp_dim))

    @torch.no_grad()
    def prepare(
        self,
        t: torch.Tensor,
        signal: torch.Tensor,
        split: str = "train",
        fit: bool = True,
    ) -> None:
        """Inspect trajectory variability to map firing rates to the target range."""
        if fit:
            mu = signal.mean(dim=0)
            sig = signal.std(dim=0) + 1e-6

            self.mu.copy_(mu)
            self.sig.copy_(sig)

        return super().prepare(t, signal, split=split, fit=fit)

    def sample(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
    ) -> torch.Tensor:
        if self.standardize:
            x_t = (x_t - self.mu) / self.sig

        x_t = repeat(x_t, "... -> v ...", v=self.num_views)
        eps = torch.randn_like(x_t) * self.sigma
        return x_t + eps
