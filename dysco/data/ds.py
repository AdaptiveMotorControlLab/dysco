from __future__ import annotations

import glob
import logging
from abc import ABC, abstractmethod
from bisect import bisect_right
from itertools import combinations_with_replacement
from os.path import join
from typing import Callable, Dict, List, Literal, Sequence, Tuple, TYPE_CHECKING

import torch
from torch.utils.data import Dataset
from torchdiffeq import odeint

from dysco.data.registry import register_dyn_system
from dysco.data.utils import apply_boundary, sdeint, Trajectory

if TYPE_CHECKING:
    pass

# Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class DynamicalSystem(ABC):
    def __init__(self, n_dim: int) -> None:
        super().__init__()
        self.n_dim = n_dim

    @torch.no_grad()
    def integrate(
        self,
        z_0: torch.Tensor,
        time: torch.Tensor,
        noise: float
        | Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        | None = None,
        forcing: Callable[[torch.Tensor], torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Integrate the dynamical system from initial state z_0 over the given time points.

        Args:
            z_0: Initial state tensor of shape (n_dim,)
            time: Time points tensor of shape (seq_len,)
            noise: Optional standard deviation of the SDE noise, or a callable diffusion function g(t, z).
            forcing: Optional forcing term to be added to the intrinsic dynamics. If provided, it should be a
                function that takes time tensor as input and returns a tensor of shape (n_dim,).
            **kwargs: Additional keyword arguments to be passed to the ODE solver or SDE integrator.

        Returns:
            Tensor of shape (seq_len, n_dim) containing the integrated trajectory of the system.
        """
        dyn = self.rhs if forcing is None else lambda t, z: self.rhs(t, z) + forcing(t)
        boundary = kwargs.pop("boundary", None)
        if noise is not None:
            return sdeint(dyn, noise, z_0, time, boundary=boundary, **kwargs)

        z_t: torch.Tensor = odeint(dyn, z_0, time, **kwargs)  # type: ignore
        if boundary is not None:
            z_t = torch.stack([apply_boundary(z, boundary) for z in z_t])
        return z_t

    @abstractmethod
    @torch.no_grad()
    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """
        Define the right-hand side of the ODE system to be solved.
        """
        raise NotImplementedError("rhs method must be implemented by subclasses.")

    @property
    @abstractmethod
    def true_coeff(self) -> torch.Tensor:
        """
        Return the true coefficients of the dynamical system.
        """
        raise NotImplementedError(
            "true_coeff property must be implemented by subclasses."
        )


class TrajectoryDataset(Dataset):
    def __init__(
        self,
        root: str,
        seq_len: int,
        pattern: str = "*.pt",
        sort_files: bool = True,
        strict: bool = True,
        pad_len: int = 0,
    ):
        super().__init__()

        self.root = root
        self.seq_len = seq_len
        self.pad_len = pad_len

        paths = glob.glob(join(root, pattern))
        if sort_files:
            paths = sorted(paths)

        logger.info(
            f"Found {len(paths)} trajectory files in {root} matching {pattern!r}."
        )
        logger.debug(f"Trajectory files: {paths}")

        if not paths:
            raise FileNotFoundError(
                f"No trajectory files found in {root} matching {pattern!r}"
            )

        n_windows: List[int] = []
        self.traj: List[Trajectory] = []

        for path in paths:
            # Load precomputed data
            # Always materialize trajectory tensors on CPU.
            data: Dict[str, torch.Tensor] = torch.load(path, map_location="cpu")

            traj = Trajectory(
                path=path,
                t_0=data["t_0"],
                x_0=data["x_0"],
                t=data["t"],
                x=data["x"],
                f=data["f"],
                u=data.get("u"),  # type: ignore
            )

            if not torch.isfinite(traj.x).all():
                raise ValueError(
                    f"Non-finite values found in trajectory data at {path}."
                )

            win_len = traj.n_steps - (seq_len + self.pad_len) + 1
            if win_len <= 0 and strict:
                raise ValueError(
                    f"Trajectory in {path} is too short for seq_len={seq_len}."
                )

            self.traj.append(traj)
            n_windows.append(win_len)

        if len(self.traj) < len(paths):
            logger.warning(
                f"Some trajectories in {root} were too short for seq_len={seq_len} and have been skipped."
            )
        if not self.traj:
            raise ValueError(
                f"No valid trajectories found in {root} for seq_len={seq_len}."
            )

        self.cum_windows: List[int] = (
            torch.tensor(n_windows, dtype=torch.long).cumsum(0).tolist()
        )

        logger.info(f"Loaded {len(self.traj)} trajectories data from {root}.")

    def __len__(self) -> int:
        return self.cum_windows[-1]

    def __getitem__(
        self,
        idx: int | torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        idx = torch.tensor(idx)
        traj_idx, time_idx = self._locate(idx)

        traj = self.traj[traj_idx]
        seq = slice(time_idx, time_idx + self.seq_len)
        x = traj.x[seq]
        t = traj.t[seq]
        f = traj.f[seq]
        u = traj.u[seq]  # type: ignore

        pad_l = self.pad_len // 2
        seq_p = slice(time_idx - pad_l, time_idx + pad_l + self.seq_len)

        p = traj.x[seq_p]

        idx = self._unravel(idx)
        i = torch.tensor(time_idx)
        j = torch.tensor(traj_idx)
        return {
            "idx": idx,  # (seq_len,)
            "time_idx": i,
            "traj_idx": j,
            "time": t,  # (seq_len,)
            "field": f,  # (seq_len, lat_dim)
            "latent": x,  # (seq_len, lat_dim)
            "padded": p,  # (seq_len + pad_len, lat_dim)
            "control": u,  # (seq_len, ctrl_dim)
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"root={self.root!r}, seq_len={self.seq_len}, "
            f"n_traj={len(self.traj)}, n_samples={len(self)})"
        )

    def _locate(self, idx: int | torch.Tensor) -> Tuple[int, int]:
        """Given global (window) index idx, returns the traj and time
        indicee corresponding to the local trajectory.
        """
        traj_idx = bisect_right(self.cum_windows, idx)
        win_init = 0 if traj_idx == 0 else self.cum_windows[traj_idx - 1]
        time_idx = int(idx) - win_init + self.pad_len // 2
        return traj_idx, time_idx

    def _unravel(self, idx: int | torch.Tensor) -> torch.Tensor:
        """Given global (window) index idx, returns the tensor of global
        indices (for the overview) that represent the sequence slice.

        Args:
            idx: global index of shape (1,)

        Return:
            idxs: tensor of shape (seq_len,) containing the global
            indices corresponding to the sequence slice.
        """
        idx = torch.as_tensor(idx, dtype=torch.long)
        return torch.arange(idx, idx + self.seq_len)

    @property
    def overview(self) -> Trajectory:
        """Return an overview trajectory containing all trajectories concatenated together."""
        return Trajectory(
            path="overview",
            t_0=torch.stack([torch.as_tensor(traj.t_0) for traj in self.traj]),
            x_0=torch.stack([torch.as_tensor(traj.x_0) for traj in self.traj]),
            t=torch.cat([traj.t for traj in self.traj], dim=0),
            x=torch.cat([traj.x for traj in self.traj], dim=0),
            f=torch.cat([traj.f for traj in self.traj], dim=0),
            u=torch.cat([traj.u for traj in self.traj], dim=0),
        )


@register_dyn_system("linear")
class Linear(DynamicalSystem):
    def __init__(
        self,
        n_dim: int = 2,
        scale: float = 1.0,
        seed: int | None = None,
    ):
        super().__init__(n_dim=n_dim)

        self.seed = seed
        self.n_dim = n_dim

        if self.seed is not None:
            torch.manual_seed(self.seed)

        # Generate a random orthogonal matrix using QR decomposition
        m = torch.randn((self.n_dim, self.n_dim), dtype=torch.float32)
        self.A = scale * (m - m.T)  # Make it skew-symmetric for stability

    def rhs(self, t: float, z_t: torch.Tensor) -> torch.Tensor:
        rhs = z_t @ self.A.T

        return rhs

    def __repr__(self):
        return f"RandomLinear(A={self.A}, seed={self.seed})\ndz/dt = A @ z"


@register_dyn_system("duffing")
class Duffing(DynamicalSystem):
    def __init__(
        self,
        alpha: float = -1.0,
        beta: float = 1.0,
        delta: float = 0.3,
    ):
        self.alpha = alpha
        self.beta = beta
        self.delta = delta

        super().__init__(n_dim=2)

    @property
    def true_coeff(self) -> torch.Tensor:
        # Coefficient in the polynomial basis of order 3
        # The coefficients are:
        # {1, x_0, x_1, x_0^2, x_0*x_1, x_1^2, x_0^3, x_0^2*x_1, x_0*x_1^2, x_1^3}
        coeff = torch.tensor(
            [
                [0, 0],  # bias
                [0, -self.alpha],  # x0
                [1, -self.delta],  # x1
                [0, 0],  # x0^2
                [0, 0],  # x0 * x1
                [0, 0],  # x1^2
                [0, -self.beta],  # x0^3
                [0, 0],  # x0^2 * x1
                [0, 0],  # x0 * x1^2
                [0, 0],  # x1^3
            ],
            dtype=torch.float32,
        )
        return coeff

    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        x, v = z_t.unbind(dim=-1)
        dxdt = v
        dvdt = -self.delta * v - self.alpha * x - self.beta * x**3
        rhs = torch.stack((dxdt, dvdt), dim=-1)
        return rhs

    def __repr__(self):
        # Write the Duffing system of equations
        return (
            f"Duffing(alpha={self.alpha}, beta={self.beta}, delta={self.delta})\n"
            "dx/dt = v\n"
            "dv/dt = -delta * v - alpha * x - beta * x**3"
        )


@register_dyn_system("lorenz")
class Lorenz(DynamicalSystem):
    def __init__(
        self,
        rho: float = 28.0,
        beta: float = 2.667,
        sigma: float = 10.0,
    ):
        self.rho = rho
        self.beta = beta
        self.sigma = sigma

        super().__init__(n_dim=3)

    @property
    def true_coeff(self) -> torch.Tensor:
        # Coefficient in the polynomial basis
        coeff = torch.tensor(
            [
                [0, 0, 0],  # bias
                [-self.sigma, self.rho, 0],  # x0
                [+self.sigma, -1, 0],  # x1
                [0, 0, -self.beta],  # x2
                [0, 0, 0],  # x0^2
                [0, 0, 1],  # x0 * x1
                [0, -1, 0],  # x0 * x2
                [0, 0, 0],  # x1 * x1
                [0, 0, 0],  # x1 * x2
                [0, 0, 0],  # x2 * x2
            ],
            dtype=torch.float32,
        )
        return coeff

    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        x, y, z = z_t.unbind(dim=-1)
        dxdt = self.sigma * (y - x)
        dydt = x * (self.rho - z) - y
        dzdt = x * y - self.beta * z
        rhs = torch.stack((dxdt, dydt, dzdt), dim=-1)
        return rhs

    def __repr__(self):
        # Write the Lorenz system of equations
        return f"Lorenz(sigma={self.sigma}, rho={self.rho}, beta={self.beta})\ndx/dt = sigma * (y - x)\ndy/dt = x * (rho - z) - y\ndz/dt = x * y - beta * z"


@register_dyn_system("van-der-pol")
class VanDerPol(DynamicalSystem):
    def __init__(self, mu: float = 1.0):
        self.mu = mu

        super().__init__(n_dim=2)

    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        x, y = z_t.unbind(dim=-1)
        dxdt = y
        dydt = self.mu * (1 - x**2) * y - x

        rhs = torch.stack((dxdt, dydt), dim=-1)
        return rhs

    @property
    def true_coeff(self) -> torch.Tensor:
        # Coefficient in the polynomial basis of order 3
        # The coefficients are:
        # {1, x_0, x_1, x_0**2, x_0*x_1, x_1**2, x_0**3, x_0**2*x_1, x_0*x_1**2, x_1**3}
        coeff = torch.tensor(
            [
                [0, 0],  # bias
                [0, -1],  # x0
                [1, self.mu],  # x1
                [0, 0],  # x0^2
                [0, 0],  # x0 * x1
                [0, 0],  # x1^2
                [0, 0],  # x0^3
                [0, -self.mu],  # x0^2 * x1
                [0, 0],  # x0 * x1^2
                [0, 0],  # x1^3
            ],
            dtype=torch.float32,
        )
        return coeff

    def __repr__(self):
        # Write the Van der Pol system of equations
        return f"VanDerPol(mu={self.mu})\ndx/dt = y\ndy/dt = mu * (1 - x**2) * y - x"


@register_dyn_system("lotka-volterra")
class LotkaVolterra(DynamicalSystem):
    def __init__(
        self,
        alpha: float = 0.667,
        beta: float = 1.333,
        delta: float = 1.0,
        gamma: float = 1.0,
    ):
        self.alpha = alpha
        self.beta = beta
        self.delta = delta
        self.gamma = gamma

        super().__init__(n_dim=2)

    @property
    def true_coeff(self) -> torch.Tensor:
        # Coefficient in the polynomial basis
        coeff = torch.tensor(
            [
                [0, 0],  # bias
                [self.alpha, 0],  # x0
                [0, -self.gamma],  # x1
                [0, 0],  # x0^2
                [-self.beta, self.delta],  # x0 * x1
                [0, 0],  # x1^2
            ],
            dtype=torch.float32,
        )
        return coeff

    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        x, y = z_t.unbind(dim=-1)
        dxdt = +self.alpha * x - self.beta * x * y
        dydt = -self.gamma * y + self.delta * x * y

        rhs = torch.stack((dxdt, dydt), dim=-1)
        return rhs

    def __repr__(self):
        # Write the Lotka-Volterra system of equations
        return f"LotkaVolterra(alpha={self.alpha}, beta={self.beta}, delta={self.delta}, gamma={self.gamma})\ndx/dt = alpha * x - beta * x * y\ndy/dt = delta * x * y - gamma * y"


@register_dyn_system("thomas")
class Thomas(DynamicalSystem):
    def __init__(self, b: float = 0.21):
        self.b = b

        super().__init__(n_dim=3)

    @property
    def true_coeff(self) -> torch.Tensor:
        coeff = torch.tensor(
            [
                [0, 0, 0],  # bias
                [-self.b, 0, 0],  # x0
                [0, -self.b, 0],  # x1
                [0, 0, -self.b],  # x2
                [0, 0, 0],  # cos(x0)
                [0, 0, 0],  # cos(x1)
                [0, 0, 0],  # cos(x2)
                [0, 0, 1],  # sin(x0) -> dz/dt
                [1, 0, 0],  # sin(x1) -> dx/dt
                [0, 1, 0],  # sin(x2) -> dy/dt
            ],
            dtype=torch.float32,
        )
        return coeff

    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        x, y, z = z_t.unbind(dim=-1)

        dxdt = torch.sin(y) - self.b * x
        dydt = torch.sin(z) - self.b * y
        dzdt = torch.sin(x) - self.b * z

        rhs = torch.stack((dxdt, dydt, dzdt), dim=-1)
        return rhs

    def __repr__(self):
        # Write the Thomas system of equations
        return f"Thomas(b={self.b})\ndx/dt = sin(y) - b * x\ndy/dt = sin(z) - b * y\ndz/dt = sin(x) - b * z"


@register_dyn_system("fitzhugh-nagumo")
class FitzHughNagumo(DynamicalSystem):
    def __init__(
        self,
        a: float = 0.7,
        b: float = 0.8,
        tau: float = 12.5,
    ):
        self.a = a
        self.b = b
        self.tau = tau

        super().__init__(n_dim=2)

    @property
    def true_coeff(self) -> torch.Tensor:
        # Coefficient in the polynomial basis of order 3
        # The coefficients are:
        # {1, x_0, x_1, x_0^2, x_0*x_1, x_1^2, x_0^3, x_0^2*x_1, x_0*x_1^2, x_1^3}
        coeff = torch.tensor(
            [
                [0, 0],  # bias
                [1, self.a / self.tau],  # x0
                [-1, -self.b / self.tau],  # x1
                [0, 0],  # x0^2
                [0, 0],  # x0 * x1
                [0, 0],  # x1^2
                [-1 / 3, 0],  # x0^3
                [0, 0],  # x0^2 * x1
                [0, 0],  # x0 * x1^2
                [0, 0],  # x1^3
            ],
            dtype=torch.float32,
        )
        return coeff

    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        v, w = z_t.unbind(dim=-1)

        dvdt = v - (v**3) / 3 - w
        dwdt = (v + self.a - self.b * w) / self.tau

        rhs = torch.stack((dvdt, dwdt), dim=-1)
        return rhs

    def __repr__(self):
        # Write the FitzHugh-Nagumo system of equations
        return f"FitzHughNagumo(a={self.a}, b={self.b}, tau={self.tau})\ndv/dt = v - (v**3) / 3 - w\ndw/dt = (v + a - b * w) / tau"


@register_dyn_system("hindmarsh-rose")
class HindmarshRose(DynamicalSystem):
    def __init__(
        self,
        a: float = 1.0,
        b: float = 3.0,
        c: float = 1.0,
        d: float = 5.0,
        r: float = 0.006,
        s: float = 4.0,
        x_rest: float = -1.6,
    ):
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.r = r
        self.s = s
        self.x_rest = x_rest

        super().__init__(n_dim=3)

    def true_coeff(self) -> torch.Tensor:
        # Coefficient in the polynomial basis of order 3
        # The coefficients are:
        # {1, x_0, x_1, x_2, x_0^2, x_0*x_1, x_0*x_2, x_1^2, x_1*x_2, x_2^2, x_0^3, x_0^2*x_1, x_0^2*x_2, x_0*x_1^2, x_0*x_1*x_2, x_0*x_2^2, x_1^3, x_1^2*x_2, x_1*x_2^2, x_2^3}
        coeff = torch.tensor(
            [
                [0, self.c, -self.r * self.s * self.x_rest],  # bias
                [0, 0, self.r * self.s],  # x0
                [1, -1, 0],  # x1
                [-1, 0, -1],  # x2
                [self.b, -self.d, 0],  # x0^2
                [0, 0, 0],  # x0 * x1
                [0, 0, 0],  # x0 * x2
                [0, 0, 0],  # x1^2
                [0, 0, 0],  # x1 * x2
                [0, 0, 0],  # x2^2
                [-self.a, 0, 0],  # x0^3
                [0, 0, 0],  # x0^2 * x1
                [0, 0, 0],  # x0^2 * x2
                [0, 0, 0],  # x0 * x1^2
                [0, 0, 0],  # x0 * x1 * x2
                [0, 0, 0],  # x0 * x2^2
                [0, 0, 0],  # x1^3
                [0, 0, 0],  # x1^2 * x2
                [0, 0, 0],  # x1 * x2^2
                [0, 0, 0],  # x2^3
            ],
            dtype=torch.float32,
        )
        return coeff

    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        x, y, z = z_t.unbind(dim=-1)

        dxdt = (
            y - self.a * x**3 + self.b * x**2 - z
        )  # + I_external = control signal
        dydt = self.c - self.d * x**2 - y
        dzdt = self.r * (self.s * (x - self.x_rest) - z)

        rhs = torch.stack((dxdt, dydt, dzdt), dim=-1)
        return rhs

    def __repr__(self):
        # Write the Hindmarsh-Rose system of equations
        return (
            f"HindmarshRose(a={self.a}, b={self.b}, c={self.c}, d={self.d}, r={self.r}, s={self.s}, x_rest={self.x_rest})\n"
            f"dx/dt = y - a * x**3 + b * x**2 - z (+ I_ext)\n"
            f"dy/dt = c - d * x**2 - y\n"
            f"dz/dt = r * [s * (x - x_rest) - z]"
        )


@register_dyn_system("stuart-landau")
class StuartLandau(DynamicalSystem):
    def __init__(
        self,
        mu: float = 1.0,
        omega: float = 1.0,
    ):
        self.mu = mu
        self.omega = omega

        super().__init__(n_dim=2)

    @property
    def true_coeff(self) -> torch.Tensor:
        # Basis:
        # {1, x, y, x^2, x*y, y^2, x^3, x^2*y, x*y^2, y^3}
        coeff = torch.tensor(
            [
                [0.0, 0.0],  # 1
                [self.mu, self.omega],  # x
                [-self.omega, self.mu],  # y
                [0.0, 0.0],  # x^2
                [0.0, 0.0],  # x*y
                [0.0, 0.0],  # y^2
                [-1.0, 0.0],  # x^3
                [0.0, -1.0],  # x^2*y
                [-1.0, 0.0],  # x*y^2
                [0.0, -1.0],  # y^3
            ],
            dtype=torch.float32,
        )

        return coeff

    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        x, y = z_t.unbind(dim=-1)

        r2 = x**2 + y**2
        dxdt = self.mu * x - self.omega * y - r2 * x
        dydt = self.omega * x + self.mu * y - r2 * y

        rhs = torch.stack((dxdt, dydt), dim=-1)
        return rhs

    def __repr__(self):
        # Write the Stuart-Landau system of equations
        return f"StuartLandau(mu={self.mu}, omega={self.omega})\ndx/dt = mu * x - omega * y - (x**2 + y**2) * x\ndy/dt = omega * x + mu * y - (x**2 + y**2) * y"


@register_dyn_system("winner-take-all")
class WinnerTakeAll(DynamicalSystem):
    def __init__(
        self,
        n_dim: int = 2,
        scale: float = 1.0,
        interaction: Literal["uniform", "random"] = "uniform",
        carrying_capacity: float | Sequence[float] | Literal["random"] = 1.0,
        capacity_range: tuple[float, float] = (0.5, 1.5),
        seed: int | None = None,
    ):
        super().__init__(n_dim=n_dim)

        self.n_dim = n_dim
        self.seed = seed
        gen = torch.Generator().manual_seed(seed) if seed is not None else None

        match interaction:
            case "uniform":
                # Uniform positive interactions between different units
                mat = torch.ones((self.n_dim, self.n_dim))
            case "random":
                rand_kwargs = {"generator": gen} if gen is not None else {}
                mat = torch.rand((self.n_dim, self.n_dim), **rand_kwargs)  # type: ignore
            case _:
                raise ValueError(f"Invalid interaction type: {interaction!r}")
        mat.fill_diagonal_(0.0)
        self.A = mat * scale
        self.k = self._resolve_carrying_capacity(carrying_capacity, capacity_range, gen)

    def _resolve_carrying_capacity(
        self,
        carrying_capacity: float | Sequence[float] | Literal["random"],
        capacity_range: tuple[float, float],
        gen: torch.Generator | None,
    ) -> torch.Tensor:
        lo, hi = capacity_range
        if lo > hi:
            raise ValueError(
                f"capacity_range must satisfy low <= high, got {capacity_range}."
            )

        if carrying_capacity == "random":
            rand_kwargs = {"generator": gen} if gen is not None else {}
            k = torch.empty(self.n_dim, dtype=torch.float32).uniform_(
                lo, hi, **rand_kwargs
            )
        else:
            k = torch.as_tensor(carrying_capacity, dtype=torch.float32)
            if k.ndim == 0:
                k = k.expand(self.n_dim).clone()
            elif k.shape != (self.n_dim,):
                raise ValueError(
                    f"Expected carrying_capacity of shape ({self.n_dim},), got {tuple(k.shape)}."
                )

        if (k < 0).any():
            raise ValueError("carrying_capacity must be non-negative for all channels.")

        return k

    @property
    def true_coeff(self) -> torch.Tensor:
        # Coefficient in the polynomial basis of order 2
        # The coefficients are:
        # {1, x_0, x_1, ..., x_{n-1}, x_0^2, x_0*x_1, ..., x_{n-1}^2}
        quad_dim = self.n_dim * (self.n_dim + 1) // 2
        coeff = torch.zeros(
            (1 + self.n_dim + quad_dim, self.n_dim), dtype=torch.float32
        )
        for i in range(self.n_dim):
            coeff[1 + i, i] = self.k[i]  # Linear term

        row = 1 + self.n_dim
        for j in range(self.n_dim):
            for k in range(j, self.n_dim):
                if j == k:
                    coeff[row, j] = -1.0 - self.A[j, j]
                else:
                    coeff[row, j] = -self.A[j, k]
                    coeff[row, k] = -self.A[k, j]
                row += 1
        return coeff

    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        # Winner-take-all dynamics with multiplicative interactions
        interaction = z_t @ self.A.T  # Add here external input if needed
        dzdt = z_t * (self.k - z_t) - z_t * interaction
        return dzdt

    def __repr__(self):
        return (
            f"WinnerTakeAll(A={self.A}, k={self.k})\ndz/dt = z * (k - z) - z * (A @ z)"
        )


@register_dyn_system(("winner-take-all-cubic", "cubic-winner-take-all"))
class CubicWinnerTakeAll(WinnerTakeAll):
    @staticmethod
    def _poly_order3_exponents(n_dim: int) -> list[tuple[int, ...]]:
        exponents: list[tuple[int, ...]] = []
        for terms in combinations_with_replacement(range(n_dim + 1), r=3):
            exp = [0] * n_dim
            for term in terms:
                if term > 0:
                    exp[term - 1] += 1
            exponents.append(tuple(exp))
        return exponents

    @property
    def true_coeff(self) -> torch.Tensor:
        exponents = self._poly_order3_exponents(self.n_dim)
        coeff = torch.zeros((len(exponents), self.n_dim), dtype=torch.float32)
        row_map = {exp: row for row, exp in enumerate(exponents)}

        for i in range(self.n_dim):
            linear = [0] * self.n_dim
            linear[i] = 1
            coeff[row_map[tuple(linear)], i] = self.k[i]

            self_cubic = [0] * self.n_dim
            self_cubic[i] = 3
            coeff[row_map[tuple(self_cubic)], i] = -1.0

            for j in range(self.n_dim):
                if i == j or self.A[i, j] == 0:
                    continue
                cross_cubic = [0] * self.n_dim
                cross_cubic[i] = 1
                cross_cubic[j] = 2
                coeff[row_map[tuple(cross_cubic)], i] = -self.A[i, j]

        return coeff

    def rhs(self, t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        z2_t = z_t.square()
        interaction = z2_t @ self.A.T
        dzdt = z_t * (self.k - z2_t) - z_t * interaction
        return dzdt

    def __repr__(self):
        return f"CubicWinnerTakeAll(A={self.A}, k={self.k})\ndz/dt = z * (k - z^2) - z * (A @ z^2)"


@register_dyn_system("heteroclinic-competition")
class HeteroclinicCompetition(DynamicalSystem):
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
    ):
        super().__init__(n_dim=3)

        self.alpha = alpha
        self.beta = beta

    def true_coeff(self) -> torch.Tensor:
        # Coefficient in the polynomial basis of order 2
        # The coefficients are:
        # {1, x_0, x_1, x_2, x_0^2, x_0*x_1, x_0*x_2, x_1^2, x_1*x_2, x_2^2}
        coeff = torch.tensor(
            [
                [0, 0, 0],  # bias
                [1, 0, 0],  # x0
                [0, 1, 0],  # x1
                [0, 0, 1],  # x2
                [-1, -self.alpha, -self.beta],  # x0^2
                [0, 0, 0],  # x0 * x1
                [0, -self.alpha, -self.beta],  # x0 * x2
                [-1, -self.alpha, -self.beta],  # x1^2
                [0, -self.alpha, -self.beta],  # x1 * x2
                [-1, -self.alpha, -self.beta],  # x2^2
            ],
            dtype=torch.float32,
        )
        return coeff

    def rhs(self, t: float, z_t: torch.Tensor) -> torch.Tensor:
        x, y, z = z_t.unbind(dim=-1)

        dxdt = x * (1 - x - self.alpha * y - self.beta * z)
        dydt = y * (1 - y - self.alpha * z - self.beta * x)
        dzdt = z * (1 - z - self.alpha * x - self.beta * y)

        rhs = torch.stack((dxdt, dydt, dzdt), dim=-1)
        return rhs

    def __repr__(self):
        return f"HeteroclinicCompetition(alpha={self.alpha}, beta={self.beta})\ndx/dt = x * (1 - x - alpha * y - beta * z)\ndy/dt = y * (1 - y - alpha * z - beta * x)\ndz/dt = z * (1 - z - alpha * x - beta * y)"


@register_dyn_system("potential-gradient")
class PotentialGradient(DynamicalSystem):
    def __init__(
        self,
        kappa: float = 1.0,
        gamma: float = 1.0,
    ):
        super().__init__(n_dim=2)

        self.kappa = kappa
        self.gamma = gamma

    @property
    def true_coeff(self) -> torch.Tensor:
        # Coefficient in the polynomial basis of order 3
        # The coefficients are:
        # {1, x_0, x_1, x_0^2, x_0*x_1, x_1^2, x_0^3, x_0^2*x_1, x_0*x_1^2, x_1^3}
        coeff = torch.tensor(
            [
                [0, 0],  # bias
                [+self.gamma, +self.kappa],  # x0
                [+self.kappa, -self.gamma],  # x1
                [0, 0],  # x0^2
                [0, 0],  # x0 * x1
                [0, 0],  # x1^2
                [-self.gamma, -self.kappa],  # x0^3
                [0, 0],  # x0^2 * x1
                [0, 0],  # x0 * x1^2
                [0, 0],  # x1^3
            ],
            dtype=torch.float32,
        )
        return coeff

    def rhs(self, t: float, z_t: torch.Tensor) -> torch.Tensor:
        x, y = z_t.unbind(dim=-1)

        dVdx = x * (x**2 - 1.0)
        dVdy = y

        dxdt = -self.gamma * dVdx + self.kappa * dVdy
        dydt = -self.gamma * dVdy - self.kappa * dVdx

        rhs = torch.stack((dxdt, dydt), dim=-1)
        return rhs

    def __repr__(self):
        return f"PotentialGradient(kappa={self.kappa}, gamma={self.gamma})\ndx/dt = -gamma * x * (x**2 - 1) + self.kappa * y\ndy/dt = -gamma * y - kappa * x * (x**2 - 1)"
