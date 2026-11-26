from __future__ import annotations

import logging
import os
from typing import Dict, List, Tuple, TYPE_CHECKING

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader

from dysco.data.control import Actuator, ControlGenerator, ControlSignal
from dysco.data.ds import DynamicalSystem, TrajectoryDataset
from dysco.data.registry import (
    make_actuator,
    make_control_generator,
    make_dynamical_system,
)

if TYPE_CHECKING:
    pass

# Setup logging
logger = logging.getLogger(__name__)


class LatentDM(LightningDataModule):
    @classmethod
    def load_from_checkpoint(
        cls,
        ckpt_path: str,
        config: dict,
        **kwargs,
    ) -> "LatentDM":
        obj = super().load_from_checkpoint(ckpt_path, **config["dataset"], **kwargs)

        state_dict = torch.load(ckpt_path, map_location="cpu")["LatentDM"]
        obj.load_state_dict(state_dict)

        return obj

    @classmethod
    def from_config(cls, config: Dict, **kwargs) -> "LatentDM":
        return cls(**config["dataset"], **kwargs)

    def __init__(
        self,
        root_dir: str,
        sys_config: Dict,
        data_config: Dict,
        recompute: bool = False,
    ) -> None:
        """DataModule for latent dynamical systems.

        Args:
            root_dir (str): Root directory to store/load trajectory data.
            sys_config (Dict): Configuration for the dynamical system.
            data_config (Dict): Configuration for training and validation data.
            recompute (bool): If True, recompute trajectory data even if it exists.
        """
        super().__init__()

        self.root_dir = root_dir
        self.recompute = recompute
        self.data_config = data_config
        self.system_config = sys_config

        self.save_hyperparameters()

    def prepare_data(self) -> None:
        # Get the latent dynamical system class
        ds = make_dynamical_system(**self.system_config)

        # Compute the latent dynamical systems data if not already
        # available for both the training and validation sets
        for split in ("train", "val"):
            conf = self.data_config[split]
            self._generate_trajectory_file(
                ds=ds,
                root_dir=self.root_dir,
                split=split,
                recompute=self.recompute,
                **conf["generate"],
            )

    def setup(self, stage: str | None = None) -> None:
        root = self.root_dir
        match stage:
            case "fit" | None:
                self.train_dataset = TrajectoryDataset(
                    root, **self.data_config["train"]["traj"]
                )
                self.val_dataset = TrajectoryDataset(
                    root,
                    **self.data_config["val"]["traj"],
                )
            case "test":
                self.test_dataset = TrajectoryDataset(
                    root,
                    **self.data_config["test"]["traj"],
                )

    def train_dataloader(self):
        kwargs = self.data_config["train"].get("loader", {})
        return DataLoader(self.train_dataset, **kwargs)

    def val_dataloader(self):
        kwargs = self.data_config["val"].get("loader", {})
        return DataLoader(self.val_dataset, **kwargs)

    def test_dataloader(self):
        kwargs = self.data_config["test"].get("loader", {})
        return DataLoader(self.test_dataset, **kwargs)

    def _generate_trajectory_file(
        self,
        ds: DynamicalSystem,
        x0: List[Tuple[float, ...]],
        dt: float = 0.01,
        t0: float = 0.0,
        root_dir: str = ".",
        split: str = "train",
        recompute: bool = False,
        warmup: int = 0,
        num_steps: int = 256,
        noise: float | None = None,
        odeint_kw: Dict | None = None,
        control: Dict | None = None,
        **kwargs,
    ) -> None:
        """
        Generate and save trajectory data files for a given dynamical system.

        Args:
            ds (DynamicalSystem): The dynamical system to generate trajectories from.
            x0 (List[Tuple[float, ...]]): List of initial conditions for the trajectories.
            dt (float): Time step for integration.
            t0 (float): Initial time for the trajectories.
            root_dir (str): Root directory to save the trajectory files.
            split (str): Split name for the trajectory files.
            recompute (bool): If True, recompute trajectories even if files exist.
            warmup (int): Number of warmup steps to perform before recording the trajectory.
            num_steps (int): Number of steps to generate for each trajectory.
            noise (float | None): Optional standard deviation of the SDE noise.
            odeint_kw (Dict | None): Additional keyword arguments for the ODE integrator.
            control (Dict | None): Control configuration with `generator` and optional `actuator`.
            **kwargs (dict | None): Additional keyword arguments reserved for future use.
        """
        save_dir = os.path.join(root_dir, split)
        odeint_kw = dict(odeint_kw or {})
        control_gen = self._make_control_generator(control)
        actuator = self._make_data_actuator(control, control_gen, ds)

        for i, x_0 in enumerate(x0):
            save_path = os.path.join(save_dir, f"traj_{i:02d}.pt")
            needs_recompute = recompute or os.path.exists(save_path) is False

            if not needs_recompute:
                logger.info(
                    f"Trajectory data for {ds} already exists at {save_path}. Skipping generation."
                )
                continue  # Data already exists, skip computation

            logger.info(f"Preparing trajectories for {ds}. This make take a while...")

            t_0 = t0
            x_0 = torch.as_tensor(x_0, dtype=torch.float32)
            if warmup > 0:
                t_w = t_0 + torch.arange(0, warmup * dt, dt)
                t_0 = t_w[-1] + dt
                signal_w = self._sample_control(control_gen, t_w, traj_idx=i, x0=x_0)
                forcing_w = self._make_forcing(signal_w, actuator)
                x_0 = ds.integrate(
                    x_0, t_w, noise=noise, forcing=forcing_w, **odeint_kw
                )[-1]

            # Generate the full trajectory length
            t = t_0 + torch.arange(0, num_steps * dt, dt)
            signal = self._sample_control(control_gen, t, traj_idx=i, x0=x_0)
            forcing = self._make_forcing(signal, actuator)
            x = ds.integrate(x_0, t, noise=noise, forcing=forcing, **odeint_kw)

            u = signal.u if signal is not None else None
            f = ds.rhs(t, x)
            if u is not None and actuator is not None:
                f = f + actuator(u)

            # Store the data to file for faster loading next time
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            logger.info(f"Saving computed data to {save_path}.")
            torch.save(
                {
                    "t_0": t_0,
                    "x_0": x_0,
                    "t": t,
                    "x": x,
                    "f": f,
                    "u": u,
                },
                save_path,
            )

    def _make_control_generator(self, config: Dict | None) -> ControlGenerator | None:
        if config is None:
            return None
        return make_control_generator(**config["generator"])

    def _make_data_actuator(
        self,
        config: Dict | None,
        control_gen: ControlGenerator | None,
        ds: DynamicalSystem,
    ) -> Actuator | None:
        if control_gen is None:
            return None

        act_cfg = dict(config.get("actuator", {})) if config is not None else {}
        if not act_cfg:
            act_cfg = {
                "name": "identity",
                "inp_dim": control_gen.ctrl_dim,
                "out_dim": control_gen.ctrl_dim,
                "freeze": True,
            }

        actuator = make_actuator(**act_cfg)
        if actuator.inp_dim != control_gen.ctrl_dim:
            raise ValueError(
                f"Control generator emits dimension {control_gen.ctrl_dim}, but actuator expects {actuator.inp_dim}."
            )
        if actuator.out_dim != ds.n_dim:
            raise ValueError(
                f"Actuator output dimension {actuator.out_dim} must match latent dimension {ds.n_dim}."
            )

        return actuator

    def _sample_control(
        self,
        control_gen: ControlGenerator | None,
        t: torch.Tensor,
        traj_idx: int,
        x0: torch.Tensor,
    ) -> ControlSignal | None:
        if control_gen is None:
            return None
        return control_gen.sample(t=t, traj_idx=traj_idx, x0=x0)

    def _make_forcing(
        self,
        signal: ControlSignal | None,
        actuator: Actuator | None,
    ):
        if signal is None or actuator is None:
            return None
        return lambda tau: actuator(signal(tau))
