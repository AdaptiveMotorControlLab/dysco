import logging
from functools import partial
from typing import Dict, List, Self

import matplotlib.pyplot as plt
import torch
from einops import rearrange
from lightning import LightningModule
from lightning.pytorch.loggers import TensorBoardLogger
from sympy import Equality
from torch import nn
from torch.optim import AdamW, Muon
from torchdiffeq import odeint

# from torchdiffeq import odeint_adjoint as odeint
from torcheval.metrics.functional import r2_score

from dysco.data.control import Actuator, ControlSignal
from dysco.data.observer import ObserverModel
from dysco.data.registry import make_actuator, make_observer_model
from dysco.model.basis import SymbolicBasis
from dysco.model.decode import Decoder
from dysco.model.encode import Encoder
from dysco.model.layers import Gauge
from dysco.model.losses import (
    consistency_loss,
    contrastive_loss,
    field_rec_loss,
    traj_rec_loss,
)
from dysco.model.potential import ScalarPotential, ZeroPotential
from dysco.model.registry import make_basis, make_decoder, make_encoder, make_potential
from dysco.utils.config import resolve
from dysco.utils.model import manual_align
from dysco.utils.plot import plot_coefficients, plot_coordinates, plot_phase_space
from dysco.utils.registry import make_scheduler
from dysco.utils.scheduler import Scheduler

# Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

MAX_PLOT_SAMPLES = 4096


class DYSCO(LightningModule):
    """Dynamic System reconstruction via Contrastive Optimization."""

    @classmethod
    def load_from_checkpoint(cls, ckpt_path: str, config: dict, **kwargs) -> Self:
        config = resolve(config)
        basis = make_basis(config["basis"])
        encoder = make_encoder(**config["encoder"])
        decoder = make_decoder(**config["decoder"])
        observer = make_observer_model(**config["observer"])
        potential = make_potential(**config["potential"])
        controller = cls._make_control_model(config)

        lat_dim = config["encoder"]["out_dim"]
        gauge = Gauge(lat_dim, **config["gauge"]) if config.get("gauge", None) else None

        return super().load_from_checkpoint(
            ckpt_path,
            config=config["dysco"],
            basis=basis,
            encoder=encoder,
            decoder=decoder,
            observer=observer,
            controller=controller,
            potential=potential,
            gauge=gauge,
            **kwargs,
        )

    @classmethod
    def from_config(cls, config: dict, **kwargs) -> Self:
        config = resolve(config)
        basis = make_basis(config["basis"])
        encoder = make_encoder(**config["encoder"])
        decoder = make_decoder(**config["decoder"])
        observer = make_observer_model(**config["observer"])
        potential = make_potential(**config["potential"])
        controller = cls._make_control_model(config)

        lat_dim = config["encoder"]["out_dim"]
        gauge = Gauge(lat_dim, **config["gauge"]) if config.get("gauge", None) else None

        return cls(
            config=config["dysco"],
            basis=basis,
            encoder=encoder,
            decoder=decoder,
            observer=observer,
            controller=controller,
            potential=potential,
            gauge=gauge,
            **kwargs,
        )

    @staticmethod
    def _make_control_model(config: dict) -> Actuator | None:
        ctrl_cfg = config.get("dysco", {}).get("control", None)
        if not ctrl_cfg or ctrl_cfg.get("enabled", True) is False:
            return None
        return make_actuator(**ctrl_cfg["actuator"])

    def __init__(
        self,
        config: dict,
        basis: SymbolicBasis,
        encoder: Encoder,
        decoder: Decoder,
        observer: ObserverModel,
        controller: Actuator | None = None,
        potential: ScalarPotential | None = None,
        gauge: Gauge | None = None,
    ):
        super(DYSCO, self).__init__()
        self.config: dict = config

        dims = encoder.get_dims(self.config["seq_len"])

        self.basis = basis  # type: ignore
        self.inp_dim = dims["inp"]
        self.lat_dim = dims["out"]
        self.seq_len = dims["seq"]
        self.dt = self.config["dt"]
        self.ctrl_dim = controller.inp_dim if controller is not None else 0

        self.gauge = gauge
        self.encoder = encoder
        self.decoder = decoder
        self.observer = observer
        self.controller = controller
        self.potential = potential or ZeroPotential(self.lat_dim)

        self.schedulers: dict[str, Scheduler] = {}

        for name, config in self.config["losses"].items():
            # We skip empty configurations, used by refine to disable losses
            if config is None:
                logger.info(
                    f"Skipping registration of loss scheduler '{name}' (empty config)."
                )
                continue
            scheduler = config.pop("scheduler", {"name": "none"})
            self.register_scheduler(name, scheduler)

            logger.info(
                f"Registered loss scheduler '{name}' with configuration: {scheduler}."
            )

        self.time = nn.Buffer(torch.arange(self.seq_len) * self.dt)
        self.training_step_outputs = self._make_buffer(MAX_PLOT_SAMPLES)
        self.validation_step_outputs = self._make_buffer(MAX_PLOT_SAMPLES)

        ignore = [
            "basis",
            "gauge",
            "encoder",
            "decoder",
            "observer",
            "controller",
            "potential",
            "training_step_outputs",
            "validation_step_outputs",
        ]
        self.save_hyperparameters(ignore=ignore)

        # Forward declarations
        self.logger: TensorBoardLogger
        self.automatic_optimization = False

    def __str__(self) -> str:
        return self.print()

    def print(
        self,
        *args,
        **kwargs,
    ) -> str:
        return self.basis.print(*args, **kwargs)  # type: ignore

    @property
    def symbolic(self) -> List[Equality]:
        if not hasattr(self.basis, "ode"):
            raise AttributeError("The DYSCO basis is not symbolic.")
        return self.basis.ode()

    def register_scheduler(self, name: str, config: Dict[str, str]) -> Scheduler:
        """
        Register a scheduler for the optimizer.
        Args:
            config: Dictionary containing the scheduler description.
        Returns:
            Scheduler: The registered scheduler.
        """
        scheduler = make_scheduler(**config)
        self.schedulers[name] = scheduler

        return scheduler

    def _make_buffer(self, n_samples: int) -> Dict[str, torch.Tensor]:
        return {
            "mask": torch.zeros((n_samples,), dtype=torch.bool),
            "t": torch.zeros((n_samples,)),
            "x_t": torch.zeros((n_samples, self.lat_dim)),
            "f_t": torch.zeros((n_samples, self.lat_dim)),
            "u_t": torch.zeros((n_samples, self.ctrl_dim)),
            "z_t": torch.zeros((n_samples, self.lat_dim)),
            "f_z": torch.zeros((n_samples, self.lat_dim)),
        }

    def _reset_buffer(self, data: Dict[str, torch.Tensor]) -> None:
        if "mask" in data:
            data["mask"].zero_()

    def _fill_buffer(
        self, buffer: dict[str, torch.Tensor], data: Dict[str, torch.Tensor]
    ) -> None:
        idx = data["idx"]

        t = data["time"]
        f_t = data["field"]
        x_t = data["latent"]
        u_t = data["control"]
        z_t = data["model_latent"]
        f_z = data["model_field"]

        # Compute average across views of model quantities
        z_t = z_t.mean(dim=1)  # (batch, seq_len, lat_dim)
        f_z = f_z.mean(dim=1)  # (batch, seq_len, lat_dim)
        u_t = u_t.mean(dim=1)  # (batch, seq_len, ctrl_dim)

        # Drop idxs that are out of bounds
        idx = idx[:, 0]  # drop seq_len dim
        mask = (idx >= 0) & (idx < MAX_PLOT_SAMPLES)
        idx = idx[mask]
        buffer["t"][idx] = t[mask, 0].detach()
        buffer["x_t"][idx] = x_t[mask, 0].detach()
        buffer["f_t"][idx] = f_t[mask, 0].detach()
        buffer["u_t"][idx] = u_t[mask, 0].detach()
        buffer["z_t"][idx] = z_t[mask, 0].detach()
        buffer["f_z"][idx] = f_z[mask, 0].detach()
        buffer["mask"][idx] = True

    def flow_field(
        self,
        t: torch.Tensor,
        x_t: torch.Tensor,
        u_t: torch.Tensor | ControlSignal,
    ) -> torch.Tensor:
        f_t = self.basis(t, x_t, gauge=self.gauge)

        if self.controller is None:
            return f_t

        if isinstance(u_t, ControlSignal):
            u_t = u_t(t)  # Sample the signal at the provided times

        return f_t + self.controller(u_t, gauge=self.gauge)

    def forward(
        self,
        t: torch.Tensor,
        y_t: torch.Tensor,
        u_t: torch.Tensor,
        **kwargs: dict,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through the DYSCO model.

        Args:
            t: Time tensor of shape (batch_size, seq_len).
            y_t: Observed data tensor of shape (batch_size, seq_len, inp_dim).
            u_t: Optional control input tensor of shape (batch_size, seq_len, ctrl_dim).
            **kwargs: Additional keyword arguments for the ODE integrator.

        Returns:
            Dictionary containing:
                - "pred_frwd": Future-predicted latent trajectory of shape (batch_size, seq_len, lat_dim).
                - "pred_bkwd": Backward-predicted latent trajectory of shape (batch_size, seq_len, lat_dim).
                - "field": Predicted vector field of shape (batch_size, seq_len, lat_dim).
                - "latent": Latent representation of shape (batch_size, seq_len, lat_dim).
        """
        odeint_kw = self.config.get("odeint", {}) | kwargs

        # Compute the latent representation of the observed trajectory
        x_t: torch.Tensor = self.encoder(
            y_t, gauge=self.gauge
        )  # (*b, seq_len, lat_dim)
        x_s: torch.Tensor = x_t[..., +0, :]  # (*b, lat_dim)
        x_e: torch.Tensor = x_t[..., -1, :]  # (*b, lat_dim)

        ctrl = ControlSignal(t=self.time, u=u_t)
        flow = partial(self.flow_field, u_t=ctrl)

        # * NOTE: The time tensor MUST be one-dimensional, so we cannot
        # * use odeint to batch-integrate multiple trajectories in the
        # * general case of non-autonomous systems. Hence the self.time buffer
        p_f: torch.Tensor = odeint(flow, x_s, +self.time, **odeint_kw)  # type: ignore
        p_b: torch.Tensor = odeint(flow, x_e, self.time.flip(0), **odeint_kw)  # type: ignore

        p_f = rearrange(p_f, "t ... c -> ... t c")  # (*b, seq_len, lat_dim)
        p_b = rearrange(p_b, "t ... c -> ... t c").flip(-2)  # (*b, seq_len, lat_dim)

        f_t = self.flow_field(t, x_t, u_t)  # (*b, seq_len, lat_dim)

        return {
            "pred_frwd": p_f,
            "pred_bkwd": p_b,
            "model_field": f_t,
            "model_latent": x_t,
        }

    @torch.no_grad()
    def predict(
        self,
        t: torch.Tensor,
        x_0: torch.Tensor,
        u_t: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Predict the trajectory of the system given an initial state and an optional control signal.

        Args:
            t: Time tensor of shape (seq_len,).
            x_0: Initial state tensor of shape (*batch, lat_dim,).
            u_t: Optional control input tensor of shape (*batch, seq_len, ctrl_dim).
            **kwargs: Additional keyword arguments to pass to the ODE integrator.

        Returns:
            x_t: Predicted trajectory tensor of shape (*batch, seq_len, lat_dim).
        """
        assert t.ndim == 1, "Time tensor must be one-dimensional."

        n = len(t)
        *b, c = x_0.shape
        odeint_kw = self.config.get("odeint", {}) | kwargs

        u_t = (
            u_t
            if u_t is not None
            else torch.zeros((*b, n, self.ctrl_dim), device=x_0.device)
        )

        ctrl = ControlSignal(t=t, u=u_t)
        rhs = partial(self.flow_field, u_t=ctrl)
        trajectory = odeint(rhs, x_0, t, **odeint_kw)
        return rearrange(trajectory, "t ... c -> ... t c")

    def compute_r2(
        self,
        data: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        x_t = data["x_t"]
        f_t = data["f_t"]

        z_t = data["z_t"]
        f_z = data["f_z"]

        if "mask" in data:
            valid = data["mask"].bool()
            if valid.any():
                x_t = x_t[valid]
                f_t = f_t[valid]
                z_t = z_t[valid]
                f_z = f_z[valid]

        # Manually align the raw latent representation with the original reference
        # NOTE: We turn off the bias option
        z_m, f_m = manual_align(
            refs=(x_t,),
            embs=(z_t, f_z),
            bias=(True, False),
            use_first=True,
        )
        # Log additional R^2 metrics
        z_a, f_a = manual_align(
            refs=(x_t,),
            embs=(z_t, f_z),
            level="permutation",
            method="enum",
            use_first=True,
        )

        # Compute the R^2 score for all pairs
        pairs = {
            "r2_raw": (z_t, x_t),
            "r2_manual": (z_m, x_t),
            "r2_aligned": (z_a, x_t),
            "dyn_r2_raw": (f_z, f_t),
            "dyn_r2_manual": (f_m, f_t),
            "dyn_r2_aligned": (f_a, f_t),
        }

        return {
            name: r2_score(
                rearrange(pred, "... t c -> (... t) c"),
                rearrange(targ, "... t c -> (... t) c"),
            )
            .clamp(min=0)
            .detach()
            for name, (pred, targ) in pairs.items()
        }

    @torch.no_grad()
    def apply_linear(
        self,
        linear: torch.Tensor,
        bias: torch.Tensor | None = None,
        overwrite: bool = False,
    ) -> None:
        """Apply a linear transformation to the reference frame.

        Args:
            linear (torch.Tensor): Linear transformation matrix of shape (n_dim, n_dim).
            bias (torch.Tensor | None): Optional bias vector b of shape (n_dim,).
        """
        if self.gauge is None:
            raise ValueError("No gauge is registered in the model.")

        if overwrite:
            self.gauge.init(linear, offset=bias)
        else:
            self.gauge.update(linear, offset=bias)

    def training_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        # Pass the batch through the observer to get the observed data
        batch = self.observer(batch, split="train")

        t = batch["time"]
        u_t = batch["control"]
        y_t = batch["observed"]

        out = self.forward(t, y_t, u_t=u_t)

        z_t = out["model_latent"]
        f_z = out["model_field"]
        p_f = out["pred_frwd"]
        p_b = out["pred_bkwd"]

        losses: Dict[str, torch.Tensor] = {}
        for name, weight in self.schedulers.items():
            if weight.curr_val == 0:  # skip losses with zero weight
                continue
            if name not in self.config["losses"]:
                continue

            kwargs = self.config["losses"][name]

            match name:
                case "dyn_cl":
                    losses[name] = weight * contrastive_loss(
                        p_f,
                        p_b,
                        z_t,
                        self.dt,
                        potential=self.potential,
                        **kwargs,
                    )
                case "traj_rec":
                    losses[name] = weight * traj_rec_loss(p_f, z_t, **kwargs)
                case "field_rec":
                    losses[name] = weight * field_rec_loss(f_z, z_t, self.dt, **kwargs)
                case "consistency":
                    losses[name] = weight * consistency_loss(
                        y_t, f_z, self.encoder, dt=self.dt, **kwargs
                    )
                case _:
                    raise ValueError(f"Unknown loss name: {name}")

        loss = sum(losses.values(), torch.tensor(0.0, device=self.device))

        opt1, opt2 = self.optimizers()  # type: ignore
        opt1.zero_grad()
        opt2.zero_grad()

        self.manual_backward(loss)

        # Optional gradient clipping for stability
        if (clip := self.config.get("grad_clip", None)) is not None:
            torch.nn.utils.clip_grad_norm_(
                self.parameters(),
                clip,
                error_if_nonfinite=True,
            )

        opt1.step()
        opt2.step()

        # --------- Logging all losses ---------
        self.log_dict(
            {f"train_{k}": v for k, v in losses.items() | {"loss": loss}.items()},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        self._fill_buffer(self.training_step_outputs, batch | out)

        return loss

    @torch.no_grad()
    def validation_step(
        self, batch: Dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        batch = self.observer(batch, split="val")

        t = batch["time"]
        u_t = batch["control"]
        y_t = batch["observed"]

        out = self.forward(t, y_t, u_t=u_t)

        z_t = out["model_latent"]  # (*b, seq_len, lat_dim)
        p_t = out["pred_frwd"]  # (*b, seq_len, lat_dim)
        p_b = out["pred_bkwd"]  # (*b, seq_len, lat_dim)

        kwargs = self.config["losses"].get("dyn_cl", {})
        loss = contrastive_loss(
            p_t, p_b, z_t, self.dt, potential=self.potential, **kwargs
        )

        self.log_dict(
            {"val_dyn_cl": loss},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        self._fill_buffer(self.validation_step_outputs, batch | out)

        return loss

    def on_fit_start(self) -> None:
        logger.info("*** DYSCO Started Training ***")

        # Fit sensor parameters on train; for quenched measurements, build one
        # split-local cache per dataset so dataset indices remain split-local.
        datamodule = self.trainer.datamodule
        self.observer.prepare(
            datamodule.train_dataset.overview, split="train", fit=True
        )  # type: ignore
        if hasattr(datamodule, "val_dataset"):
            self.observer.prepare(
                datamodule.val_dataset.overview, split="val", fit=False
            )  # type: ignore

        # Move the train & validation step outputs to the correct device
        for key in self.training_step_outputs:
            self.training_step_outputs[key] = self.training_step_outputs[key].to(
                self.device
            )
        for key in self.validation_step_outputs:
            self.validation_step_outputs[key] = self.validation_step_outputs[key].to(
                self.device
            )
        self._reset_buffer(self.training_step_outputs)
        self._reset_buffer(self.validation_step_outputs)

        return super().on_fit_start()

    def on_fit_end(self) -> None:
        logger.info("*** DYSCO Finished Training ***")
        return super().on_fit_end()

    def on_train_epoch_start(self) -> None:
        logger.info(f"*** TRAINING EPOCH {self.current_epoch + 1} START ***")
        self._reset_buffer(self.training_step_outputs)
        return super().on_train_epoch_start()

    def on_validation_epoch_start(self) -> None:
        self._reset_buffer(self.validation_step_outputs)
        return super().on_validation_epoch_start()

    def on_train_epoch_end(self) -> None:
        curr = self.current_epoch + 1
        logger.info(f"*** TRAINING EPOCH {curr} END | STEP {self.global_step} ***")

        self.log_r2_metrics(split="train")

        for scheduler in self.schedulers.values():
            scheduler.step()

    @torch.no_grad()
    def on_validation_epoch_end(self) -> None:
        logger.debug(f"*** VALIDATION EPOCH {self.current_epoch + 1} END ***")

        self.log_r2_metrics(split="val")

        # Visualize the step outputs
        self.visualize(self.training_step_outputs, split="Train")
        self.visualize(self.validation_step_outputs, split="Validation")

        # Log the current ODE representation
        msg = self.basis.log(thr=0.05)
        self.logger.experiment.add_text(
            "Symbolic ODE",
            msg,
            global_step=self.global_step,
        )
        logger.info(f"Current ODE representation:\n{msg}\n")

    def log_r2_metrics(self, split: str) -> None:
        assert split in ("train", "val"), "Split must be either 'train' or 'val'."

        # Gather appropriate data from stored buffer
        data = (
            self.training_step_outputs
            if split == "train"
            else self.validation_step_outputs
        )
        if "mask" in data and not data["mask"].bool().any():
            logger.warning(f"Skipping {split} R2 metrics: no cached samples.")
            return

        # Log R^2 metrics
        r2 = self.compute_r2(data)

        self.log_dict(
            {f"{split}_{k}": v for k, v in r2.items()},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

    @torch.no_grad()
    def visualize(self, data: Dict[str, torch.Tensor], split: str = "Train") -> None:
        t = data["t"]
        x_t = data["x_t"]
        f_t = data["f_t"]
        u_t = data["u_t"]
        z_t = data["z_t"]
        f_z = data["f_z"]

        if "mask" in data:
            valid = data["mask"].bool()
            if not valid.any():
                logger.warning(f"Skipping {split} visualization: no cached samples.")
                return
            t = t[valid]
            x_t = x_t[valid]
            f_t = f_t[valid]
            u_t = u_t[valid]
            z_t = z_t[valid]
            f_z = f_z[valid]

        # Get the manual alignment to resolve the permutation gauge
        z_a, f_a = manual_align(
            refs=x_t,
            embs=(z_t, f_z),
            level="permutation",
            method="enum",
            use_first=True,
        )

        (z_m, f_m), mats = manual_align(
            refs=(x_t, f_t),
            embs=(z_t, f_z),
            bias=(True, False),
            use_first=True,
            return_align=True,
        )

        # Compute the coefficient in the manually aligned frame
        # mat, bias = mats[0][:-1], mats[0][-1]
        # coeff_m = self.basis.coeff_transport(
        #     self.basis.coeff,
        #     linear=mat,
        #     const=bias,
        # )

        # * ---- Plot the results ---- *
        coord_style = self.config["visualize"].get("coord_style", {})
        phase_style = self.config["visualize"].get("phase_style", {})
        coeff_style = self.config["visualize"].get("coeff_style", {})

        # Plot unaligned trajectories
        fig1 = plot_coordinates(
            t,
            x_t,
            f_t,
            z_t,
            f_z,
            ctrl_signal=u_t,
            labels=self.basis.variables,
            sys_colors=("lightgrey", "w"),
            lat_colors=("indianred", "r"),
            **coord_style,
        )

        # Plot aligned trajectories
        fig2 = plot_coordinates(
            t,
            x_t,
            f_t,
            z_a,  # type: ignore
            f_a,  # type: ignore
            ctrl_signal=u_t,
            labels=self.basis.variables,
            sys_colors=("lightgrey", "w"),
            lat_colors=("darkorchid", "mediumorchid"),
            **coord_style,
        )

        # Plot manual trajectories
        fig3 = plot_coordinates(
            t,
            x_t,
            f_t,
            z_m,  # type: ignore
            f_m,  # type: ignore
            ctrl_signal=u_t,
            labels=self.basis.variables,
            sys_colors=("lightgrey", "w"),
            lat_colors=("darkorchid", "mediumorchid"),
            **coord_style,
        )

        # Plot the unaligned phase space
        fig4 = plot_phase_space(
            x_t,
            f_t,
            z_t,
            f_z,
            labels=self.basis.variables,
            sys_colors=("lightgrey", "w"),
            lat_colors=("indianred", "r"),
            **phase_style,
        )

        # Plot the aligned phase space
        fig5 = plot_phase_space(
            x_t,
            f_t,
            z_a,  # type: ignore
            f_a,  # type: ignore
            labels=self.basis.variables,
            sys_colors=("lightgrey", "w"),
            lat_colors=("mediumorchid", "darkorchid"),
            **phase_style,
        )

        # Plot just the aligned model latents phase space
        fig6 = plot_phase_space(
            z_a,  # type: ignore
            f_a,  # type: ignore
            labels=self.basis.variables,
            sys_colors=("lightgrey", "w"),
            **phase_style,
        )

        # Plot the manually aligned phase space
        fig7 = plot_phase_space(
            x_t,
            f_t,
            z_m,
            f_m,
            labels=self.basis.variables,
            sys_colors=("lightgrey", "w"),
            lat_colors=("indianred", "r"),
            **phase_style,
        )

        # Plot coefficients of the basis functions
        fig8 = plot_coefficients(
            self.basis.coeff,
            xlabels=self.basis.variables,
            ylabels=self.basis.items,  # type: ignore
            **coeff_style,
        )

        figs = {
            f"{split} - Latents Unaligned": fig1,
            f"{split} - Latents Aligned": fig2,
            f"{split} - Latents Manual Aligned": fig3,
            f"{split} - Phase Space Unaligned": fig4,
            f"{split} - Phase Space Aligned": fig5,
            f"{split} - Phase Space Aligned (Model Only)": fig6,
            f"{split} - Phase space Manual Aligned": fig7,
            f"{split} - Basis Coefficients": fig8,
        }
        for name, fig in figs.items():
            self.logger.experiment.add_figure(
                name,
                fig,
                global_step=self.global_step,
            )
            plt.close(fig)

    def configure_optimizers(self):
        base_lr = float(self.config.get("learning_rate", 1e-3))
        base_wd = float(self.config.get("weight_decay", 1e-4))

        # Potential uses higher learning rate following Matthes et al. (2023)
        # They use 10^-2 for potential vs 10^-4 for encoder (100x ratio)
        potential_lr_multiplier = float(
            self.config.get("potential_lr_multiplier", 100.0)
        )
        potential_lr = base_lr * potential_lr_multiplier

        # Separate Muon & AdamW optimizers: Muon optimizes rank-2
        # hidden tensors, AdamW optimizes all other parameters
        muon_params = [
            *[p for p in self.encoder.body.parameters() if p.ndim == 2],
            *[p for p in self.basis.body.parameters() if p.ndim == 2],
        ]
        muon_p_idxs = set(id(p) for p in muon_params)

        # Separate potential parameters for higher learning rate
        potential_params = list(self.potential.parameters())
        potential_p_idxs = set(id(p) for p in potential_params)

        # All other AdamW parameters (excluding Muon and potential)
        adam_params = [
            p
            for p in self.parameters()
            if id(p) not in muon_p_idxs and id(p) not in potential_p_idxs
        ]

        # Build AdamW parameter groups
        adam_param_groups = [{"params": adam_params, "lr": base_lr}]

        # Only add potential group if it has parameters (e.g., not ZeroPotential)
        if potential_params:
            adam_param_groups.append(
                {
                    "params": potential_params,
                    "lr": potential_lr,
                    "weight_decay": 0.0,  # Matthes et al. don't regularize the potential
                }
            )
            logger.info(
                f"Potential: {sum(p.numel() for p in potential_params)} params, "
                f"lr={potential_lr:.2e} ({potential_lr_multiplier}x base)"
            )

        opt1 = AdamW(adam_param_groups, weight_decay=base_wd)
        opt2 = Muon(muon_params, lr=base_lr, weight_decay=base_wd)

        return opt1, opt2
