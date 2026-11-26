import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

# Force matplotlib to use non-interactive backend for headless environments
import matplotlib

from dysco.utils.log import SaveRunArtifactsCallback

matplotlib.use("Agg")

import torch
import yaml
from lightning import Trainer
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from dysco import DYSCO, LatentDM
from dysco.utils.misc import get_git_info, parse_config

torch.set_float32_matmul_precision("high")
_STDERR_HANDLE = None


def _redirect_stderr(target: Path) -> None:
    """Redirect process stderr to the run log file (append, line-buffered)."""
    global _STDERR_HANDLE
    _STDERR_HANDLE = open(target, "a", buffering=1)
    os.dup2(_STDERR_HANDLE.fileno(), 2)
    sys.stderr = _STDERR_HANDLE


def _override_seed(config: Any, seed: int) -> Any:
    if isinstance(config, dict):
        updated = {}
        for key, value in config.items():
            updated[key] = seed if key == "seed" else _override_seed(value, seed)
        return updated

    if isinstance(config, list):
        return [_override_seed(item, seed) for item in config]

    return config


def run_training(config: Dict, dry_run: bool = False) -> None:
    seed_everything(seed=config.get("seed", None), workers=True)

    # * ---- SETUP LOGGING -----
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    checkpoint = config.get("checkpoint", False)
    log_config = config.get("logging", {})
    tb_config = log_config.get("tb_logger", {})

    if not dry_run:
        # Attach the run file handler before module/datamodule construction so
        # init-time logs (e.g. DYSCO scheduler registration) are captured.
        run_dir = Path(tb_config["save_dir"]) / tb_config["name"] / timestamp
        run_dir.mkdir(parents=True, exist_ok=True)

        level = log_config.get("log_level", logging.INFO)
        if isinstance(level, str):
            level = logging.getLevelNamesMapping()[level.upper()]

        root = logging.getLogger()
        root.setLevel(int(level))

        target = (run_dir / log_config.get("log_file", "train.log")).resolve()

        # Capture uncaught tracebacks and native stderr (e.g., worker aborts)
        # into the same run log file.
        _redirect_stderr(target)

        has_target = any(
            isinstance(h, logging.FileHandler)
            and Path(h.baseFilename).resolve() == target
            for h in root.handlers
        )
        if not has_target:
            fh = logging.FileHandler(target)
            fh.setLevel(int(level))
            fh.setFormatter(
                logging.Formatter(
                    fmt="[%(asctime)s] %(levelname)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            root.addHandler(fh)

    # * ---- INITIALIZE DYSCO MODEL AND DATASETS -----
    latent_dm = LatentDM.from_config(config)

    # * Assemble the DYSCO model
    dysco = DYSCO.from_config(config)

    tb_logger = TensorBoardLogger(**tb_config, version=timestamp)
    git_info = get_git_info() if log_config.get("log_git_info", False) else None
    callbacks: List[Callback] = [
        SaveRunArtifactsCallback(config, git_info=git_info, **log_config)
    ]

    if checkpoint:
        checkpoint["dirpath"] = os.path.join(checkpoint["dirpath"], timestamp)
        callbacks.append(ModelCheckpoint(**checkpoint))

    # * ---- TRAINING -----
    trainer = Trainer(
        logger=None if dry_run else tb_logger,
        callbacks=None if dry_run else callbacks,
        enable_checkpointing=checkpoint and not dry_run,
        **config["trainer"],
    )

    trainer.fit(
        model=dysco,
        datamodule=latent_dm,
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("config", type=str, default=None, help="Config file")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        default=False,
        help="If true, runs training without checkpoints or logging",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override all config seed fields for this run",
    )

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config: Dict = yaml.safe_load(f)

    config.update({k: v for k, v in vars(args).items() if v is not None})
    if args.seed is not None:
        config["seed"] = args.seed
        config = _override_seed(config, args.seed)

    config = parse_config(config)

    run_training(config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
