import logging
from pathlib import Path

import yaml
from lightning import Trainer
from lightning.pytorch.callbacks import Callback


class SaveRunArtifactsCallback(Callback):
    def __init__(
        self,
        config: dict,
        log_msg: str | None = None,
        git_info: dict | None = None,
        log_file: str = "train.log",
        log_level: int | str = logging.INFO,
        **kwargs,
    ) -> None:
        if isinstance(log_level, str):
            str2lev = logging.getLevelNamesMapping()
            log_level = str2lev[log_level.upper()]

        self.config = config
        self.log_file = log_file
        self.log_msg = log_msg
        self.log_level = log_level
        self.kwargs = kwargs
        self.git_info = git_info

    def on_fit_start(self, trainer: Trainer, pl_module) -> None:
        # Preferred: Trainer exposes the resolved directory for this run
        run_dir = Path(trainer.log_dir)  # type: ignore[attr-defined]
        run_dir.mkdir(parents=True, exist_ok=True)

        with (run_dir / "config.yaml").open("w") as f:
            yaml.safe_dump(self.config, f, sort_keys=False)

        root = logging.getLogger()
        root.setLevel(self.log_level)

        target = (run_dir / self.log_file).resolve()
        has_target = any(
            isinstance(h, logging.FileHandler)
            and Path(h.baseFilename).resolve() == target
            for h in root.handlers
        )
        if not has_target:
            fh = logging.FileHandler(target)
            fh.setLevel(self.log_level)
            fh.setFormatter(
                logging.Formatter(
                    fmt="[%(asctime)s] %(levelname)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            root.addHandler(fh)

        if self.log_msg is not None:
            logger = logging.getLogger(__name__)
            logger.setLevel(self.log_level)
            logger.info(self.log_msg)

        if self.git_info is not None:
            logger = logging.getLogger(__name__)
            logger.setLevel(self.log_level)
            for k, v in self.git_info.items():
                logger.info(f"Git {k}: {v}")
