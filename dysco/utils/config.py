from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict

_AUTO_VALUES = {"", "auto", "none", "null"}


def resolve(config: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve and validate config values.

    Args:
        config: Config dictionary to resolve.

    Returns:
        Resolved config dictionary.
    """
    config = resolve_encoder_input_dim(config)

    return config


def _is_auto(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _AUTO_VALUES
    return False


def _as_int(value: Any, key: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer, got boolean {value!r}.")
    try:
        out = int(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{key} must be an integer, got {value!r}.") from e
    return out


def _get_delay_factor(delay_cfg: Dict[str, Any] | None) -> int:
    if not delay_cfg or not delay_cfg.get("enabled", False):
        return 1

    num_points = (
        delay_cfg.get("num_points")
        or delay_cfg.get("num_samples")
        or delay_cfg.get("delay_num_samples")
    )
    if num_points is None:
        raise ValueError(
            "Delay embedding is enabled but no number of taps was provided. "
            "Set one of: delay_embedding.num_points, delay_embedding.num_samples, "
            "or delay_embedding.delay_num_samples."
        )

    num_points = _as_int(num_points, "delay_embedding.num_points")
    if num_points < 1:
        raise ValueError(f"delay_embedding.num_points must be >= 1, got {num_points}.")
    return num_points


def infer_observed_dim(config: Dict[str, Any]) -> int:
    """Infer the effective observation dimension seen by the encoder.

    The dimension is:
      mixing_function.out_dim * dataset.delay_embedding.num_samples
    where dataset.delay_embedding.num_samples defaults to 1 when
    delay_embedding is disabled/not specified.

    Args:
        config: Config dictionary containing 'mixing_function' and 'dataset' sections.

    Returns:
        The inferred effective observed dimension as an integer.
    """
    mix_cfg = config.get("mixing_function", {})
    if "out_dim" not in mix_cfg:
        raise ValueError("Missing required config key: mixing_function.out_dim")
    out_dim = _as_int(mix_cfg["out_dim"], "mixing_function.out_dim")
    if out_dim < 1:
        raise ValueError(f"mixing_function.out_dim must be >= 1, got {out_dim}.")

    delay_factor = _get_delay_factor(config.get("delay_embedding", {}))

    return out_dim * delay_factor


def resolve_encoder_input_dim(config: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve and validate encoder input dimensionality from config.

    - If encoder.inp_dim is null/'auto', inject inferred effective observed dim.
    - If encoder.inp_dim is numeric, validate it matches inferred dim.
    """
    cfg = deepcopy(config)
    expected_dim = infer_observed_dim(cfg["observer"])

    enc_cfg = cfg.setdefault("encoder", {})
    if not isinstance(enc_cfg, dict):
        raise ValueError("Invalid config: 'encoder' must be a mapping.")

    enc_inp = enc_cfg.get("inp_dim", None)
    if _is_auto(enc_inp):
        enc_cfg["inp_dim"] = expected_dim
    else:
        enc_inp = _as_int(enc_inp, "encoder.inp_dim")
        if enc_inp != expected_dim:
            raise ValueError(
                "Encoder input dimension mismatch: "
                f"encoder.inp_dim={enc_inp}, expected {expected_dim} from "
                "mixing_function.out_dim and delay_embedding settings."
            )
        enc_cfg["inp_dim"] = enc_inp

    return cfg
