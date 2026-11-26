from __future__ import annotations

from typing import Callable, Tuple, TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from dysco.data.control import Actuator, ControlGenerator
    from dysco.data.ds import DynamicalSystem
    from dysco.data.measure import MeasurementModel
    from dysco.data.mixing import MixingFunction
    from dysco.data.observer import ObserverModel

_DYN_SYS_REGISTRY: dict[str, type[DynamicalSystem]] = {}
_MIXING_REGISTRY: dict[str, type[MixingFunction]] = {}
_MEASURE_REGISTRY: dict[str, type[MeasurementModel]] = {}
_CONTROL_GEN_REGISTRY: dict[str, type[ControlGenerator]] = {}
_ACTUATOR_REGISTRY: dict[str, type[Actuator]] = {}

TDynamicalSystem = TypeVar("TDynamicalSystem", bound="DynamicalSystem")
TMixingFunction = TypeVar("TMixingFunction", bound="MixingFunction")
TMeasurementModel = TypeVar("TMeasurementModel", bound="MeasurementModel")
TControlGenerator = TypeVar("TControlGenerator", bound="ControlGenerator")
TActuator = TypeVar("TActuator", bound="Actuator")


def register_dyn_system(
    names: str | Tuple[str, ...],
) -> Callable[[type[TDynamicalSystem]], type[TDynamicalSystem]]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(cls: type[TDynamicalSystem]) -> type[TDynamicalSystem]:
        for name in names:
            if name in _DYN_SYS_REGISTRY:
                raise KeyError(
                    f"Duplicate dynamical system name {name!r}: {_DYN_SYS_REGISTRY[name].__name__} vs {cls.__name__}"
                )
            _DYN_SYS_REGISTRY[name] = cls
        return cls

    return wrapper


def register_mixing(
    names: str | Tuple[str, ...],
) -> Callable[[type[TMixingFunction]], type[TMixingFunction]]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(cls: type[TMixingFunction]) -> type[TMixingFunction]:
        for name in names:
            if name in _MIXING_REGISTRY:
                raise KeyError(
                    f"Duplicate mixing function name {name!r}: {_MIXING_REGISTRY[name].__name__} vs {cls.__name__}"
                )
            _MIXING_REGISTRY[name] = cls
        return cls

    return wrapper


def register_measure(
    names: str | Tuple[str, ...],
) -> Callable[[type[TMeasurementModel]], type[TMeasurementModel]]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(cls: type[TMeasurementModel]) -> type[TMeasurementModel]:
        for name in names:
            if name in _MEASURE_REGISTRY:
                raise KeyError(
                    f"Duplicate measurement model name {name!r}: {_MEASURE_REGISTRY[name].__name__} vs {cls.__name__}"
                )
            _MEASURE_REGISTRY[name] = cls
        return cls

    return wrapper


def register_control_generator(
    names: str | Tuple[str, ...],
) -> Callable[[type[TControlGenerator]], type[TControlGenerator]]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(cls: type[TControlGenerator]) -> type[TControlGenerator]:
        for name in names:
            if name in _CONTROL_GEN_REGISTRY:
                raise KeyError(
                    f"Duplicate control generator name {name!r}: {_CONTROL_GEN_REGISTRY[name].__name__} vs {cls.__name__}"
                )
            _CONTROL_GEN_REGISTRY[name] = cls
        return cls

    return wrapper


def register_actuator(
    names: str | Tuple[str, ...],
) -> Callable[[type[TActuator]], type[TActuator]]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(cls: type[TActuator]) -> type[TActuator]:
        for name in names:
            if name in _ACTUATOR_REGISTRY:
                raise KeyError(
                    f"Duplicate actuator name {name!r}: {_ACTUATOR_REGISTRY[name].__name__} vs {cls.__name__}"
                )
            _ACTUATOR_REGISTRY[name] = cls
        return cls

    return wrapper


def make_dynamical_system(name: str, *args, **kwargs) -> DynamicalSystem:
    """
    Get a dynamical system by name.

    Args:
        name (str): Name of the dynamical system.
        *args: Positional arguments to pass to the constructor.
        **kwargs: Keyword arguments to pass to the constructor.

    Returns:
        DynamicalSystem: The requested dynamical system.
    """
    # Ensure decorators in dysco.data.ds have run.
    from dysco.data import ds as _ds  # noqa: F401

    try:
        cls = _DYN_SYS_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown dynamical system {name!r}. Available: {sorted(_DYN_SYS_REGISTRY)}"
        ) from e

    return cls(*args, **kwargs)


def make_mixing_function(name: str, *args, **kwargs) -> MixingFunction:
    """
    Get a mixing function by name.

    Args:
        name (str): Name of the mixing function.
        *args: Positional arguments to pass to the constructor.
        **kwargs: Keyword arguments to pass to the constructor.

    Returns:
        MixingFunction: The requested mixing function.
    """
    # Ensure decorators in dysco.data.mixing have run.
    from dysco.data import mixing as _mixing  # noqa: F401

    try:
        cls = _MIXING_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown mixing function {name!r}. Available: {sorted(_MIXING_REGISTRY)}"
        ) from e

    return cls(*args, **kwargs)


def make_measurement_model(name: str, *args, **kwargs) -> MeasurementModel:
    """
    Get a measurement model by name.

    Args:
        name (str): Name of the measurement model.
        *args: Positional arguments to pass to the constructor.
        **kwargs: Keyword arguments to pass to the constructor.

    Returns:
        MeasurementModel: The requested measurement model.
    """
    # Ensure decorators in dysco.data.measure have run.
    from dysco.data import measure as _measure  # noqa: F401

    try:
        cls = _MEASURE_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown measurement model {name!r}. Available: {sorted(_MEASURE_REGISTRY)}"
        ) from e

    return cls(*args, **kwargs)


def make_observer_model(
    mixing_function: dict, measurement_model: dict, delay_embedding: dict | None = None
) -> ObserverModel:
    from dysco.data.observer import ObserverModel

    return ObserverModel(
        mixer=make_mixing_function(**mixing_function),
        measure=make_measurement_model(**measurement_model),
        delay_embedding=delay_embedding,
    )


def make_control_generator(name: str, *args, **kwargs) -> ControlGenerator:
    from dysco.data import control as _control  # noqa: F401

    try:
        cls = _CONTROL_GEN_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown control generator {name!r}. Available: {sorted(_CONTROL_GEN_REGISTRY)}"
        ) from e

    return cls(*args, **kwargs)


def make_actuator(name: str, *args, **kwargs) -> Actuator:
    from dysco.data import control as _control  # noqa: F401

    try:
        cls = _ACTUATOR_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown actuator {name!r}. Available: {sorted(_ACTUATOR_REGISTRY)}"
        ) from e

    return cls(*args, **kwargs)
