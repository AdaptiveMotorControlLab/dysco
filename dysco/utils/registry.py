from __future__ import annotations

from typing import Callable, Type, TYPE_CHECKING

if TYPE_CHECKING:
    from dysco.utils.scheduler import Scheduler

_SCHEDULER_REGISTRY: dict[str, Type[Scheduler]] = {}


def register_scheduler(name: str) -> Callable[[Type[Scheduler]], Type[Scheduler]]:
    def wrapper(cls: Type[Scheduler]) -> Type[Scheduler]:
        if name in _SCHEDULER_REGISTRY:
            raise KeyError(
                f"Duplicate scheduler name {name!r}: {_SCHEDULER_REGISTRY[name].__name__} vs {cls.__name__}"
            )
        _SCHEDULER_REGISTRY[name] = cls
        return cls

    return wrapper


def make_scheduler(name: str, *args, **kwargs) -> Scheduler:
    """
    Get a scheduler by name.

    Args:
        name (str): Name of the scheduler.
        *args: Positional arguments to pass to the constructor.
        **kwargs: Keyword arguments to pass to the constructor.

    Returns:
        Scheduler: The requested scheduler.
    """
    try:
        cls = _SCHEDULER_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown scheduler {name!r}. Available: {sorted(_SCHEDULER_REGISTRY)}"
        ) from e

    return cls(*args, **kwargs)
