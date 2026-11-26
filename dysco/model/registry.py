from __future__ import annotations

from functools import reduce
from typing import Callable, Tuple, Type, TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from dysco.model.basis import SymbolicBasis
    from dysco.model.decode import Decoder
    from dysco.model.encode import Encoder
    from dysco.model.potential import ScalarPotential

_LAYER_REGISTRY: dict[str, Type[nn.Module]] = {}
_ENCODER_REGISTRY: dict[str, Type[Encoder]] = {}
_DECODER_REGISTRY: dict[str, Type[Decoder]] = {}
_POTENTIAL_REGISTRY: dict[str, Type[ScalarPotential]] = {}
_SYMBOLIC_BASIS_REGISTRY: dict[str, Type[SymbolicBasis]] = {}
_SIMILARITY_REGISTRY: dict[str, Callable] = {}
_LOSS_REGISTRY: dict[str, Callable] = {}


def register_layer(
    names: str | Tuple[str, ...]
) -> Callable[[Type[nn.Module]], Type[nn.Module]]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(cls: Type[nn.Module]) -> Type[nn.Module]:
        for name in names:
            if name in _LAYER_REGISTRY:
                raise KeyError(
                    f"Duplicate layer name {name!r}: {_LAYER_REGISTRY[name].__name__} vs {cls.__name__}"
                )
            _LAYER_REGISTRY[name] = cls
        return cls

    return wrapper


# NOTE: Using tuples for names to allow multiple aliases for the same class/function
def register_encoder(
    names: str | Tuple[str, ...]
) -> Callable[[Type[Encoder]], Type[Encoder]]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(cls: Type[Encoder]) -> Type[Encoder]:
        for name in names:
            if name in _ENCODER_REGISTRY:
                raise KeyError(
                    f"Duplicate encoder name {name!r}: {_ENCODER_REGISTRY[name].__name__} vs {cls.__name__}"
                )
            _ENCODER_REGISTRY[name] = cls
        return cls

    return wrapper


def register_decoder(
    names: str | Tuple[str, ...]
) -> Callable[[Type[Decoder]], Type[Decoder]]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(cls: Type[Decoder]) -> Type[Decoder]:
        for name in names:
            if name in _DECODER_REGISTRY:
                raise KeyError(
                    f"Duplicate decoder name {name!r}: {_DECODER_REGISTRY[name].__name__} vs {cls.__name__}"
                )
            _DECODER_REGISTRY[name] = cls
        return cls

    return wrapper


def register_potential(
    names: str | Tuple[str, ...],
) -> Callable[[Type[ScalarPotential]], Type[ScalarPotential]]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(cls: Type[ScalarPotential]) -> Type[ScalarPotential]:
        for name in names:
            if name in _POTENTIAL_REGISTRY:
                raise KeyError(
                    f"Duplicate potential name {name!r}: {_POTENTIAL_REGISTRY[name].__name__} vs {cls.__name__}"
                )
            _POTENTIAL_REGISTRY[name] = cls
        return cls

    return wrapper


def register_basis(
    names: str | Tuple[str, ...],
) -> Callable[[Type[SymbolicBasis]], Type[SymbolicBasis]]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(cls: Type[SymbolicBasis]) -> Type[SymbolicBasis]:
        for name in names:
            if name in _SYMBOLIC_BASIS_REGISTRY:
                raise KeyError(
                    f"Duplicate symbolic basis name {name!r}: {_SYMBOLIC_BASIS_REGISTRY[name].__name__} vs {cls.__name__}"
                )
            _SYMBOLIC_BASIS_REGISTRY[name] = cls
        return cls

    return wrapper


def register_similarity(names: str | Tuple[str, ...]) -> Callable[[Callable], Callable]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(func: Callable) -> Callable:
        for name in names:
            if name in _SIMILARITY_REGISTRY:
                raise KeyError(
                    f"Duplicate similarity function name {name!r}: {_SIMILARITY_REGISTRY[name].__name__} vs {func.__name__}"
                )
            _SIMILARITY_REGISTRY[name] = func
        return func

    return wrapper


def register_loss(names: str | Tuple[str, ...]) -> Callable[[Callable], Callable]:
    if isinstance(names, str):
        names = (names,)

    def wrapper(func: Callable) -> Callable:
        for name in names:
            if name in _LOSS_REGISTRY:
                raise KeyError(
                    f"Duplicate loss function name {name!r}: {_LOSS_REGISTRY[name].__name__} vs {func.__name__}"
                )
            _LOSS_REGISTRY[name] = func
        return func

    return wrapper


def get_layer(name: str, *args, **kwargs) -> nn.Module:
    """
    Get a layer by name.

    Args:
        name (str): Name of the layer.
        *args: Positional arguments to pass to the constructor.
        **kwargs: Keyword arguments to pass to the constructor.

    Returns:
        nn.Module: The requested layer.
    """
    try:
        cls = _LAYER_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown layer {name!r}. Available: {sorted(_LAYER_REGISTRY)}"
        ) from e

    return cls(*args, **kwargs)


def make_encoder(name: str, *args, **kwargs) -> Encoder:
    """
    Get an encoder by name.

    Args:
        name (str): Name of the encoder.
        *args: Positional arguments to pass to the constructor.
        **kwargs: Keyword arguments to pass to the constructor.

    Returns:
        Encoder: The requested encoder.
    """
    try:
        cls = _ENCODER_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown encoder {name!r}. Available: {sorted(_ENCODER_REGISTRY)}"
        ) from e

    return cls(*args, **kwargs)


def make_decoder(name: str, *args, **kwargs) -> Decoder:
    """
    Get a decoder by name.

    Args:
        name (str): Name of the decoder.
        *args: Positional arguments to pass to the constructor.
        **kwargs: Keyword arguments to pass to the constructor.

    Returns:
        Decoder: The requested decoder.
    """
    try:
        cls = _DECODER_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown decoder {name!r}. Available: {sorted(_DECODER_REGISTRY)}"
        ) from e

    return cls(*args, **kwargs)


def make_potential(name: str, *args, **kwargs) -> ScalarPotential:
    """
    Get a potential function by name.

    Args:
        name (str): Name of the potential function.
        *args: Positional arguments to pass to the constructor.
        **kwargs: Keyword arguments to pass to the constructor.

    Returns:
        ScalarPotential: The requested potential function.
    """
    try:
        cls = _POTENTIAL_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown potential {name!r}. Available: {sorted(_POTENTIAL_REGISTRY)}"
        ) from e

    return cls(*args, **kwargs)


def make_basis(config: dict) -> SymbolicBasis:
    """
    Get a basis function by name.

    Args:
      config (dict): Configuration dictionary for the basis functions.

    Returns:
      Basis: The requested basis function.
    """

    bases = []
    for name, kwargs in config.items():
        if name not in _SYMBOLIC_BASIS_REGISTRY:
            raise ValueError(f"Unknown basis function: {name}")
        bases.append(_SYMBOLIC_BASIS_REGISTRY[name](**kwargs))

    # Combine multiple basis functions into a single one
    # NOTE: We use the bitwise OR operator that is overloaded in the Basis class
    # to combine basis functions into a CombinedBasis object.
    return reduce(lambda a, b: a | b, bases)


def get_similarity(
    name: str,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """
    Get a similarity function by name.

    Args:
        name (str): Name of the similarity function.

    Returns:
        Callable: The requested similarity function.
    """
    try:
        func = _SIMILARITY_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown similarity function {name!r}. Available: {sorted(_SIMILARITY_REGISTRY)}"
        ) from e

    return func


def get_loss(name: str) -> Callable[..., tuple[torch.Tensor, ...]]:
    """
    Get a loss function by name.

    Args:
        name (str): Name of the loss function.

    Returns:
        Callable: The requested loss function.
    """
    try:
        func = _LOSS_REGISTRY[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown loss function {name!r}. Available: {sorted(_LOSS_REGISTRY)}"
        ) from e

    return func
