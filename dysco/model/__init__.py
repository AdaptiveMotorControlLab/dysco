# Populate registries
import dysco.model.losses
import dysco.model.metric
from dysco.model.registry import (
    get_loss,
    get_similarity,
    make_basis,
    make_decoder,
    make_encoder,
    make_potential,
)

__all__ = [
    "make_basis",
    "make_encoder",
    "make_decoder",
    "make_potential",
    "get_similarity",
    "get_loss",
]
