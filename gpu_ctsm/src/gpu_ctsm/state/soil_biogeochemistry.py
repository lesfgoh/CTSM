"""Shared-column soil C/N concentrations, separate from physical soil stores."""
from typing import NamedTuple
import jax
from .soil_nitrogen import SoilNitrogenState


class SoilBiogeochemistryState(NamedTuple):
    carbon: jax.Array  # gC/m3, (..., decomposition layer, six CENTURY pools)
    nitrogen: SoilNitrogenState


class SoilBiogeochemistryCheckpoint(NamedTuple):
    pools: SoilBiogeochemistryState
    carbon_truncation: jax.Array  # gC/m3 per layer, cumulative source sink
    nitrogen_truncation: jax.Array  # gN/m3 per layer, cumulative source sink
