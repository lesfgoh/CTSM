"""Couple a prescribed-structure FATES physiology callback to canopy energy."""
from typing import NamedTuple

import jax

from ..biogeophys.canopy_energy import (
    CanopyEnergyInputs, CanopyEnergySolution, EnergyConstants, solve_canopy_energy)
from ..biogeophys.aerodynamics import CanopyTransfer
from .prescribed_canopy import PrescribedCanopyOutput


class EnergyCanopyOutput(NamedTuple):
    energy: CanopyEnergySolution
    canopy: PrescribedCanopyOutput
    valid: jax.Array


def solve_energy_canopy(inputs: CanopyEnergyInputs, transfer: CanopyTransfer,
                         physiology, initial_temperature, initial_humidity=None,
                         constants=EnergyConstants(), **solver_options) -> EnergyCanopyOutput:
    """Solve energy with a physiology(T, qair, rb) callback.

    The callback returns PrescribedCanopyOutput, recomputing kinetics,
    respiration, photosynthesis and patch resistance at the trial temperature
    and canopy-air humidity. Compute radiation and map its geometry once
    outside the callback; absorbed shortwave is independent of trial T here.
    Use the host vapor convention eair=pressure*qair/0.622 when constructing
    LeafInputs. All fluxes/areas must refer to the same ground-area basis.

    Compile an outer function that constructs the callback from parameters,
    or make the callback static when jitting this function directly. It must
    keep patches independent. Transfer coefficients are fixed for this solve.
    The returned water is a proposed store update; commit it only if valid.
    """
    rb=transfer.boundary_resistance
    resistance=lambda t,q: physiology(t,q,rb).patch.stomatal_resistance
    energy=solve_canopy_energy(inputs,transfer,resistance,initial_temperature,
        initial_humidity,constants,**solver_options)
    canopy=physiology(energy.temperature,energy.canopy_humidity,rb)
    return EnergyCanopyOutput(energy,canopy,energy.converged & canopy.converged)
