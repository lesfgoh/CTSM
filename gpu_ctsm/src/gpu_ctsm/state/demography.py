"""Persistent established-cohort population and default C12 seed stocks."""
from typing import NamedTuple
import jax.numpy as jnp


class PopulationState(NamedTuple):
    number: object  # individuals, cohort
    age: object  # years, cohort
    seeds: object  # DefaultSeedBank, patch/PFT kgC/m2


def population_valid(state):
    if state.number.ndim!=1 or state.number.size<1 or state.age.shape!=state.number.shape:
        raise ValueError('matching explicit cohort count/age capacities required')
    if state.seeds.viable.ndim!=2 or min(state.seeds.viable.shape)<1 or state.seeds.germinated.shape!=state.seeds.viable.shape:
        raise ValueError('matching explicit patch/PFT seed capacities required')
    valid=jnp.asarray(True)
    for value in (state.number,state.age,*state.seeds):
        valid=valid&jnp.all(jnp.isfinite(value)&(value>=0.))
    return valid
