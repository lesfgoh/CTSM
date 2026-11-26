"""Source non-disturbance population loss and conservative natural-death fate."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.litter import tissue_litter_input
from ..biogeochem.turnover import carbon_total


class NumberDerivative(NamedTuple):
    derivative: jax.Array  # individuals/year, non-disturbance dndt
    disturbance: jax.Array  # individuals/year, separate unresolved patch demand
    valid: jax.Array


def mortality_number_derivative(rates,number,canopy_layer,woody,disturbance_fraction,
        years_per_day,*,logging_fraction=0.,active=True):
    """Native Mortality_Derivative, damage-off, explicit logging daily fraction.

    Canopy woody natural mortality is split between non-disturbance dndt and
    disturbance demand. Nonwoody canopy cohorts are exempt from treefall
    disturbance; understory receives all natural plus logging mortality.
    This function does not move carbon or implement harvest wood export.
    """
    m=jnp.asarray(active,bool);count=jnp.where(m,number,0.)
    total=jnp.where(m,rates.total,0.)
    fraction=jnp.asarray(disturbance_fraction);frequency=jnp.asarray(years_per_day)
    canopy=jnp.asarray(canopy_layer)==1
    treefall_fraction=jnp.where(canopy&jnp.asarray(woody,bool),fraction,0.)
    disturbance=treefall_fraction*total*count
    logging=jnp.where(m,logging_fraction,0.)/jnp.where(frequency>0.,frequency,1.)
    # Form the remaining rate before multiplying by count. At a unit
    # treefall fraction the non-disturbance loss is exactly zero.
    derivative=-((1.-treefall_fraction)*total+jnp.where(canopy,0.,logging))*count
    valid=(jnp.where(m,rates.valid&jnp.isfinite(number)&(jnp.asarray(number)>=0.)
        &jnp.isfinite(canopy_layer)&(jnp.asarray(canopy_layer)>=1)
        &(jnp.asarray(canopy_layer)==jnp.floor(jnp.asarray(canopy_layer)))
        &jnp.isfinite(logging_fraction)&(jnp.asarray(logging_fraction)>=0.),True)
        &jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.)
        &jnp.isfinite(frequency)&(frequency>0.)&jnp.isfinite(derivative)&jnp.isfinite(disturbance))
    return NumberDerivative(derivative,disturbance,valid)


class NaturalDeathProposal(NamedTuple):
    number: jax.Array  # selected count; unchanged if invalid
    dead_number: jax.Array  # non-disturbance individuals/day
    disturbance_number: jax.Array  # requires a separate patch/disturbance consumer
    litter: object  # LitterInput, kgC/patch m2/day
    seed_carbon: jax.Array  # cohort, kgC/patch m2/day from dying storage
    carbon_residual: jax.Array
    valid: jax.Array


def prepare_natural_death(plants,number,rates,canopy_layer,patch_area,root_fraction,
        tissue_parameters,storage_reproduction_fraction,disturbance_fraction,years_per_day,*,active=True):
    """Post-turnover/reproduction-release natural-death proposal, no logging.

    Source CWDInput routes remaining dying storage to root fines and its
    allom_frbstor_repro fraction to seed rain. Reproduction must already have
    been released (source SeedRain takes the entire reproductive pool).
    Per-individual surviving pools are unchanged; only number declines.
    Counts, litter, seed receipt and eventual patch disturbance must commit
    together in the host. Positive disturbance_number is not a completed
    disturbance transaction. No cohort removal, fusion or capacity change
    occurs here, and no carbon is discarded by clipping an excessive death.
    """
    m=jnp.asarray(active,bool);count=jnp.where(m,number,0.)
    derivative=mortality_number_derivative(rates,count,canopy_layer,tissue_parameters.woody,
        disturbance_fraction,years_per_day,active=m)
    dead=-derivative.derivative*years_per_day
    proposed=count-dead
    fraction=jnp.where(m,storage_reproduction_fraction,0.)
    storage=jnp.where(m,plants.carbon.storage,0.)
    safe_area=jnp.where(jnp.asarray(patch_area)>0.,patch_area,1.)
    seed=storage*fraction*dead/safe_area
    loss=plants.carbon._replace(storage=plants.carbon.storage*(1.-fraction))
    litter=tissue_litter_input(loss,dead/safe_area,plants.diameter,root_fraction,tissue_parameters,active=m)
    residual=(jnp.sum(jnp.where(m,carbon_total(plants.carbon),0.)*(proposed-count))/safe_area
        +litter.source+jnp.sum(seed))
    valid=(jnp.all(derivative.valid)&jnp.all(jnp.where(m,proposed>=0.,True))
        &jnp.isfinite(patch_area)&(jnp.asarray(patch_area)>0.)
        &jnp.all(jnp.where(m,jnp.isfinite(storage_reproduction_fraction)
            &(jnp.asarray(storage_reproduction_fraction)>=0.)&(jnp.asarray(storage_reproduction_fraction)<=1.)
            &(plants.carbon.reproduction==0.),True))
        &litter.valid&jnp.all(jnp.isfinite(seed)&(seed>=0.))
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    selected=jnp.where(valid,jnp.where(m,proposed,number),number)
    return NaturalDeathProposal(selected,dead,derivative.disturbance*years_per_day,litter,seed,residual,valid)
