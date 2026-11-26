"""Selected vertical-soil/FATES ch4_prod, before gas transport realization."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class MethaneProductionParameters(NamedTuple):
    q10: jax.Array
    reference_temperature: jax.Array  # K
    methane_fraction: jax.Array
    respiration_scale: jax.Array
    minimum_oxygen_scalar: jax.Array
    oxygen_inhibition: jax.Array
    minimum_ph: jax.Array
    maximum_ph: jax.Array


class MethaneProductionForcing(NamedTuple):
    temperature: jax.Array  # (...,physical layer), K
    thickness: jax.Array  # m
    respiration: jax.Array  # gC/m3/s actual total HR, explicit physical grid
    som_respiration: jax.Array  # gC/m2/s column total
    litter_respiration: jax.Array
    root_respiration: jax.Array  # gC/m2/s per layer, held FATES host boundary
    oxygen_scalar: jax.Array  # (...,decomposition layer), source o_scalar
    potential_nitrification: jax.Array  # gN/m3/s on explicit physical grid
    inundation: jax.Array
    lagged_inundation: jax.Array
    lagged_layer_saturation: jax.Array  # physical grid, updated before production
    annual_inundation: object = None  # source first-year sentinel represented by None
    oxygen: object = None  # only needed for diagnostic microsites switch
    ph: object = None  # only needed for optional source pH switch
    respiration_fraction: object = None  # source fphr, diagnostic ch4rmcnlim


class MethaneProduction(NamedTuple):
    methane: jax.Array  # mol CH4/m3 soil/s; source production, not a stock update
    oxygen_demand: jax.Array  # mol O2/m3 soil/s; transport must limit demand
    adjusted_fraction: jax.Array
    partition: jax.Array
    scaled_respiration: jax.Array  # molC/m2/s, before depth partition
    seasonal_factor: jax.Array  # receipt for saturated production; not annual memory
    valid: jax.Array


def methane_production(forcing,parameters,water_table_layer,*,saturated=False,anoxia=True,
        use_nitrification=True,use_ph=False,remove_cn_limitation=False,anoxic_microsites=False,annual_inundation_known=True):
    """Vertical decomposition, non-lake FATES branch of ch4_prod.

    Actual HR already carries temperature/water/N/oxygen limitations. The
    additional methanogen Q10 changes only the CH4 fraction. O2 demand divides
    off a positive o_scalar, then adds root respiration and POTENTIAL
    nitrification (not competition-limited nitrification). Beyond the mapped
    decomposition layers source o_scalar/fphr fall back to the FIRST layer.
    FATES root respiration is already vertically resolved gC/m2/s: do not
    multiply by root fractions, patch areas or another carbon conversion here.
    """
    f=forcing;p=parameters;t=jnp.asarray(f.temperature);dz=jnp.asarray(f.thickness)
    if t.ndim<1:raise ValueError('physical soil layer axis required')
    n=t.shape[-1];nd=jnp.shape(f.oxygen_scalar)[-1]
    if nd<=1 or nd>n:raise ValueError('vertical decomposition mapping requires 1 < nlevdecomp <= physical layers')
    for x in (dz,f.respiration,f.root_respiration,f.potential_nitrification,f.lagged_layer_saturation):
        if jnp.shape(x)[-1:]!=(n,):raise ValueError('explicit physical soil layer mapping required')
    if use_ph and f.ph is None:raise ValueError('explicit pH required for source pH switch')
    if anoxic_microsites and f.oxygen is None:raise ValueError('explicit oxygen required for microsites')
    if remove_cn_limitation and (f.respiration_fraction is None or jnp.shape(f.respiration_fraction)[-1:]!=(nd,)):raise ValueError('explicit source fphr mapping required')
    layer=jnp.arange(n)+1;above=layer<=jnp.asarray(water_table_layer)[...,None]
    total=jnp.asarray(f.som_respiration)+jnp.asarray(f.litter_respiration)
    seasonal=jnp.ones_like(total)
    if saturated and not anoxia and f.annual_inundation is not None:
        extra=jnp.maximum(jnp.asarray(f.inundation)-jnp.asarray(f.annual_inundation),0.)
        seasonal=jnp.where(extra>0.,(jnp.asarray(f.annual_inundation)+p.minimum_oxygen_scalar*extra)
            /jnp.where(jnp.asarray(f.inundation)>0.,f.inundation,1.),1.)
    seasonal=jnp.where(jnp.asarray(annual_inundation_known),seasonal,1.)
    base=total/12.011*seasonal*p.respiration_scale
    partition=jnp.where(total[...,None]>0.,jnp.asarray(f.respiration)*dz/jnp.where(total[...,None]>0.,total[...,None],1.),1.)
    fraction=jnp.asarray(p.methane_fraction)[...,None]*jnp.asarray(p.q10)[...,None]**((t-jnp.asarray(p.reference_temperature)[...,None])/10.)
    # j>nlevdecomp uses first layer, preserving the source mapping exactly.
    index=jnp.where(jnp.arange(n)<nd,jnp.arange(n),0)
    if remove_cn_limitation:
        fphr=jnp.take(jnp.asarray(f.respiration_fraction),index,axis=-1)
        fraction=fraction/jnp.where(fphr>0.,fphr,1.)
    if use_ph:
        ph=jnp.asarray(f.ph);enabled=(ph>p.minimum_ph)&(ph<p.maximum_ph)
        factor=10.**(-.2235*ph*ph+2.7727*ph-8.6)
        fraction=fraction*jnp.where(enabled,factor,1.)[...,None]
    if saturated:
        rising=jnp.asarray(f.lagged_inundation)<jnp.asarray(f.inundation)
        fraction=fraction*jnp.where(rising,jnp.asarray(f.lagged_inundation)
            /jnp.where(jnp.asarray(f.inundation)>0.,f.inundation,1.),1.)[...,None]
    else:
        fraction=fraction*jnp.where(~above,f.lagged_layer_saturation,1.)
    fraction=jnp.minimum(fraction,.5)
    oxygen=base[...,None]*partition/dz
    if anoxia:
        scalar=jnp.take(jnp.asarray(f.oxygen_scalar),index,axis=-1)
        oxygen=oxygen/jnp.where(scalar>0.,scalar,1.)
    oxygen=oxygen+jnp.asarray(f.root_respiration)/12.011/dz
    if use_nitrification:oxygen=oxygen+jnp.asarray(f.potential_nitrification)*2./14.
    methane=fraction*base[...,None]*partition/dz
    if anoxic_microsites:
        methane=methane/jnp.where(above,1.+jnp.asarray(p.oxygen_inhibition)[...,None]*jnp.asarray(f.oxygen),1.)
    else:methane=jnp.where(above,0.,methane)
    # No freezing gate for vertical soil: the source relies on upstream
    # liquid-water/respiration constraints; a new gate would change the model.
    valid=jnp.all(jnp.isfinite(t)&(t>0.)&jnp.isfinite(dz)&(dz>0.)
        &jnp.isfinite(methane)&(methane>=0.)&jnp.isfinite(oxygen)&(oxygen>=0.),axis=-1)
    for x in (f.respiration,f.root_respiration,f.potential_nitrification):
        valid=valid&jnp.all(jnp.isfinite(x)&(jnp.asarray(x)>=0.),axis=-1)
    for x in (f.oxygen_scalar,f.lagged_layer_saturation):
        valid=valid&jnp.all(jnp.isfinite(x)&(jnp.asarray(x)>=0.)&(jnp.asarray(x)<=1.),axis=-1)
    for x in (f.inundation,f.lagged_inundation):valid=valid&jnp.isfinite(x)&(jnp.asarray(x)>=0.)&(jnp.asarray(x)<=1.)
    if f.annual_inundation is not None:
        valid=valid&jnp.isfinite(f.annual_inundation)&(jnp.asarray(f.annual_inundation)>=0.)&(jnp.asarray(f.annual_inundation)<=1.)
    for x in (f.som_respiration,f.litter_respiration,p.methane_fraction,p.respiration_scale,p.oxygen_inhibition):
        valid=valid&jnp.isfinite(x)&(jnp.asarray(x)>=0.)
    valid=valid&jnp.isfinite(p.q10)&(jnp.asarray(p.q10)>0.)&jnp.isfinite(p.reference_temperature)&(jnp.asarray(p.reference_temperature)>0.)
    valid=valid&jnp.isfinite(p.minimum_oxygen_scalar)&(jnp.asarray(p.minimum_oxygen_scalar)>=0.)&(jnp.asarray(p.minimum_oxygen_scalar)<=1.)
    jwt=jnp.asarray(water_table_layer)
    valid=valid&jnp.isfinite(jwt)&(jwt==jnp.floor(jwt))&(jwt>=0)&(jwt<=n)
    if use_ph:valid=valid&jnp.isfinite(f.ph)&jnp.isfinite(p.minimum_ph)&jnp.isfinite(p.maximum_ph)&(p.minimum_ph<p.maximum_ph)
    if anoxic_microsites:valid=valid&jnp.all(jnp.isfinite(f.oxygen)&(jnp.asarray(f.oxygen)>=0.),axis=-1)
    if remove_cn_limitation:valid=valid&jnp.all(jnp.isfinite(f.respiration_fraction)&(jnp.asarray(f.respiration_fraction)>=0.)&(jnp.asarray(f.respiration_fraction)<=1.),axis=-1)
    return MethaneProduction(methane,oxygen,fraction,partition,base,seasonal,valid)


class VerticalRedoxLag(NamedTuple):
    value: jax.Array
    valid: jax.Array


def update_vertical_redox_lag(previous,water_table_layer,timestep,timescale):
    """Source ch4 driver update BEFORE unsaturated-column production.

    Relax toward one below the current water table and zero above it.
    A zero timescale selects instantaneous source adjustment. Return a
    proposal: persist it only with the eventual accepted gas/host record.
    """
    old=jnp.asarray(previous)
    if old.ndim<1:raise ValueError('physical layer axis required for redox memory')
    jwt=jnp.asarray(water_table_layer);dt=jnp.asarray(timestep);tau=jnp.asarray(timescale)
    saturated=jnp.arange(old.shape[-1])+1>jwt[...,None]
    decay=jnp.exp(-dt/jnp.where(tau>0.,tau,1.))[...,None]
    relaxed=jnp.where(saturated,old*decay+(1.-decay),old*decay)
    new=jnp.where((tau>0.)[...,None],relaxed,saturated.astype(old.dtype))
    valid=(jnp.all(jnp.isfinite(old)&(old>=0.)&(old<=1.),axis=-1)
        &jnp.isfinite(jwt)&(jwt==jnp.floor(jwt))&(jwt>=0)&(jwt<=old.shape[-1])
        &jnp.isfinite(dt)&(dt>0.)&jnp.isfinite(tau)&(tau>=0.)
        &jnp.all(jnp.isfinite(new)&(new>=0.)&(new<=1.),axis=-1))
    return VerticalRedoxLag(new,valid)
