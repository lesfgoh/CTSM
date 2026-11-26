"""FATES storage throttling and whole-plant maintenance respiration."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class RespirationReduction(NamedTuple):
    fraction: jax.Array
    factor: jax.Array
    valid: jax.Array


def storage_respiration_reduction(storage,target,curvature,intercept,*,active=True):
    """storage_fraction_of_target and LowstorageMainRespReduction source laws.

    target is the source fully-flushed leaf-carbon target, NOT automatically
    the PARTEH storage target. Curvature/intercept are explicit PFT parameters.
    Zero-curvature endpoint derivatives are chosen zero; topology is discrete.
    """
    m=jnp.asarray(active,bool)
    storage,target,c,i=jnp.broadcast_arrays(*(jnp.where(m,x,default) for x,default in
        [(storage,0.),(target,1.),(curvature,.5),(intercept,0.)]))
    fraction=jnp.maximum(0.,storage/jnp.maximum(target,1e-30))
    f=jnp.minimum(fraction,1.)
    interior=(c>0.)&(c!=1.)
    safe=jnp.where(interior,c,.5)
    ratio=jnp.expm1(f*jnp.log(safe))/jnp.expm1(jnp.log(safe))
    ratio=jnp.where(c==1.,f,jnp.where(c==0.,jnp.where(f>0.,1.,0.),ratio))
    factor=jnp.where(fraction<1.,1.-i+i*ratio,1.)
    valid=(jnp.isfinite(storage)&(storage>=0.)&jnp.isfinite(target)&(target>=0.)
        &jnp.isfinite(c)&(c>=0.)&jnp.isfinite(i)&(i>=0.)&(i<=1.)
        &jnp.isfinite(fraction)&jnp.isfinite(factor)&(factor>=0.)&(factor<=1.))
    return RespirationReduction(jnp.where(m,fraction,0.),jnp.where(m,factor,0.),valid)


class MaintenanceParameters(NamedTuple):
    base_rate: jax.Array  # kgC/kgN/s
    q10: jax.Array
    aboveground_fraction: jax.Array
    branch_fraction: jax.Array
    sapwood_n_per_c: jax.Array  # kgN/kgC, carbon-only PARTEH stoichiometry
    fine_root_n_per_c: jax.Array
    fixation_respiration_fraction: jax.Array
    woody: jax.Array


class MaintenanceRespiration(NamedTuple):
    leaf: jax.Array
    stem: jax.Array
    coarse_root: jax.Array
    fine_root: jax.Array  # includes fixation surcharge
    fixation_cost: jax.Array
    nitrogen_fixation: jax.Array  # kgN/individual/s
    total: jax.Array  # kgC/individual/s
    valid: jax.Array


def plant_maintenance_respiration(sapwood_carbon,fine_root_carbon,leaf_dark_respiration,
        vegetation_temperature,soil_temperature,root_fraction,reduction,parameters,*,
        crown_reduction=0.,active=True):
    """Carbon-only FatesPlantRespPhotosynthMod, including RootLayerNFixation.

    Leaf dark respiration is kgC/individual/s ALREADY storage-throttled by
    scale_leaf_fluxes_to_cohort; it is not multiplied by reduction again.
    Other inputs omit the trailing soil axis. Soil/root arrays end in that
    axis and must explicitly broadcast onto any cohort axes. Use the source
    hydrologic soil prefix, with root fractions normalized over that prefix.
    Crown reduction is an explicit output of the source crown-damage mapping.
    """
    m=jnp.asarray(active,bool)
    vals=[sapwood_carbon,fine_root_carbon,leaf_dark_respiration,vegetation_temperature,
        reduction,crown_reduction,*parameters[:-1]]
    defaults=[0.,0.,0.,293.15,1.,0.,0.,2.,.7,.2,.01,.02,0.]
    vals=jnp.broadcast_arrays(*(jnp.where(m,x,d) for x,d in zip(vals,defaults)))
    sap,root,leaf,tv,f,damage,base,q10,agb,branch,sap_nc,root_nc,nfix_fraction=vals
    woody=jnp.asarray(parameters.woody,bool)&m
    ts,rf=jnp.broadcast_arrays(soil_temperature,root_fraction)
    if ts.ndim<1 or ts.shape[-1]<1:raise ValueError('a soil/root layer axis is required')
    ts=jnp.where(m[...,None],ts,293.15);rf=jnp.where(m[...,None],rf,0.)
    denominator=1.-agb*branch*damage
    below=sap*(1.-agb)/jnp.where(denominator>0.,denominator,1.)
    above=sap-below
    wood_factor=q10**((tv-293.15)/10.)
    soil_factor=q10[...,None]**((ts-293.15)/10.)
    weighted=jnp.sum(soil_factor*rf,axis=-1)
    stem=jnp.where(woody,above*sap_nc*base*wood_factor*f,0.)
    coarse=jnp.where(woody,below*sap_nc*base*weighted*f,0.)
    fine_layers=root[...,None]*root_nc[...,None]*base[...,None]*soil_factor*rf*f[...,None]
    extra=fine_layers*nfix_fraction[...,None]
    dt=ts-273.15
    cost=-6.25*(jnp.exp(-3.62+.27*dt*(1.-.5*dt/25.15))-2.)
    fine=jnp.sum(fine_layers+extra,axis=-1)
    fixed=jnp.sum(extra/cost,axis=-1)
    total=leaf+stem+coarse+fine
    valid=(jnp.isfinite(sap)&(sap>=0.)&jnp.isfinite(root)&(root>=0.)
        &jnp.isfinite(leaf)&(leaf>=0.)&jnp.isfinite(tv)&(tv>=180.)&(tv<=350.)
        &jnp.isfinite(f)&(f>=0.)&(f<=1.)&jnp.isfinite(damage)&(damage>=0.)&(damage<=1.)
        &jnp.isfinite(base)&(base>=0.)&jnp.isfinite(q10)&(q10>0.)
        &jnp.isfinite(agb)&(agb>=0.)&(agb<=1.)&jnp.isfinite(branch)&(branch>=0.)&(branch<=1.)
        &(denominator>0.)&jnp.isfinite(sap_nc)&(sap_nc>=0.)&jnp.isfinite(root_nc)&(root_nc>=0.)
        &jnp.isfinite(nfix_fraction)&(nfix_fraction>=0.)
        &jnp.all(jnp.isfinite(ts)&(ts>=180.)&(ts<=350.)&jnp.isfinite(rf)&(rf>=0.)
            &jnp.isfinite(cost)&(cost>0.),axis=-1)
        &jnp.where(m,jnp.abs(jnp.sum(rf,axis=-1)-1.)<1e-10,True)
        &jnp.isfinite(total)&(total>=0.)&jnp.isfinite(fixed)&(fixed>=0.))
    zero=lambda value:jnp.where(m,value,0.)
    return MaintenanceRespiration(*(zero(x) for x in [leaf,stem,coarse,fine,jnp.sum(extra,axis=-1),fixed,total]),valid)
