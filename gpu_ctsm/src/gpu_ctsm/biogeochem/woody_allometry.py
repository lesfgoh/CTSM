"""Pinned FATES woody, sapwood and structural allometry, including legacy slopes."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .allometry import AllometricValue,height_allometry,maximum_leaf_allometry


class WoodyParameters(NamedTuple):
    p1: jax.Array
    p2: jax.Array
    p3: jax.Array
    p4: jax.Array
    aboveground_fraction: jax.Array
    branch_fraction: jax.Array  # source derived parameter, supplied explicitly
    leaf_area_per_sapwood_intercept: jax.Array
    leaf_area_per_sapwood_slope: jax.Array


class WoodyAllometry(NamedTuple):
    aboveground: AllometricValue
    belowground: AllometricValue
    sapwood: AllometricValue
    structural: AllometricValue
    sapwood_area: jax.Array  # m2; source leaves area uncapped when mass is capped
    sapwood_capped: jax.Array
    legacy_slope_mismatch: jax.Array  # grass stem elongation !=1
    valid: jax.Array


def aboveground_wood(diameter,height,p,wood_density,carbon_to_biomass,*,mode,active=True):
    """bagw primitives 1..5 BEFORE damage/elongation. Diameter is not capped."""
    if mode not in (1,2,3,4,5):raise ValueError('wood mode must be 1..5 (static)')
    m=jnp.asarray(active,bool)
    d,h,dh,p1,p2,p3,p4,rho,c2b,agb=jnp.broadcast_arrays(*(jnp.where(m,x,default) for x,default in
        [(diameter,1.),(height.value,1.),(height.derivative,0.),(p.p1,1.),(p.p2,1.),
         (p.p3,1.),(p.p4,1.),(wood_density,1.),(carbon_to_biomass,2.),(p.aboveground_fraction,.7)]))
    if mode==1:
        mass=agb*p1*h**p2*d**p3*rho**p4
        slope=mass*(p3/d+p2*dh/h)
    elif mode==2:
        mass=p1*d**p2/c2b;slope=p2*mass/d
    elif mode==3:
        mass=p1*(rho*d*d*h)**p2/c2b;slope=p2*mass*(2./d+dh/h)
    elif mode==4:
        mass=p1*(d*d*h)**p2*rho**p3/c2b;slope=p2*mass*(2./d+dh/h)
    else:
        mass=p1*d**p2*h**p3/c2b;slope=mass*(p2/d+p3*dh/h)
    valid=(jnp.isfinite(d)&(d>0.)&jnp.isfinite(mass)&(mass>=0.)&jnp.isfinite(slope)
        &jnp.isfinite(p1)&jnp.isfinite(p2)&jnp.isfinite(p3)&jnp.isfinite(p4))
    if mode!=2:valid &= jnp.where(m,height.valid,True)&jnp.isfinite(h)&(h>0.)&jnp.isfinite(dh)
    if mode in (1,3,4):valid &= jnp.isfinite(rho)&(rho>0.)
    if mode!=1:valid &= jnp.isfinite(c2b)&(c2b>0.)
    if mode==1:valid &= jnp.isfinite(agb)&(agb>0.)&(agb<=1.)
    return AllometricValue(jnp.where(m,mass,0.),jnp.where(m,slope,0.),valid)


def woody_allometry(diameter,height_parameters,leaf_parameters,parameters,canopy_trim,
        crown_reduction,stem_elongation,*,height_mode,leaf_mode,wood_mode,sapwood_mode=1,active=True):
    """bagw/bbgw/bsap/bdead source wrappers on the shared PFT configuration.

    AllometricValue.derivative preserves the source diagnostic. In grass mode
    source bsap applies stem elongation a second time, then overwrites its
    derivative without that extra factor. AD differentiates the actual mass;
    legacy_slope_mismatch marks this source inconsistency explicitly.
    """
    if sapwood_mode not in (1,2):raise ValueError('sapwood mode must be 1 or 2 (static)')
    m=jnp.asarray(active,bool)
    h=height_allometry(diameter,height_parameters,mode=height_mode,active=m)
    maximum=maximum_leaf_allometry(diameter,h,leaf_parameters,mode=leaf_mode,active=m)
    raw=aboveground_wood(diameter,h,parameters,leaf_parameters.wood_density,
        leaf_parameters.carbon_to_biomass,mode=wood_mode,active=m)
    d,trim,damage,elong,agb,branch,intercept,slp,sla,rho,c2b=jnp.broadcast_arrays(*(jnp.where(m,x,default) for x,default in
        [(diameter,1.),(canopy_trim,1.),(crown_reduction,0.),(stem_elongation,1.),
         (parameters.aboveground_fraction,.7),(parameters.branch_fraction,.2),
         (parameters.leaf_area_per_sapwood_intercept,1.),(parameters.leaf_area_per_sapwood_slope,0.),
         (leaf_parameters.specific_leaf_area,.02),(leaf_parameters.wood_density,.6),(leaf_parameters.carbon_to_biomass,2.)]))
    above=raw.value*elong*(1.-branch*damage)
    da=raw.derivative*elong*(1.-branch*damage)
    below=raw.value*elong*(1./agb-1.)
    db=raw.derivative*elong*(1./agb-1.)
    capped=jnp.zeros_like(above,bool)
    if sapwood_mode==1:
        # Source uses fully flushed, UNDAMAGED trimmed leaves in this call.
        leaf=maximum.value*trim;dl=maximum.derivative*trim
        la_per_sa=intercept+h.value*slp
        safe=jnp.where(la_per_sa>0.,la_per_sa,1.)
        area=sla*leaf*1000./(safe*10000.)
        conversion=sla*1000.*rho*1000./(c2b*10000.)
        term=h.value/safe
        raw_sap=conversion/agb*term*leaf
        raw_ds=conversion/agb*(leaf*intercept/safe**2*h.derivative+term*dl)
        reduction=elong*(1.-agb*branch*damage)
        sap=raw_sap*reduction;ds=raw_ds*reduction
        cap=.95*(above+below)
        capped=sap>cap
        sap=jnp.where(capped,cap,sap)
        ds=jnp.where(capped,.95*(da+db),ds)
    else:
        area=jnp.pi*(d/2.)**2/10000.
        sap=elong*(above+below)
        ds=da+db  # preserve the source's final overwrite
    if wood_mode==1:
        structural=above/agb;dd=da/agb
    else:
        structural=above+below-sap;dd=da+db-ds
    valid=(raw.valid&h.valid&maximum.valid
        &jnp.isfinite(agb)&(agb>0.)&(agb<=1.)&jnp.isfinite(branch)&(branch>=0.)&(branch<=1.)
        &jnp.isfinite(trim)&(trim>=0.)&(trim<=1.)&jnp.isfinite(damage)&(damage>=0.)&(damage<=1.)
        &jnp.isfinite(elong)&(elong>=0.)&(elong<=1.)
        &jnp.isfinite(area)&(area>=0.)&jnp.isfinite(sap)&(sap>=0.)&jnp.isfinite(ds)
        &jnp.isfinite(structural)&(structural>=0.)&jnp.isfinite(dd))
    if sapwood_mode==1:
        valid &= jnp.isfinite(intercept)&jnp.isfinite(slp)&(la_per_sa>0.)
        valid &= jnp.isfinite(sla)&(sla>0.)&jnp.isfinite(rho)&(rho>0.)&jnp.isfinite(c2b)&(c2b>0.)
    valid &= jnp.where(m,jnp.asarray(height_parameters.maximum_diameter)==jnp.asarray(leaf_parameters.maximum_diameter),True)
    result=lambda value,slope:AllometricValue(jnp.where(m,value,0.),jnp.where(m,slope,0.),valid)
    return WoodyAllometry(result(above,da),result(below,db),result(sap,ds),result(structural,dd),
        jnp.where(m,area,0.),capped&m,(sapwood_mode==2)&m&(elong!=1.),valid)


class AllocationTargets(NamedTuple):
    leaf: jax.Array
    fine_root: jax.Array
    sapwood: jax.Array
    structural: jax.Array
    storage: jax.Array
    valid: jax.Array


def allocation_targets(leaf_root,woody):
    """Flatten source target masses for allocation while retaining curve diagnostics separately."""
    return AllocationTargets(leaf_root.leaf,leaf_root.fine_root,woody.sapwood.value,
        woody.structural.value,leaf_root.storage,leaf_root.valid&woody.valid)
