"""Source crown/leaf geometry on explicit fixed cohort topology."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.allometry import AllometricValue,height_allometry,maximum_leaf_allometry
from .rates import decay_coefficient_vcmax


class CrownParameters(NamedTuple):
    minimum_coefficient: jax.Array
    maximum_coefficient: jax.Array
    exponent_difference: jax.Array
    depth_p1: jax.Array
    depth_p2: jax.Array


class LeafAreaParameters(NamedTuple):
    maximum_sla: jax.Array  # source slamax, m2/gC
    nitrogen_decay_slope: jax.Array
    nitrogen_decay_intercept: jax.Array
    stem_area_scaler: jax.Array


def crown_area(diameter,height,leaf_parameters,p,spread,crown_reduction,*,leaf_mode,active=True):
    """Forward carea_allom per individual (m2); inverse is in crown_inverse."""
    if leaf_mode not in (1,2,3,4,5):raise ValueError('leaf mode must be 1..5 (static)')
    m=jnp.asarray(active,bool)
    d,cap,minimum,maximum,exponent,s,damage=jnp.broadcast_arrays(*(jnp.where(m,x,default) for x,default in
        [(diameter,1.),(leaf_parameters.maximum_diameter,30.),(p.minimum_coefficient,1.),
         (p.maximum_coefficient,1.),(leaf_parameters.p2+p.exponent_difference,1.),
         (spread,0.),(crown_reduction,0.)]))
    x=d if leaf_mode==2 else jnp.where(d<cap,d,cap)
    coefficient=s*maximum+(1.-s)*minimum
    if leaf_mode==4:
        h=jnp.where(m,height.value,1.);dh=jnp.where(m,height.derivative,0.)
        value=coefficient*(x*x*h)**exponent*(1.-damage)
        slope=value*exponent*(2./x+dh/h)
    else:
        value=coefficient*x**exponent*(1.-damage)
        slope=value*exponent/x
    if leaf_mode!=2:slope=jnp.where(d<cap,slope,0.)
    valid=(jnp.isfinite(d)&(d>0.)&jnp.isfinite(cap)&(cap>0.)&jnp.isfinite(coefficient)&(coefficient>0.)
        &jnp.isfinite(exponent)&jnp.isfinite(s)&(s>=0.)&(s<=1.)&jnp.isfinite(damage)&(damage>=0.)&(damage<1.)
        &jnp.isfinite(value)&(value>0.)&jnp.isfinite(slope))
    if leaf_mode==4:valid &= jnp.where(m,height.valid,True)
    return AllometricValue(jnp.where(m,value,0.),jnp.where(m,slope,0.),valid)


class LeafAreaIndex(NamedTuple):
    value: jax.Array
    valid: jax.Array


def leaf_area_index(leaf_carbon,area,slatop,p,vcmax25top,lai_above=0.,*,active=True):
    """tree_lai, with stable log1p inversion; area is m2 crown/individual.

    lai_above is source sum(canopy_lai(1:cl-1)), supplied explicitly. No
    nutrient, temperature or canopy-position recipe is inferred here.
    """
    m=jnp.asarray(active,bool)
    c,a,sla,maximum,vc,slope,intercept,above=jnp.broadcast_arrays(*(jnp.where(m,x,default) for x,default in
        [(leaf_carbon,0.),(area,1.),(slatop,.02),(p.maximum_sla,.04),(vcmax25top,50.),
         (p.nitrogen_decay_slope,0.),(p.nitrogen_decay_intercept,2.),(lai_above,0.)]))
    sla=sla*1000.;maximum=maximum*1000.
    k=decay_coefficient_vcmax(vc,slope,intercept)
    attenuation=jnp.exp(-k*above)
    safe_k=jnp.where(k>0.,k,1.);safe_a=jnp.where(a>0.,a,1.)
    safe_sla=jnp.where(sla>0.,sla,1.);safe_max=jnp.where(maximum>0.,maximum,1.)
    threshold=jnp.maximum((attenuation/safe_sla-1./safe_max)/safe_k,0.)
    carbon=c/safe_a
    exponential=jnp.where(carbon<=threshold,carbon,threshold)
    fraction=safe_k*safe_sla*exponential/jnp.where(attenuation>0.,attenuation,1.)
    safe_fraction=jnp.where((fraction>=0.)&(fraction<1.),fraction,0.)
    value=-jnp.log1p(-safe_fraction)/safe_k+jnp.maximum(carbon-threshold,0.)*maximum
    value=jnp.where(carbon>0.,jnp.maximum(value,0.),0.)
    valid=(jnp.isfinite(c)&(c>=0.)&jnp.isfinite(a)&(a>0.)&jnp.isfinite(sla)&(sla>0.)
        &jnp.isfinite(maximum)&(maximum>0.)&jnp.isfinite(k)&(k>0.)&jnp.isfinite(above)&(above>=0.)
        &jnp.isfinite(attenuation)&(attenuation>0.)&jnp.isfinite(fraction)&(fraction>=0.)&(fraction<1.)
        &jnp.isfinite(value))
    return LeafAreaIndex(jnp.where(m,value,0.),valid)


class CohortGeometry(NamedTuple):
    height: jax.Array
    crown_area: jax.Array  # m2/individual
    crown_depth: jax.Array  # m
    lai: jax.Array  # m2 leaf/m2 crown
    sai: jax.Array
    vai_capped: jax.Array
    valid: jax.Array


def cohort_geometry(state,allometry,crown_parameters,leaf_area_parameters,spread,vcmax25top,
        maximum_vai,*,height_mode,leaf_mode,depth_mode=1,lai_above=0.,active=True):
    """tree_lai_sai and CrownDepth; does not mutate or infer carbon pools."""
    if depth_mode not in (1,2):raise ValueError('crown depth mode must be 1 or 2 (static)')
    m=jnp.asarray(active,bool);p=allometry
    h=height_allometry(state.diameter,p.height,mode=height_mode,active=m)
    area=crown_area(state.diameter,h,p.leaf,crown_parameters,spread,p.crown_reduction,leaf_mode=leaf_mode,active=m)
    maximum=maximum_leaf_allometry(state.diameter,h,p.leaf,mode=leaf_mode,active=m)
    leaf_pools=jnp.where(m[...,None],state.carbon.leaf,0.)
    actual=jnp.sum(leaf_pools,axis=-1)
    leaf=leaf_area_index(actual,area.value,p.leaf.specific_leaf_area,leaf_area_parameters,vcmax25top,lai_above,active=m)
    flushed=maximum.value*jnp.where(m,p.canopy_trim,1.)*(1.-jnp.where(m,p.crown_reduction,0.))
    target=leaf_area_index(flushed,area.value,p.leaf.specific_leaf_area,leaf_area_parameters,vcmax25top,lai_above,active=m)
    stem_scaler=jnp.where(m,leaf_area_parameters.stem_area_scaler,.1)
    elong=jnp.where(m,p.stem_elongation,1.)
    lai=leaf.value;sai=elong*stem_scaler*target.value
    capacity=jnp.where(m,maximum_vai,1.)
    capped=lai+sai>capacity
    # Preserve source cap partition, including its -nearzero offset.
    lai=jnp.where(capped,capacity*(1.-stem_scaler)-1e-30,lai)
    sai=jnp.where(capped,capacity*stem_scaler-1e-30,sai)
    p1=jnp.where(m,crown_parameters.depth_p1,.5);p2=jnp.where(m,crown_parameters.depth_p2,1.)
    safe_h=jnp.where(m,h.value,1.)
    depth=p1*safe_h if depth_mode==1 else jnp.minimum(safe_h,p1*safe_h**p2)
    trim=jnp.where(m,p.canopy_trim,1.)
    valid=(h.valid&area.valid&maximum.valid&leaf.valid&target.valid
        &jnp.all(jnp.isfinite(leaf_pools)&(leaf_pools>=0.),axis=-1)
        &jnp.isfinite(trim)&(trim>=0.)&(trim<=1.)&jnp.isfinite(depth)&(depth>0.)&(depth<=safe_h)
        &jnp.isfinite(p1)&jnp.isfinite(p2)&jnp.isfinite(stem_scaler)&(stem_scaler>=0.)&(stem_scaler<=1.)
        &jnp.isfinite(elong)&(elong>=0.)&(elong<=1.)&jnp.isfinite(capacity)&(capacity>0.)
        &jnp.isfinite(lai)&(lai>=0.)&jnp.isfinite(sai)&(sai>=0.)
        &jnp.where(m,jnp.asarray(p.height.maximum_diameter)==jnp.asarray(p.leaf.maximum_diameter),True))
    return CohortGeometry(h.value,area.value,jnp.where(m,depth,0.),jnp.where(m,lai,0.),jnp.where(m,sai,0.),capped&m,valid)


class VegetationLayers(NamedTuple):
    total_lai: jax.Array
    total_sai: jax.Array
    exposed_lai: jax.Array
    exposed_sai: jax.Array
    count: jax.Array
    valid: jax.Array


def vegetation_layers(geometry,vai_widths,snow_depth=0.,*,active=True):
    """GetNVegLayers and VegAreaLayer on a fixed VAI capacity; no truncation.

    Strict source treeVAI>dlower_vai determines prefix count. Padded slots
    return zero. Depth uses the selected source constant physical-depth rule.
    """
    widths=jnp.asarray(vai_widths)
    if widths.ndim!=1 or widths.shape[0]==0:raise ValueError('VAI widths require a nonempty one-dimensional static capacity')
    m=jnp.asarray(active,bool)
    lai,sai,h,depth,snow=(jnp.where(m,x,default) for x,default in
        [(geometry.lai,0.),(geometry.sai,0.),(geometry.height,1.),(geometry.crown_depth,.5),(snow_depth,0.)])
    vai=lai+sai;lower=jnp.cumsum(widths)-widths
    count=jnp.sum(vai[...,None]>lower,axis=-1,dtype=jnp.int32)
    index=jnp.arange(widths.shape[0]);present=m[...,None]&(index<count[...,None])
    bottom=jnp.where(index==count[...,None]-1,vai[...,None],lower+widths)
    amount=jnp.where(present,bottom-lower,0.)
    safe_vai=jnp.where(vai>0.,vai,1.)
    tlai=amount*(lai/safe_vai)[...,None];tsai=amount*(sai/safe_vai)[...,None]
    safe_count=jnp.maximum(count,1)
    top=h[...,None]-index/safe_count[...,None]*depth[...,None]
    bot=h[...,None]-(index+1)/safe_count[...,None]*depth[...,None]
    thickness=depth/safe_count
    exposed=1.-jnp.clip((snow[...,None]-bot)/jnp.where(thickness>0.,thickness,1.)[...,None],0.,1.)
    valid=(jnp.where(m,geometry.valid,True)&jnp.all(jnp.isfinite(widths)&(widths>0.))
        &jnp.isfinite(snow)&(snow>=0.)&jnp.isfinite(vai)&(vai>=0.)&(vai<=jnp.sum(widths))
        &jnp.all(~present|(amount>=0.),axis=-1))
    return VegetationLayers(tlai,tsai,tlai*exposed,tsai*exposed,jnp.where(m,count,0),valid)
