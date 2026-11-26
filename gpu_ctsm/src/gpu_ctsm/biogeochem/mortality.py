"""Native normal-physiology FATES mortality rates, without plant hydraulics."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class MortalityParameters(NamedTuple):
    background: jax.Array  # fraction/year
    hydraulic_scalar: jax.Array
    hydraulic_threshold: jax.Array  # btran threshold
    starvation_scalar: jax.Array
    starvation_threshold: jax.Array  # storage / fully flushed leaf target
    cold_scalar: jax.Array
    freezing_tolerance: jax.Array  # degC
    size_rate: jax.Array
    size_inflection: jax.Array  # cm dbh; >=9.9e32 disables size term
    age_rate: jax.Array
    age_inflection: jax.Array  # years; same source disabled sentinel


class MortalityRates(NamedTuple):
    background: jax.Array
    starvation: jax.Array
    hydraulic: jax.Array
    freezing: jax.Array
    size: jax.Array
    age: jax.Array
    valid: jax.Array  # per cohort, conditional on active topology

    @property
    def total(self):
        # Native cmort+hmort+bmort+frmort+smort+asmort, damage disabled.
        return self.starvation+self.hydraulic+self.background+self.freezing+self.size+self.age


class MortalityRootTemperature(NamedTuple):
    layer: jax.Array  # zero-based source get_thaw_layer_index
    minimum_temperature: jax.Array  # K, prefix through that layer
    valid: jax.Array


def mortality_root_temperature(root_fraction,soil_temperature):
    """Native 75%-root prefix used only to gate non-hydraulic failure."""
    root,t=jnp.broadcast_arrays(jnp.asarray(root_fraction),jnp.asarray(soil_temperature))
    if root.ndim<1 or root.shape[-1]<1:raise ValueError('root/soil layer axis required')
    reached=jnp.cumsum(root,axis=-1)>=.75
    # Native fallback is its first layer, including when no threshold is met.
    layer=jnp.argmax(reached,axis=-1)
    temperature=jnp.min(jnp.where(jnp.arange(root.shape[-1])<=layer[...,None],t,jnp.inf),axis=-1)
    valid=(jnp.all(jnp.isfinite(root)&(root>=0.),axis=-1)
        &jnp.all(jnp.isfinite(t)&(t>0.),axis=-1))
    return MortalityRootTemperature(layer,temperature,valid)


def mortality_rates(storage,fully_flushed_leaf_target,diameter,age,btran,root_temperature,
        mean_temperature,leaf_habit,leaf_status,parameters,*,starvation_model=1,active=True):
    """EDMortalityFunctionsMod normal/non-hydro/tree-damage-off selection.

    Allometry must supply the fully flushed, damage/trim-adjusted leaf target;
    current leaf biomass is not the starvation denominator. Rates are annual,
    not daily death probabilities. Frozen-root protection and cold mortality
    do not require snow physics. Logging, damage, prescribed physiology and
    actual count/disturbance/litter/seed transactions remain separate producers.
    """
    if starvation_model not in (1,2):raise ValueError('native starvation model must be 1 or 2')
    m=jnp.asarray(active,bool)
    storage,target,d,age,btran,tmean=jnp.broadcast_arrays(*(jnp.asarray(x) for x in
        (storage,fully_flushed_leaf_target,diameter,age,btran,mean_temperature)))
    finite=jnp.isfinite(storage)&jnp.isfinite(target)&(target>=0.)&jnp.isfinite(d)&(d>0.)
    finite=finite&jnp.isfinite(age)&(age>=0.)&jnp.isfinite(btran)&(btran>=0.)&(btran<=1.)
    finite=finite&jnp.isfinite(tmean)&(tmean>0.)&root_temperature.valid
    storage=jnp.where(m,storage,0.);target=jnp.where(m,target,1.)
    d=jnp.where(m,d,1.);age=jnp.where(m,age,0.);btran=jnp.where(m,btran,1.)
    tmean=jnp.where(m,tmean,298.15)
    p=MortalityParameters(*(jnp.where(m,x,1.) for x in parameters))
    for value in parameters:finite=finite&jnp.isfinite(value)
    for value in (p.background,p.hydraulic_scalar,p.hydraulic_threshold,p.starvation_scalar,p.cold_scalar):
        finite=finite&(value>=0.)
    finite=finite&(p.starvation_threshold>0.)
    dormant=((jnp.asarray(leaf_habit)==2)|(jnp.asarray(leaf_habit)==3)|(jnp.asarray(leaf_habit)==4))&(jnp.asarray(leaf_status)==1)
    enabled=(~dormant)&(btran<=p.hydraulic_threshold)&(root_temperature.minimum_temperature-273.15>-2.)
    hydraulic=jnp.where(enabled,p.hydraulic_scalar*(p.hydraulic_threshold-btran)/
        jnp.where(p.hydraulic_threshold>0.,p.hydraulic_threshold,1.),0.)
    # A source zero-denominator active branch cannot be accepted as zero loss.
    finite=finite&(~enabled|(p.hydraulic_threshold>0.))
    fraction=jnp.maximum(0.,storage/jnp.maximum(target,1e-30))
    threshold=jnp.where(p.starvation_threshold>0.,p.starvation_threshold,1.)
    if starvation_model==1:
        starvation=p.starvation_scalar*jnp.maximum(0.,(p.starvation_threshold-fraction)/threshold)
    else:starvation=p.starvation_scalar*jnp.exp(-fraction/threshold)
    starvation=jnp.where(starvation<=1e-30,0.,starvation)
    freezing=p.cold_scalar*jnp.clip(1.-((tmean-273.15)-p.freezing_tolerance)/5.,0.,1.)
    size=jnp.where(p.size_inflection<9.9e32,jax.nn.sigmoid(p.size_rate*(d-p.size_inflection)),0.)
    senescence=jnp.where(p.age_inflection<9.9e32,jax.nn.sigmoid(p.age_rate*(age-p.age_inflection)),0.)
    values=(p.background,starvation,hydraulic,freezing,size,senescence)
    for value in values:finite=finite&jnp.isfinite(value)&(value>=0.)
    finite=finite&jnp.isin(leaf_habit,jnp.array([1,2,3,4]))&jnp.isin(leaf_status,jnp.array([1,2,3]))
    return MortalityRates(*(jnp.where(m,x,0.) for x in values),jnp.where(m,finite,True))
