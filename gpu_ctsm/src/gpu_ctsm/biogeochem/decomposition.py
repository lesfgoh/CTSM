"""Selected FATES CENTURY cascade coefficients, rates and reaction receipts.

These proposals precede the HLM vertical-transport/state-update transaction.
Nitrogen competition is an explicit upstream input, not assumed unlimited.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp

POOL_NAMES=('metabolic_litter','cellulose_litter','lignin_litter','active_som','slow_som','passive_som')
DONOR=jnp.array([0,1,2,3,3,4,4,5],dtype=jnp.int32)
RECEIVER=jnp.array([3,3,4,4,5,3,5,3],dtype=jnp.int32)


class CenturyCascade(NamedTuple):
    path: jax.Array  # (..., decomposition layer, eight transitions)
    respiration: jax.Array
    valid: jax.Array


class CenturyRates(NamedTuple):
    value: jax.Array  # (..., decomposition layer, six pools), s^-1
    valid: jax.Array


class CarbonCascadeProposal(NamedTuple):
    carbon_after_reactions: jax.Array  # gC/m3, needs transport and outer commit
    source_increment: jax.Array  # gC/m3/timestep, source for vertical transport
    potential_loss: jax.Array  # gC/m3/s, eight transitions
    actual_loss: jax.Array
    respiration: jax.Array
    transfer: jax.Array
    mineral_nitrogen: jax.Array  # actual potential-N demand, gN/m3/s; positive immobilization
    residual: jax.Array  # gC/m3, per layer
    valid: jax.Array
    flux_valid: jax.Array  # source/fluxes valid before concurrent transport


def century_cascade(sand_percent,respiration_fractions):
    """init_decompcascade_bgc texture paths and ordinary FATES transitions.

    Six supplied respiration fractions correspond to L1S1,L2S1,L3S2,S2S1,
    S2S3,S3S1. Active-SOM respiration and its two paths depend on sand %.
    CWD is handled by FATES and has no seventh soil pool/duplicate transition.
    """
    sand=jnp.asarray(sand_percent);rf=jnp.asarray(respiration_fractions)
    if sand.ndim<1 or rf.shape[-1:]!=(6,):raise ValueError('soil-layer sand and six respiration fractions required')
    batch=jnp.broadcast_shapes(sand.shape[:-1],rf.shape[:-1]);n=sand.shape[-1]
    sand=jnp.broadcast_to(sand,batch+(n,));rf=jnp.broadcast_to(rf,batch+(6,))
    t=.85-.68*.01*(100.-sand)
    slow=1.-.004/(1.-t);passive=.004/(1.-t)
    one=jnp.ones_like(sand)
    path=jnp.stack((one,one,one,slow,passive,one*(.42/.45),one*(.03/.45),one),axis=-1)
    r=lambda i:jnp.broadcast_to(rf[...,i,None],sand.shape)
    respiration=jnp.stack((r(0),r(1),r(2),t,t,r(3),r(4),r(5)),axis=-1)
    valid=(jnp.all(jnp.isfinite(sand)&(sand>=0.)&(sand<=100.),axis=-1)
        &jnp.all(jnp.isfinite(rf)&(rf>=0.)&(rf<=1.),axis=-1)
        &jnp.all(jnp.isfinite(path)&(path>=0.)&(path<=1.),axis=(-2,-1)))
    return CenturyCascade(path,respiration,valid)


def century_rate_constants(lifetime_years,scalars,*,days_per_year,spinup_multiplier=1.):
    """Source per-second six-pool rates, before path fractions/N competition.

    Supply duplicated tau_l2_l3 in pool slots 2/3. spinup_multiplier is the
    final explicit source geographical acceleration term, or one for normal
    spinup_state=0. This function does not select accelerated-spinup settings.
    """
    tau=jnp.asarray(lifetime_years);year=jnp.asarray(days_per_year)
    if tau.shape[-1:]!=(6,):raise ValueError('six source pool lifetimes required')
    base=1./(86400.*year[...,None]*tau)
    multiplier=jnp.asarray(spinup_multiplier)
    if multiplier.ndim>0 and multiplier.shape[-1] not in (1,6):
        raise ValueError('spinup multiplier must be scalar or carry a pool axis of one/six')
    # Preserve source multiplication order: base*T*W*depth*oxygen*spinup.
    value=(base[...,None,:]*scalars.temperature[...,None]*scalars.moisture[...,None]
        *scalars.depth[...,None]*scalars.oxygen[...,None]*multiplier[...,None,:]
        if multiplier.ndim>0 else base[...,None,:]*scalars.temperature[...,None]
        *scalars.moisture[...,None]*scalars.depth[...,None]*scalars.oxygen[...,None]*multiplier)
    valid=(scalars.valid&jnp.all(jnp.isfinite(tau)&(tau>0.),axis=-1)&jnp.isfinite(year)&(year>0.)
        &jnp.all(jnp.isfinite(value)&(value>=0.),axis=(-2,-1))
        &(tau[...,1]==tau[...,2])
        &(jnp.all(jnp.isfinite(multiplier)&(multiplier>0.),axis=-1) if multiplier.ndim>0
            else jnp.isfinite(multiplier)&(multiplier>0.)))
    if multiplier.ndim>0 and multiplier.shape[-1]==6:
        valid=valid&(multiplier[...,1]==multiplier[...,2])
    for factor in scalars[:4]:
        valid=valid&jnp.all(jnp.isfinite(factor)&(factor>=0.),axis=-1)
    return CenturyRates(value,valid)


def fates_litter_pool_flux(chemical_flux):
    """(..., labile/cellulose/lignin, layer) -> (..., layer, six pools), g/m3/s."""
    flux=jnp.asarray(chemical_flux)
    if flux.ndim<2 or flux.shape[-2]!=3:raise ValueError('three chemical classes and decomposition-layer axis required')
    litter=jnp.moveaxis(flux,-2,-1)
    return jnp.concatenate((litter,jnp.zeros_like(litter)),axis=-1)


def carbon_cascade_proposal(carbon,input_flux,rates,cascade,potential_mineral_nitrogen,
        immobilization_fraction,timestep):
    """Potential/actual CENTURY carbon flux then CNCStateUpdate1 source increment.

    Pools and inputs use (...,layer,pool); N demand uses (...,layer,transition).
    Positive potential N demand alone triggers multiplication by layer fpi.
    Rates, demand and fpi must all come from the SAME step's upstream model.
    Incoming litter is not decomposed during this step. New negative carbon
    invalidates the proposal; no respiration/export is capped as a repair.
    The increment is what the source passes to vertical transport. The
    reaction-only carbon field is a diagnostic/candidate for zero transport.
    """
    carbon=jnp.asarray(carbon);incoming=jnp.broadcast_to(input_flux,carbon.shape)
    if carbon.ndim<2 or carbon.shape[-1]!=6:raise ValueError('layer and six-pool axes required')
    n=carbon.shape[-2]
    if (rates.value.shape[-2:]!=(n,6) or cascade.path.shape[-2:]!=(n,8)
            or cascade.respiration.shape[-2:]!=(n,8)):
        raise ValueError('matching layer/pool/transition capacities required')
    stock=jnp.take(carbon,DONOR,axis=-1);k=jnp.take(rates.value,DONOR,axis=-1)
    enabled=(stock>0.)&(k>0.)
    potential=jnp.where(enabled,stock*k*cascade.path,0.)
    demand=jnp.broadcast_to(potential_mineral_nitrogen,potential.shape)
    fpi=jnp.broadcast_to(immobilization_fraction,carbon.shape[:-1])
    actual=potential*jnp.where((stock>0.)&(demand>0.),fpi[...,None],1.)
    nitrogen=jnp.where(stock>0.,demand*jnp.where(demand>0.,fpi[...,None],1.),0.)
    hr=cascade.respiration*actual;transfer=(1.-cascade.respiration)*actual
    dt=jnp.asarray(timestep)
    # Reference updates the source vector serially in transition order.
    def update(i,increment):
        increment=increment.at[...,DONOR[i]].add(-(hr[...,i]+transfer[...,i])*dt[...,None])
        return increment.at[...,RECEIVER[i]].add(transfer[...,i]*dt[...,None])
    source=jax.lax.fori_loop(0,8,update,incoming*dt[...,None,None])
    candidate=carbon+source
    residual=jnp.sum(candidate-carbon-incoming*dt[...,None,None],axis=-1)+jnp.sum(hr,axis=-1)*dt[...,None]
    path_sums=jnp.stack([jnp.sum(jnp.where(DONOR==i,cascade.path,0.),axis=-1) for i in range(6)],axis=-1)
    source_residual=jnp.sum(source-incoming*dt[...,None,None],axis=-1)+jnp.sum(hr,axis=-1)*dt[...,None]
    flux_valid=(rates.valid&cascade.valid&jnp.isfinite(dt)&(dt>0.)
        &jnp.all(jnp.isfinite(rates.value)&(rates.value>=0.),axis=(-2,-1))
        &jnp.all(jnp.isfinite(cascade.path)&(cascade.path>=0.)&(cascade.path<=1.),axis=(-2,-1))
        &jnp.all(jnp.abs(path_sums-1.)<1e-12,axis=(-2,-1))
        &jnp.all(jnp.isfinite(cascade.respiration)&(cascade.respiration>=0.)&(cascade.respiration<=1.),axis=(-2,-1))
        &jnp.all(jnp.isfinite(carbon)&(carbon>=0.)&jnp.isfinite(incoming)&(incoming>=0.)
            &jnp.isfinite(source),axis=(-2,-1))
        &jnp.all(jnp.isfinite(demand),axis=(-2,-1))
        &jnp.all(jnp.where(potential==0.,demand==0.,True),axis=(-2,-1))
        &jnp.all(jnp.isfinite(fpi)&(fpi>=0.)&(fpi<=1.),axis=-1)
        &jnp.all(jnp.isfinite(source_residual)&(jnp.abs(source_residual)<1e-9),axis=-1))
    valid=(flux_valid&jnp.all(jnp.isfinite(candidate)&(candidate>=0.),axis=(-2,-1))
        &jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<1e-9),axis=-1))
    return CarbonCascadeProposal(candidate,source,potential,actual,hr,transfer,nitrogen,residual,valid,flux_valid)
