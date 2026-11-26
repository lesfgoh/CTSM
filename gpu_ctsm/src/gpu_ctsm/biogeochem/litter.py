"""Pinned carbon-only living-tissue CWDInput and fragmenting litter update.

Mortality, seed banks, disturbance and decomposition are separate processes.
No loss is clipped to repair an invalid pool or conservation journal.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.litter import FragmentingLitter
from .turnover import active_pools,pools_valid,carbon_total


class FuelPartition(NamedTuple):
    fractions: jax.Array
    valid: jax.Array


class LitterInput(NamedTuple):
    pools: FragmentingLitter  # daily addition, kgC/patch m2
    source: jax.Array
    residual: jax.Array
    valid: jax.Array


class LitterDay(NamedTuple):
    state: FragmentingLitter
    fragmented: FragmentingLitter  # export receipt, not respiration
    scaler: jax.Array
    input: LitterInput
    residual: jax.Array
    valid: jax.Array


def litter_total(pools):
    return (jnp.sum(pools.above_wood,axis=-1)+jnp.sum(pools.below_wood,axis=(-2,-1))
        +jnp.sum(pools.leaf,axis=-1)+jnp.sum(pools.root,axis=(-2,-1)))


def litter_valid(pools):
    if pools.above_wood.shape[-1:]!=(4,) or pools.leaf.shape[-1:]!=(3,):
        raise ValueError('four CWD and three chemical classes required')
    if pools.below_wood.shape[-2:]!=(4,pools.root.shape[-1]) or pools.root.shape[-2]!=3:
        raise ValueError('matching CWD/chemical soil-layer axes required')
    valid=jnp.all(jnp.isfinite(pools.above_wood)&(pools.above_wood>=0.),axis=-1)
    for value,axis in ((pools.below_wood,(-2,-1)),(pools.leaf,-1),(pools.root,(-2,-1))):
        valid=valid&jnp.all(jnp.isfinite(value)&(value>=0.),axis=axis)
    return valid


def cold_fragmenting_litter(layers,*,batch_shape=(),dtype=None):
    """Zero source fragmenting pools; seed banks are not initialized here."""
    if layers<1:raise ValueError('at least one soil layer required')
    z=lambda shape:jnp.zeros(batch_shape+shape,dtype=dtype)
    return FragmentingLitter(z((4,)),z((4,layers)),z((3,)),z((3,layers)))


def adjust_fuel_partition(diameter,fractions):
    """FatesLitterMod adjust_SF_CWD_frac for the source's four CWD classes."""
    fractions=jnp.asarray(fractions);diameter=jnp.asarray(diameter)
    if fractions.shape[-1:]!=(4,):raise ValueError('four CWD classes required')
    f=jnp.broadcast_to(fractions,jnp.broadcast_shapes(diameter.shape,fractions.shape[:-1])+(4,))
    diameter=jnp.broadcast_to(diameter,f.shape[:-1])
    # Source default-real literals are converted to r8 on assignment. These
    # are their exact binary32 values, including the seemingly odd boundaries.
    medium=(diameter>2.5)&(diameter<=7.599999904632568)
    small=(diameter>0.6000000238418579)&(diameter<=2.5)
    twig=diameter<=0.6000000238418579
    d3=1.-f[...,3];d2=1.-(f[...,3]+f[...,2])
    p3=f.at[...,3].set(0.)/jnp.where(d3>0.,d3,1.)[...,None]
    p2=f.at[...,2:].set(0.)/jnp.where(d2>0.,d2,1.)[...,None]
    p1=jnp.zeros_like(f).at[...,0].set(jnp.sum(f,axis=-1))
    out=jnp.where(twig[...,None],p1,jnp.where(small[...,None],p2,jnp.where(medium[...,None],p3,f)))
    valid=(jnp.isfinite(diameter)&(diameter>=0.)&jnp.all(jnp.isfinite(f)&(f>=0.),axis=-1)
        &(jnp.abs(jnp.sum(f,axis=-1)-1.)<1e-10)&jnp.where(medium,d3>0.,True)
        &jnp.where(small,d2>0.,True))
    return FuelPartition(out,valid)


def tissue_litter_input(loss,density,diameter,root_fraction,parameters,*,herbivory_return=0.,active=True):
    """CWDInput living-tissue branch, after organ losses, before density changes.

    loss is kgC/individual for the day, including phenological and maintenance
    exports. herbivory_return is ONLY the consumed mass returned to litter;
    its atmospheric remainder must remain outside these pools. Root profiles
    include the top soil layer (unlike the phenology moisture scratch array).
    Parameters are already mapped to cohorts; no hidden PFT gather occurs.
    """
    m=jnp.asarray(active,bool);p=active_pools(loss,m)
    density=jnp.where(m,density,0.);diameter=jnp.where(m,diameter,10.)
    h=jnp.where(m,herbivory_return,0.);q=parameters
    woody=jnp.asarray(q.woody,bool)
    agb=jnp.where(m,q.aboveground_fraction,1.)
    leafchem=jnp.where(m[...,None],q.leaf_chemistry,jnp.array([1.,0.,0.]))
    rootchem=jnp.where(m[...,None],q.root_chemistry,jnp.array([1.,0.,0.]))
    root=jnp.where(m[...,None],root_fraction,0.)
    fuel=jnp.where(m[...,None],q.fuel_fraction,jnp.array([1.,0.,0.,0.]))
    if leafchem.shape[-1:]!=(3,) or rootchem.shape[-1:]!=(3,):raise ValueError('three chemical classes required')
    if root.ndim<2:raise ValueError('cohort/soil root axes required')
    partition=adjust_fuel_partition(diameter,fuel)
    stem=p.sapwood+p.structural
    leaves=jnp.sum(p.leaf,axis=-1)+jnp.where(woody,0.,stem)+p.reproduction+h
    wood=jnp.where(woody,stem,0.)[...,None]*partition.fractions*density[...,None]
    leaf=leaves[...,None]*density[...,None]*leafchem
    roots=(p.fine_root+p.storage)*density
    below=wood*(1.-agb[...,None])
    output=FragmentingLitter(jnp.sum(wood*agb[...,None],axis=-2),
        jnp.sum(below[...,None]*root[...,None,:],axis=-3),jnp.sum(leaf,axis=-2),
        jnp.sum(roots[...,None,None]*rootchem[..., :,None]*root[...,None,:],axis=-3))
    source=jnp.sum((carbon_total(p)+h)*density,axis=-1)
    residual=litter_total(output)-source
    valid=(pools_valid(p)&jnp.isfinite(density)&(density>=0.)&jnp.isfinite(h)&(h>=0.)
        &jnp.isfinite(agb)&(agb>=0.)&(agb<=1.)&partition.valid
        &jnp.all(jnp.isfinite(root)&(root>=0.),axis=-1)
        &jnp.where(m,jnp.abs(jnp.sum(root,axis=-1)-1.)<1e-10,True))
    for chemistry in (leafchem,rootchem):
        valid=valid&jnp.all(jnp.isfinite(chemistry)&(chemistry>=0.),axis=-1)&(jnp.abs(jnp.sum(chemistry,axis=-1)-1.)<1e-10)
    valid=jnp.all(valid,axis=-1)&litter_valid(output)&jnp.isfinite(residual)&(jnp.abs(residual)<1e-10)
    return LitterInput(output,source,residual,valid)


def fragment_litter(state,addition,parameters,temperature_scalar,moisture_scalar):
    """Source HLM-scalar CWDOut then PreDisturbanceIntegrateLitter, one day.

    Fragmentation removes OLD pools only; new additions enter after outgoing
    fluxes are calculated. The source clips its HLM temperature*moisture
    scalar to [0,1]. Rates/mass are not clipped. Inactive soil layers retain
    their pools and have zero outgoing receipts. Exports still need the HLM
    decomposition-layer mapping and unit conversion.
    """
    p=parameters;n=state.root.shape[-1]
    if not jnp.issubdtype(jnp.asarray(p.max_rooting_index).dtype,jnp.integer):raise ValueError('integer rooting-depth index required')
    if jnp.shape(p.wood_rate)[-1:]!=(4,):raise ValueError('four CWD rates required')
    t,w=jnp.broadcast_arrays(jnp.asarray(temperature_scalar),jnp.asarray(moisture_scalar))
    if t.shape[-1:]!=(n,):raise ValueError('soil scalar axis must match litter layers')
    scaler=jnp.clip(t*w,0.,1.)
    depth=jnp.maximum(p.max_rooting_index,1)
    use=jnp.arange(n)<jnp.asarray(depth)[...,None]
    wood=jnp.asarray(p.wood_rate)/365.;fine=jnp.asarray(p.fine_rate)/365.
    outgoing=FragmentingLitter(state.above_wood*wood*scaler[...,0,None],
        state.below_wood*wood[..., :,None]*scaler[...,None,:]*use[...,None,:],
        state.leaf*fine[...,None]*scaler[...,0,None],
        state.root*fine[...,None,None]*scaler[...,None,:]*use[...,None,:])
    new=jax.tree.map(lambda old,inc,out:old+inc-out,state,addition.pools,outgoing)
    residual=litter_total(new)+litter_total(outgoing)-litter_total(state)-addition.source
    valid=(litter_valid(state)&addition.valid&litter_valid(addition.pools)&litter_valid(new)&litter_valid(outgoing)
        &jnp.all(jnp.isfinite(t)&jnp.isfinite(w)&jnp.isfinite(t*w),axis=-1)
        &jnp.all(jnp.isfinite(p.wood_rate)&(jnp.asarray(p.wood_rate)>=0.),axis=-1)
        &jnp.isfinite(p.fine_rate)&(jnp.asarray(p.fine_rate)>=0.)&(p.max_rooting_index<=n)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-10))
    return LitterDay(new,outgoing,scaler,addition,residual,valid)
