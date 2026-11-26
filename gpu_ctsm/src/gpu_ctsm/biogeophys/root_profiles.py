"""Source root-profile modes and nonhydraulic PFT stress/uptake mapping."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .soil_hydraulics import root_profile as two_exponential_profile,root_uptake,RootUptake


class RootProfile(NamedTuple):
    fractions: jax.Array  # trailing physical soil layer; optional preceding PFT axis
    valid: jax.Array


def source_root_profile(interfaces,a,b=1.,*,mode,active_layers=None,active=True):
    """set_root_fraction modes 1 beta, 2 midpoint exponential, 3 two exponentials.

    Interfaces use metres. Mode 1's beta exponent converts depth to cm;
    mode 2 deliberately has no layer-thickness factor. Source normalization
    and largest-bin roundoff correction are preserved. Empty active prefixes
    are invalid; no roots are invented in an inaccessible layer.
    """
    if mode not in (1,2,3):raise ValueError('root mode must be 1..3 (static)')
    edges=jnp.asarray(interfaces)
    if edges.ndim!=1 or edges.size<2:raise ValueError('interfaces require a common nonempty 1-D grid')
    n=edges.size-1;m=jnp.asarray(active,bool)
    count=n if active_layers is None else jnp.asarray(active_layers)
    if not jnp.issubdtype(jnp.asarray(count).dtype,jnp.integer):raise ValueError('active_layers must be integer')
    aa,bb,count=jnp.broadcast_arrays(jnp.where(m,a,.976 if mode==1 else 3.),jnp.where(m,b,1.),jnp.where(m,count,n))
    count=jnp.minimum(count,n)  # source max rooting-depth index is capped by soil count
    mask=jnp.arange(n)<count[...,None]
    if mode==3:
        fraction=two_exponential_profile(edges,aa,bb,active_layers=count)
        valid=jnp.isfinite(aa)&(aa>=0.)&jnp.isfinite(bb)&(bb>=0.)&((aa+bb)>0.)
    else:
        if mode==1:
            raw=aa[...,None]**(edges[:-1]*100.)-aa[...,None]**(edges[1:]*100.)
            valid=jnp.isfinite(aa)&(aa>0.)&(aa<1.)
        else:
            raw=jnp.exp(-aa[...,None]*.5*(edges[:-1]+edges[1:]))
            valid=jnp.isfinite(aa)&(aa>=0.)
        raw=jnp.where(mask,raw,0.);total=jnp.sum(raw,axis=-1)
        fraction=raw/jnp.where(total>0.,total,1.)[...,None]
        correction=1.-jnp.sum(fraction,axis=-1)
        fraction=fraction+jax.nn.one_hot(jnp.argmax(fraction,axis=-1),n)*correction[...,None]
        valid &= total>0.
    valid &= ((count>=1)&(count<=n)&jnp.all(jnp.isfinite(edges))&(edges[0]==0.)
        &jnp.all(jnp.diff(edges)>0.)&jnp.all(jnp.isfinite(fraction)&(fraction>=0.),axis=-1))
    return RootProfile(jnp.where((m&valid)[...,None],fraction,jnp.where(m[...,None],jnp.nan,0.)),valid)


class MappedPFT(NamedTuple):
    values: jax.Array
    valid: jax.Array


def map_pft(values,indices,*,trailing_axes=0,active=True):
    """Gather (..., PFT, [physical axes]) into (..., cohort, [physical axes])."""
    values=jnp.asarray(values);ids=jnp.asarray(indices)
    if trailing_axes<0 or values.ndim<trailing_axes+1 or ids.ndim<1:
        raise ValueError('PFT values/indices require explicit PFT/cohort axes')
    if not jnp.issubdtype(ids.dtype,jnp.integer):raise ValueError('PFT indices must be integers')
    axis=values.ndim-trailing_axes-1;n=values.shape[axis]
    if n<1:raise ValueError('PFT axis must be nonempty')
    ids,mask=jnp.broadcast_arrays(ids,jnp.asarray(active,bool))
    batch=jnp.broadcast_shapes(values.shape[:axis],ids.shape[:-1])
    table=jnp.broadcast_to(values,batch+values.shape[axis:])
    present=mask&(ids>=0)&(ids<n)
    index=jnp.broadcast_to(jnp.where(present,ids,0),batch+ids.shape[-1:])
    for _ in range(trailing_axes):index=index[...,None]
    gathered=jnp.take_along_axis(table,index,axis=len(batch))
    valid=jnp.broadcast_to(~mask|present,batch+ids.shape[-1:])
    payload=jnp.broadcast_to(present,batch+ids.shape[-1:])
    for _ in range(trailing_axes):payload=payload[...,None]
    return MappedPFT(jnp.where(payload,gathered,jnp.zeros_like(gathered)),valid)


class PFTStress(NamedTuple):
    stress: jax.Array  # (...,PFT)
    fractions: jax.Array  # (...,PFT,soil); already stress-normalized
    valid: jax.Array


def pft_root_stress(suction,temperature,liquid_volume,porosity,profiles,closing_suction,opening_suction,
        *,effective_porosity=None,active=True):
    """EDBtranMod PFT loop, using a shared column and PFT-specific profiles."""
    m=jnp.asarray(active,bool)
    def layer(x):return jnp.asarray(x)[...,None,:]
    profile=jnp.where(m[...,None],profiles,0.)
    closing=jnp.where(m,closing_suction,-150000.);opening=jnp.where(m,opening_suction,-500.)
    out=root_uptake(layer(suction),layer(temperature),layer(liquid_volume),layer(porosity),profile,
        0.,closing,opening,effective_porosity=None if effective_porosity is None else layer(effective_porosity))
    valid=out.valid&jnp.where(m,jnp.abs(jnp.sum(profile,axis=-1)-1.)<1e-10,True)
    return PFTStress(jnp.where(m,out.stress,0.),jnp.where(m[...,None],out.fractions,0.),valid)


class RootDistribution(NamedTuple):
    stress: jax.Array  # diagnostic patch BTRAN
    fractions: jax.Array  # already processed host rootr, trailing soil layer
    valid: jax.Array


class PFTRootBoundary(NamedTuple):
    distribution: RootDistribution
    cohort_stress: jax.Array
    pft_stress: jax.Array
    pft_weights: jax.Array
    valid: jax.Array


def aggregate_pft_roots(stress,cohort_pft,previous_conductance,*,active_pft=True,active_cohort=True):
    """EDBtranMod: lagged g_sb_laweight aggregation; equal-PFT zero-sum fallback.

    Conductance ALREADY includes cohort leaf area. Do not multiply it by
    density/footprint again. Equal fallback includes unoccupied real PFTs.
    Source rootr renormalization occurs only for total>1e-10 and error>1e-10.
    """
    n=stress.stress.shape[-1]
    if not jnp.issubdtype(jnp.asarray(cohort_pft).dtype,jnp.integer):raise ValueError('PFT indices must be integer')
    pft_stress,pm=jnp.broadcast_arrays(stress.stress,jnp.asarray(active_pft,bool))
    pft_stress=jnp.where(pm,pft_stress,0.)
    ids,cm,g=jnp.broadcast_arrays(cohort_pft,jnp.asarray(active_cohort,bool),previous_conductance)
    present=cm&(ids>=0)&(ids<n)
    safe=jnp.where(present,ids,0)
    mapped=map_pft(pft_stress,ids,active=cm)
    assigned=map_pft(pm,safe,active=cm)
    g=jnp.where(cm,g,0.)
    pftg=jnp.sum(jax.nn.one_hot(safe,n)*jnp.where(present,g,0.)[...,None],axis=-2)
    pftg=jnp.where(pm,pftg,0.);total=jnp.sum(pftg,axis=-1)
    count=jnp.sum(pm,axis=-1)
    weights=jnp.where((total>0.)[...,None],pftg/jnp.where(total>0.,total,1.)[...,None],
        pm/jnp.maximum(count,1)[...,None])
    fractions=jnp.sum(jnp.where(pm[...,None],stress.fractions,0.)*weights[...,None],axis=-2)
    diagnostic=jnp.sum(jnp.where(pm,stress.stress,0.)*weights,axis=-1)
    root_total=jnp.sum(fractions,axis=-1)
    renormalize=(jnp.abs(1.-root_total)>1e-10)&(root_total>1e-10)
    fractions=jnp.where(renormalize[...,None],fractions/jnp.where(root_total>0.,root_total,1.)[...,None],fractions)
    root_total=jnp.sum(fractions,axis=-1)
    valid=(jnp.all(jnp.where(pm,stress.valid,True),axis=-1)&(count>0)
        &jnp.all(mapped.valid&assigned.valid&(~cm|assigned.values),axis=-1)
        &jnp.all(~cm|(jnp.isfinite(g)&(g>=0.)),axis=-1)&jnp.isfinite(diagnostic)&(diagnostic>=0.)
        &jnp.all(jnp.isfinite(fractions)&(fractions>=0.),axis=-1)
        &((jnp.abs(root_total-1.)<1e-10)|(root_total<=1e-30)))
    distribution=RootDistribution(diagnostic,fractions,valid)
    return PFTRootBoundary(distribution,mapped.values,pft_stress,weights,valid)


def consume_root_distribution(distribution,transpiration):
    """Use host rootr once; never apply soil-activity weighting a second time."""
    f=distribution.fractions;t=jnp.asarray(transpiration)
    total=jnp.sum(f,axis=-1)
    unmet=jnp.where(total>1e-30,0.,t)
    valid=(distribution.valid&jnp.isfinite(distribution.stress)&(distribution.stress>=0.)
        &(distribution.stress<=1.+1e-12)&jnp.isfinite(t)&(t>=0.)&jnp.all(jnp.isfinite(f)&(f>=0.),axis=-1)
        &((jnp.abs(total-1.)<1e-10)|(total<=1e-30)))
    return RootUptake(distribution.stress,f,f*t[...,None],unmet,valid)


def column_root_uptake(distribution, transpiration, patch_weight):
    """SoilWaterPlantSinkMod area- and transpiration-weighted root sink.

    Inputs describe one column, with leading patch slots. Patch transpiration
    is per patch area. Zero-weight slots can contain unused payloads.
    """
    weight = jnp.asarray(patch_weight)
    rate = jnp.asarray(transpiration)
    if (weight.ndim != 1 or rate.shape != weight.shape
            or distribution.fractions.ndim != 2
            or distribution.fractions.shape[0] != weight.size
            or jnp.shape(distribution.stress) != weight.shape
            or jnp.shape(distribution.valid) != weight.shape):
        raise ValueError('one weight, transpiration rate and root profile per patch required')
    active = weight > 0.
    rate = jnp.where(active, rate, 0.)
    patch = consume_root_distribution(RootDistribution(
        jnp.where(active, distribution.stress, 0.),
        jnp.where(active[:, None], distribution.fractions, 0.),
        ~active | distribution.valid), rate)
    uptake = jnp.sum(weight[:, None] * patch.sink, axis=0)
    total = jnp.sum(weight * rate)
    unmet = jnp.sum(weight * patch.unmet_demand)
    fractions = uptake / jnp.where(total > 0., total, 1.)
    stress = jnp.sum(weight * patch.stress)
    valid = (jnp.all(jnp.isfinite(weight) & (weight >= 0.))
             & (jnp.abs(jnp.sum(weight) - 1.) < 1e-12)
             & jnp.all(~active | patch.valid))
    return RootUptake(stress, fractions, uptake, unmet, valid)


def prepare_pft_root_boundary(grid,soil,hydraulics,profiles,closing_suction,opening_suction,
        cohort_pft,previous_conductance,*,hydrologic_layers=None,active_pft=True,active_cohort=True):
    """Shared-column soil boundary -> source PFT stress and lagged host uptake."""
    from .soil_domain import layer_count,hydrologic_grid,hydrologic_parameters,take_hydrologic
    from .soil_water import matric_suction
    h=layer_count(grid,hydrologic_layers);hg=hydrologic_grid(grid,h)
    p=hydrologic_parameters(hydraulics,grid,h)
    liquid=soil.liquid[...,:h];ice=soil.ice[...,:h]
    stress=pft_root_stress(matric_suction(liquid,hg,p),soil.temperature[...,:h],liquid/(1000.*hg.thickness),
        p.porosity,take_hydrologic(profiles,grid,h),closing_suction,opening_suction,
        effective_porosity=p.porosity-ice/(917.*hg.thickness),active=active_pft)
    return aggregate_pft_roots(stress,cohort_pft,previous_conductance,active_pft=active_pft,active_cohort=active_cohort)
