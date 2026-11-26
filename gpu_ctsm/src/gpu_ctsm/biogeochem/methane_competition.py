"""Source ch4_tran competition and soil source terms, before diffusion."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class MethaneDemands(NamedTuple):
    production: jax.Array  # all mol/m3 soil/s, trailing physical layer
    oxidation: jax.Array
    aerenchyma: jax.Array  # includes transpiration, source aggregate
    ebullition: jax.Array
    oxygen_oxidation: jax.Array
    oxygen_decomposition: jax.Array  # includes roots and potential nitrification
    oxygen_aerenchyma: jax.Array


class MethaneCompetition(NamedTuple):
    realized: MethaneDemands
    methane_stress: jax.Array
    oxygen_stress: jax.Array
    source: jax.Array  # (...,physical layer,CH4/O2), before ebullition routing
    methane_available: jax.Array  # remaining concentration/s before routing
    oxygen_available: jax.Array
    methane_residual: jax.Array  # independent source/flux receipt, concentration/s
    oxygen_residual: jax.Array
    valid: jax.Array


def methane_oxygen_competition(methane,oxygen,demands,timestep,*,prognostic_aerenchyma=True,
        fixed_aerenchyma_oxidation=0.):
    """Original two-resource ordering, using the full land timestep.

    First apportion competing demands; recalculate the other resource's
    stress when the more limiting resource reduces oxidation. Oxidation and
    non-oxidation sinks therefore need not share the same final stress.
    Do not repeat competition per diffusion substep or spend diffusive oxygen
    before source does. No stocks advance and no negative values are clipped.
    """
    c,o,prod,ox,aere,ebul,oox,decomp,oaere=jnp.broadcast_arrays(*(jnp.asarray(x) for x in (methane,oxygen,*demands)))
    if c.ndim<1:raise ValueError('physical layer axis required')
    dt=jnp.asarray(timestep)[...,None]
    supply_o=o/dt+oaere;demand_o=decomp+oox
    stress_o=jnp.where(demand_o>0.,jnp.minimum(supply_o/jnp.where(demand_o>0.,demand_o,1.),1.),1.)
    supply_c=c/dt+prod;demand_c=ox+aere+ebul
    stress_c=jnp.where(demand_c>0.,jnp.minimum(supply_c/jnp.where(demand_c>0.,demand_c,1.),1.),1.)
    limited=(stress_o<1.)|(stress_c<1.);carbon_limits=stress_c<=stress_o
    # Recalculate against the unchanged incoming oxidation rates, not rates
    # already scaled in the other branch. Preserve zero-demand source fallbacks.
    new_o=jnp.where(decomp>0.,jnp.minimum((supply_o-stress_c*oox)/jnp.where(decomp>0.,decomp,1.),1.),1.)
    new_c=jnp.where(aere+ebul>0.,jnp.minimum((supply_c-stress_o*ox)/jnp.where(aere+ebul>0.,aere+ebul,1.),1.),1.)
    oxidation_factor=jnp.where(limited,jnp.where(carbon_limits,stress_c,stress_o),1.)
    final_o=jnp.where(limited&carbon_limits&(stress_o<1.),new_o,stress_o)
    final_c=jnp.where(limited&~carbon_limits&(stress_c<1.),new_c,stress_c)
    actual_ox=ox*oxidation_factor;actual_oox=oox*oxidation_factor
    actual_aere=aere*final_c;actual_ebul=ebul*final_c;actual_decomp=decomp*final_o
    if not prognostic_aerenchyma:
        # The source fixed-rhizosphere mode transfers C from export to oxidation
        # WITHOUT adding a corresponding local O2 sink. Preserve that behavior.
        actual_ox=actual_ox+jnp.asarray(fixed_aerenchyma_oxidation)[...,None]*actual_aere
        actual_aere=actual_aere-jnp.asarray(fixed_aerenchyma_oxidation)[...,None]*actual_aere
    source_c=prod-actual_ox-actual_aere-actual_ebul
    source_o=-actual_oox-actual_decomp+oaere
    remaining_c=source_c+c/dt;remaining_o=source_o+o/dt
    residual_c=source_c+actual_ox+actual_aere+actual_ebul-prod
    residual_o=source_o+actual_oox+actual_decomp-oaere
    actual=MethaneDemands(prod,actual_ox,actual_aere,actual_ebul,actual_oox,actual_decomp,oaere)
    valid=jnp.isfinite(jnp.asarray(timestep))&(jnp.asarray(timestep)>0.)
    for value in (c,o,prod,ox,aere,ebul,oox,decomp,oaere):
        valid=valid&jnp.all(jnp.isfinite(value)&(value>=0.),axis=-1)
    for value in (final_c,final_o):valid=valid&jnp.all(jnp.isfinite(value)&(value>=0.)&(value<=1.),axis=-1)
    valid=valid&jnp.all(jnp.isfinite(remaining_c)&(remaining_c>=-1e-12)
        &jnp.isfinite(remaining_o)&(remaining_o>=-1e-12)
        &jnp.where(final_c<1.,remaining_c<=1e-12,True)
        &jnp.where(final_o<1.,remaining_o<=1e-12,True),axis=-1)
    valid=valid&jnp.all(jnp.isfinite(residual_c)&(jnp.abs(residual_c)<1e-12)
        &jnp.isfinite(residual_o)&(jnp.abs(residual_o)<1e-12),axis=-1)
    if not prognostic_aerenchyma:
        valid=valid&jnp.isfinite(fixed_aerenchyma_oxidation)&(jnp.asarray(fixed_aerenchyma_oxidation)>=0.)&(jnp.asarray(fixed_aerenchyma_oxidation)<=1.)
    return MethaneCompetition(actual,final_c,final_o,jnp.stack((source_c,source_o),axis=-1),
        remaining_c,remaining_o,residual_c,residual_o,valid)


class MethaneSourceRouting(NamedTuple):
    soil_source: jax.Array  # (...,physical layer,CH4/O2)
    surface_ebullition: jax.Array  # mol/m2/s to virtual soil layer, jwt=0 unsat
    atmospheric_ebullition: jax.Array  # mol/m2/s, jwt=0 saturated
    ebullition_total: jax.Array
    atmospheric_aerenchyma: jax.Array
    methane_residual: jax.Array  # routed - unrouted C - returned bubbles
    valid: jax.Array


def route_methane_sources(competition,thickness,water_table_layer,*,saturated=False):
    """Return bubbles at jwt (the soil layer ABOVE WT) or the surface.

    Summation is serial in layer order. Column atmospheric aerenchyma already
    includes transpiration. Routing is a source redistribution; do not book
    the entire ebullition total as an additional atmospheric export.
    """
    source=competition.source;dz=jnp.asarray(thickness);n=source.shape[-2]
    if dz.shape[-1:]!=(n,):raise ValueError('physical soil thickness mapping required')
    jwt=jnp.asarray(water_table_layer)
    def serial(x):return jax.lax.scan(lambda carry,value:(carry+value,None),jnp.zeros(x.shape[:-1],x.dtype),jnp.moveaxis(x,-1,0))[0]
    bubbles=serial(competition.realized.ebullition*dz)
    export=serial(competition.realized.aerenchyma*dz)
    destination=(jnp.arange(n)+1==jwt[...,None])&(jwt[...,None]>0)
    addition=jnp.where(destination,bubbles[...,None]/dz,0.)
    routed=source.at[...,0].add(addition)
    surface=jnp.where((jwt==0)&~jnp.asarray(saturated),bubbles,0.)
    atmosphere=jnp.where((jwt==0)&jnp.asarray(saturated),bubbles,0.)
    residual=serial((routed[...,0]-source[...,0])*dz)+surface+atmosphere-bubbles
    valid=(competition.valid&jnp.all(jnp.isfinite(dz)&(dz>0.),axis=-1)
        &jnp.isfinite(jwt)&(jwt==jnp.floor(jwt))&(jwt>=0)&(jwt<=n)
        &jnp.isfinite(residual)&(jnp.abs(residual)<1e-12))
    return MethaneSourceRouting(routed,surface,atmosphere,bubbles,export,residual,valid)
