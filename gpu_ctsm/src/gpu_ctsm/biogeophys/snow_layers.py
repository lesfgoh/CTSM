"""Conservative padded snow layers, implicit heat, liquid cascade and compaction.

Split/merge uses geometric overlap rather than the host topology heuristics.
Source Anderson settling/overburden expressions are isolated below. Full snow
cover is assumed; SNICAR, wind drift, aerosols and grain aging are separate.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.hydrology import SnowLayers
from .phase_change import decode_enthalpy, FREEZING, LATENT_FUSION, CP_WATER, CP_ICE
from .snow import new_snow_density, snow_conductivity
from .soil_water import _linear_solve


class SnowCompactionParameters(NamedTuple):
    viscosity: jax.Array  # source eta0_anderson, kg s/m2; must be chosen explicitly
    density_threshold: jax.Array  # source upplim_destruct_metamorph, kg/m3
    temperature_factor: jax.Array = .08  # source overburden_compress_Tfactor, 1/K


def anderson_compaction(burden,mass,cold,ice_density,viscosity,temperature_factor=.08):
    """Source OverburdenCompactionAnderson1976 fractional thickness rate, 1/s."""
    return -(burden+.5*mass)*jnp.exp(-temperature_factor*cold-.023*ice_density)/viscosity


def compact_snow(state, timestep, params):
    """Source destructive metamorphism and Anderson overburden, full snow cover.

    Melting changes thickness in the water routing; wind drift is excluded.
    This changes depth only, preserving water/enthalpy exactly.
    """
    phase=decode_enthalpy(state.water,state.enthalpy)
    depth=jnp.maximum(state.depth,1e-12)
    density=phase.ice/depth
    cold=FREEZING-phase.temperature
    settling=-2.777e-6*jnp.exp(-.04*cold)*jnp.exp(-.046*jnp.maximum(density-params.density_threshold,0.))
    settling=settling*jnp.where(phase.liquid>.01*depth,2.,1.)
    burden=jnp.cumsum(state.water,axis=-1)-state.water
    overburden=anderson_compaction(burden,state.water,cold,density,params.viscosity,params.temperature_factor)
    volume=phase.ice/917.+phase.liquid/1000.
    mobile=(volume/depth<.999)&(phase.ice>.1)
    new=jnp.where(mobile,jnp.maximum(state.depth*(1.+timestep*(settling+overburden)),volume),state.depth)
    valid=(jnp.all(phase.valid&(state.depth>=0.)&jnp.isfinite(new)&(volume<=new+1e-12),axis=-1)
        &jnp.isfinite(params.viscosity)&(params.viscosity>0.)
        &jnp.isfinite(params.density_threshold)&(params.density_threshold>0.)
        &jnp.isfinite(params.temperature_factor)&(params.temperature_factor>=0.)
        &jnp.isfinite(timestep)&(timestep>0.))
    return state._replace(depth=new),valid


def remap_snow(state,target_layer_depth):
    """Conservatively split/merge into at most the statically allocated slots.

    Equal-depth target layers retain all mass/enthalpy through geometric
    overlap. Deep packs use thicker layers when capacity is reached. The
    integer active-layer count is nondifferentiable; no snow is truncated.
    """
    n=state.water.shape[-1]
    total_depth=jnp.sum(state.depth,axis=-1)
    count=jnp.clip(jnp.ceil(total_depth/target_layer_depth),1,n)
    fractions=jnp.minimum(jnp.arange(n+1)/count[...,None],1.)
    target=total_depth[...,None]*fractions
    source=jnp.concatenate((jnp.zeros_like(state.depth[...,:1]),jnp.cumsum(state.depth,axis=-1)),axis=-1)
    overlap=jnp.maximum(0.,jnp.minimum(target[...,1:,None],source[...,None,1:])
        -jnp.maximum(target[...,:-1,None],source[...,None,:-1]))
    weights=overlap/jnp.where(state.depth[...,None,:]>0.,state.depth[...,None,:],1.)
    result=SnowLayers(jnp.sum(weights*state.water[...,None,:],axis=-1),
        jnp.sum(weights*state.enthalpy[...,None,:],axis=-1),jnp.diff(target,axis=-1))
    valid=(jnp.isfinite(target_layer_depth)&(target_layer_depth>0.)
        &jnp.all(jnp.isfinite(state.depth)&(state.depth>=0.)&((state.water==0.)|(state.depth>0.)),axis=-1)
        &jnp.all(decode_enthalpy(state.water,state.enthalpy).valid,axis=-1))
    return result,valid


def vapor_exchange(water,energy,loss,temperature):
    """Remove/deposit liquid or ice at surface T, returning transported J/m2.

    Arrays include a trailing layer axis; removal proceeds from top downward.
    Negative loss deposits dew/frost in the first slot. Supply failures flag
    the proposal instead of changing the requested atmospheric flux.
    """
    remaining=jnp.maximum(loss,0.)
    removed=jnp.zeros_like(remaining)
    cold=temperature<=FREEZING
    hi=CP_ICE*(temperature-FREEZING)-LATENT_FUSION
    hl=CP_WATER*(temperature-FREEZING)
    for i in range(water.shape[-1]):
        amount=jnp.minimum(remaining,water[...,i])
        # The solved exchange temperature selects the exported phase. Using
        # the pre-heat ice fraction would omit fusion energy when a pack melts
        # and evaporates in the same step. Heat/phase inversion supplies that
        # conversion; the vapor boundary must use the same phase as latent L.
        transported=amount*jnp.where(cold,hi,hl)
        water=water.at[...,i].set(jnp.where(remaining>=water[...,i],0.,water[...,i]-amount))
        energy=energy.at[...,i].add(-transported)
        remaining=remaining-amount;removed=removed+transported
    deposit=jnp.minimum(loss,0.)
    transported=deposit*jnp.where(cold,hi,hl)
    water=water.at[...,0].add(-deposit);energy=energy.at[...,0].add(-transported)
    removed=removed+transported
    return water,energy,removed,(remaining<1e-10)


class LayeredSnowStep(NamedTuple):
    state: SnowLayers
    temperature: jax.Array  # exchange temperature, including final melt outflow
    ice: jax.Array
    liquid: jax.Array
    drainage: jax.Array
    drainage_temperature: jax.Array
    ground_heat: jax.Array
    water_residual: jax.Array
    energy_residual: jax.Array
    valid: jax.Array
    vapor_enthalpy: jax.Array  # W/m2 outward
    layer_temperature: jax.Array
    refreeze_rate: jax.Array  # prepared thermal grid, before percolation, kg/m2/s
    thermal_active: jax.Array
    remapped: jax.Array


def layered_snow_step(state,rain,snow,air_temperature,soil_temperature,surface_heat,timestep,*,
                      wind=0.,sublimation=0.,vapor_temperature=None,liquid_holding_fraction=.03,
                      target_layer_depth=.05,compaction=None,max_iterations=40,layer_heat=None,
                      remap_layers=True):
    """Implicit snow heat with phase, top-down refreezing/percolation and vapor.

    All rainfall is mixed into the upper slot; retained liquid cascades down
    after conduction, refreezing as required by each receiving layer enthalpy.
    Atmospheric heat already excludes sublimation latent heat. Vapor carries
    the removed phase enthalpy separately. Layers are full-cover, not subgrid.
    Optional layer_heat distributes part of surface_heat inside the prepared
    thermal layers (W/m2); it is INCLUDED in surface_heat, never extra energy.
    It must match the post-precipitation/remap thermal geometry. Supplying heat
    to an inactive layer invalidates the proposal; no implicit redistribution
    is performed here. Source SNICAR cache redistribution belongs upstream.
    remap_layers is static configuration. False preserves layer identity through heat/percolation;
    source topology/optical-store transfers must then run after this solve.
    Refreezing records positive ice growth in the heat/phase stage only,
    before percolation, rather than inferring it from the final snow state.
    """
    n=state.water.shape[-1]
    if n<1:raise ValueError('allocate at least one snow layer')
    if layer_heat is not None and jnp.shape(layer_heat)[-1:]!=(n,):
        raise ValueError('layer_heat needs the snow capacity axis')
    shape=jnp.broadcast_shapes(state.water.shape[:-1],*(jnp.shape(v) for v in
        (rain,snow,air_temperature,soil_temperature,surface_heat,timestep,wind,sublimation,target_layer_depth)))
    if layer_heat is not None:shape=jnp.broadcast_shapes(shape,jnp.shape(layer_heat)[:-1])
    state=SnowLayers(*(jnp.broadcast_to(x,shape+(n,)) for x in state))
    initial=decode_enthalpy(state.water,state.enthalpy)
    initial_valid=jnp.all(initial.valid&jnp.isfinite(state.depth)&(state.depth>=0.)
        &((state.water==0.)|(state.depth>0.))&(initial.ice/917.+initial.liquid/1000.<=state.depth+1e-12),axis=-1)
    active=(jnp.sum(state.water,axis=-1)+snow*timestep>0.)|((rain>0.)&(air_temperature<FREEZING))|(sublimation<0.)
    fresh=new_snow_density(air_temperature,wind)
    incoming=timestep*(CP_WATER*rain*(air_temperature-FREEZING)
        +snow*(CP_ICE*(jnp.minimum(air_temperature,FREEZING)-FREEZING)-LATENT_FUSION))
    water=state.water.at[...,0].add(jnp.where(active,timestep*(rain+snow),0.))
    energy=state.enthalpy.at[...,0].add(jnp.where(active,incoming,0.))
    tv=decode_enthalpy(water[...,0],energy[...,0]).temperature if vapor_temperature is None else vapor_temperature
    water,energy,removed,supply=vapor_exchange(water,energy,sublimation*timestep,tv)
    ratio=water/jnp.where(state.water>0.,state.water,1.)
    depth=state.depth*jnp.minimum(ratio,1.)
    depth=depth.at[...,0].add(timestep*snow/fresh+jnp.maximum(-sublimation*timestep,0.)/fresh)
    # Cold rain can create a pack even when no initial ice was present.
    depth=jnp.where((water>0.)&(depth==0.),water/fresh[...,None],depth)
    prepared=SnowLayers(water,energy,depth);remap_valid=True
    if remap_layers:prepared,remap_valid=remap_snow(prepared,target_layer_depth)
    water,old,depth=prepared
    preheat=decode_enthalpy(water,old)
    on=water>0.
    distributed=jnp.zeros_like(water) if layer_heat is None else jnp.broadcast_to(jnp.asarray(layer_heat),water.shape)
    heat_valid=jnp.all(jnp.isfinite(distributed)&(on|(distributed==0.)),axis=-1)
    density=water/jnp.where(depth>0.,depth,1.)
    k=snow_conductivity(density)
    g=1./jnp.maximum(.5*depth[...,:-1]/k[...,:-1]+.5*depth[...,1:]/k[...,1:],1e-10)
    g=jnp.where(on[...,:-1]&on[...,1:],g,0.)
    last=on&~jnp.concatenate((on[...,1:],jnp.zeros_like(on[...,:1])),axis=-1)
    gb=jnp.where(last,k/jnp.maximum(.5*depth,.01),0.)
    scale=jnp.maximum(water*LATENT_FUSION,1.)
    dt=jnp.asarray(timestep)[...,None]
    def evaluate(y):
        phase=decode_enthalpy(water,y*scale)
        interior=-g*jnp.diff(phase.temperature,axis=-1)
        flux=jnp.concatenate((jnp.zeros_like(water[...,:1]),interior,jnp.zeros_like(water[...,:1])),axis=-1)
        sources=distributed.at[...,0].add(jnp.where(active,surface_heat,0.)-jnp.sum(distributed,axis=-1))
        sources=sources-gb*(phase.temperature-jnp.asarray(soil_temperature)[...,None])
        residual=(y*scale-old-dt*(sources+flux[...,:-1]-flux[...,1:]))/scale
        return residual,phase
    f=lambda y:evaluate(y)[0]
    def solve(f,guess):
        def iteration(_,y):
            value,linear=jax.linearize(f,y)
            delta=jnp.clip(_linear_solve(linear,-value),-.5,.5)
            norm=jnp.sum(value**2,axis=-1)
            def line(i,carry):
                proposal,found=carry;candidate=y+delta*.5**i
                better=(jnp.sum(f(candidate)**2,axis=-1)<norm)&~found
                return jnp.where(better[...,None],candidate,proposal),found|better
            proposal,_=jax.lax.fori_loop(0,12,line,(y,jnp.zeros_like(norm,dtype=bool)))
            done=jnp.all(jnp.abs(value*scale/dt)<1e-7,axis=-1)
            return jnp.where(done[...,None],y,proposal)
        return jax.lax.fori_loop(0,max_iterations,iteration,guess)
    y=jax.lax.custom_root(f,old/scale,solve,_linear_solve)
    residual,phase=evaluate(y)
    refreeze_rate=jnp.maximum(phase.ice-preheat.ice,0.)/jnp.asarray(timestep)[...,None]
    heat=jnp.sum(gb*(phase.temperature-jnp.asarray(soil_temperature)[...,None]),axis=-1)
    solved=y*scale
    # Advect retained liquid through all slots, preserving sensible energy.
    cascade=jnp.zeros(shape);cascade_heat=jnp.zeros(shape)
    final_water=water;final_energy=solved
    for i in range(n):
        mass=water[...,i]+cascade;energy=solved[...,i]+cascade_heat
        local=decode_enthalpy(mass,energy)
        drained=jnp.maximum(local.liquid-liquid_holding_fraction*local.ice,0.)
        cascade_heat=CP_WATER*drained*(local.temperature-FREEZING)
        retained=jnp.where(drained>=mass,0.,mass-drained)
        final_water=final_water.at[...,i].set(retained)
        final_energy=final_energy.at[...,i].set(jnp.where(retained>0.,energy-cascade_heat,0.))
        cascade=drained
    drain_t=FREEZING+cascade_heat/(CP_WATER*jnp.where(cascade>0.,cascade,1.))
    final_phase=decode_enthalpy(final_water,final_energy)
    ice_density=jnp.where(phase.ice>0.,phase.ice/jnp.maximum(depth,1e-12),fresh[...,None])
    final_depth=jnp.maximum(jnp.where(final_phase.ice>0.,final_phase.ice/ice_density,0.),
        final_phase.ice/917.+final_phase.liquid/1000.)
    final=SnowLayers(final_water,final_energy,final_depth);valid_remap=True
    if remap_layers:final,valid_remap=remap_snow(final,target_layer_depth)
    # Phase equilibration after merging may expand ice. Snow can change
    # thickness; retain enough volume for all liquid/ice before compaction.
    mixed=decode_enthalpy(final.water,final.enthalpy)
    final=final._replace(depth=jnp.maximum(final.depth,mixed.ice/917.+mixed.liquid/1000.))
    compact_valid=True
    if compaction is not None:final,compact_valid=compact_snow(final,timestep,compaction)
    drainage=jnp.where(active,cascade/timestep,rain)
    drain_t=jnp.where(active,drain_t,air_temperature)
    drain_t=jnp.where(drainage>0.,drain_t,FREEZING)
    heat=jnp.where(active,heat,surface_heat)
    budget=jnp.sum(final.water-state.water,axis=-1)-timestep*(rain+snow-sublimation-drainage)
    e_budget=jnp.sum(final.enthalpy-state.enthalpy,axis=-1)-incoming+removed-timestep*(surface_heat-heat)
    e_budget=e_budget+timestep*CP_WATER*drainage*(drain_t-FREEZING)
    final_phase=decode_enthalpy(final.water,final.enthalpy)
    temperature=jnp.where(jnp.sum(final.water,axis=-1)>0.,final_phase.temperature[...,0],drain_t)
    valid=(initial_valid&remap_valid&valid_remap&compact_valid&heat_valid&supply&jnp.all(final_phase.valid,axis=-1)
        &jnp.all(jnp.isfinite(residual)&(jnp.abs(residual*scale/dt)<1e-6),axis=-1)
        &jnp.isfinite(timestep)&(timestep>0.)&jnp.isfinite(rain)&(rain>=0.)&jnp.isfinite(snow)&(snow>=0.)
        &jnp.isfinite(sublimation)&jnp.isfinite(surface_heat)&jnp.isfinite(air_temperature)&(air_temperature>=180.)&(air_temperature<=350.)
        &jnp.isfinite(soil_temperature)&(soil_temperature>=180.)&(soil_temperature<=350.)&jnp.isfinite(wind)&(wind>=0.)
        &(liquid_holding_fraction>=0.)&(liquid_holding_fraction<1.)&jnp.isfinite(budget)&(jnp.abs(budget)<1e-8)
        &jnp.isfinite(e_budget)&(jnp.abs(e_budget)<1e-4))
    return LayeredSnowStep(final,temperature,jnp.sum(final_phase.ice,axis=-1),jnp.sum(final_phase.liquid,axis=-1),
        drainage,drain_t,heat,budget,e_budget,valid,removed/timestep,final_phase.temperature,
        refreeze_rate,on,jnp.asarray(remap_layers))
