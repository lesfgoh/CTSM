"""Joint energy, canopy-air and atmospheric stability root at fixed soil state."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeophys.canopy_energy import canopy_input_shapes

from ..biogeophys.aerodynamics import CanopyTransfer, canopy_transfer, litter_resistance
from ..biogeophys.canopy_energy import (
    CanopyEnergySolution, EnergyConstants, canopy_exchange, update_canopy_water)
from ..biogeophys.surface_layer import (
    SurfaceProfiles, initialize_monin, stability_target, surface_profiles)
from .prescribed_canopy import PrescribedCanopyOutput
from .canopy_energy import solve_energy_canopy


class SurfaceCanopyOutput(NamedTuple):
    energy: CanopyEnergySolution
    canopy: PrescribedCanopyOutput
    transfer: CanopyTransfer
    profiles: SurfaceProfiles
    zeta: jax.Array
    effective_wind: jax.Array
    canopy_air_temperature: jax.Array
    stability_residual: jax.Array  # (...,3): air temperature K, zeta, wind m/s
    valid: jax.Array


def _linear_solve(linear_map,y):
    eye=jnp.eye(y.shape[-1],dtype=y.dtype)
    columns=[linear_map(jnp.broadcast_to(e,y.shape)) for e in eye]
    return jnp.linalg.solve(jnp.stack(columns,axis=-1),y[...,None])[...,0]


def solve_surface_canopy(inputs,geometry,wind,potential_temperature,leaf_width,
                         canopy_height,ground_roughness,aerodynamic_parameters,
                         physiology,initial_temperature,*,initial_humidity=None,
                         constants=EnergyConstants(),maximum_stable=.5,wind_minimum=.1,
                         convective_height=1000.,convective_factor=1.,
                         undercanopy_stability=False,litter_lai=None,litter_thickness=.05,
                         snow_depth=0.,max_iterations=60,soil_evaporation_model='beta',warm_start=False):
    """Implicit five-variable root coupling the host profiles and FATES energy.

    Unknowns are foliage T, canopy q, canopy-air T, wind-height zeta and
    stability-adjusted wind. Soil/structure stay prescribed. Physiology has
    the same (T,q,rb)->PrescribedCanopyOutput contract as solve_energy_canopy.
    Surface-height semantics are explicit in geometry. The source branch
    functions and stability clamps are retained; history-dependent oscillation
    fallback and the original alternating iteration order are not reproduced.
    A failed root is returned with valid=False, never accepted on iteration cap.
    """
    if max_iterations<1 or maximum_stable<.01 or wind_minimum<=0.:
        raise ValueError('invalid surface solver iteration/stability/wind limits')
    wind_valid=jnp.isfinite(wind)&(wind>=0.)
    wind=jnp.maximum(wind,wind_minimum)
    q0=.5*(inputs.air_humidity+inputs.ground_humidity) if initial_humidity is None else initial_humidity
    if inputs.ground_tiles is not None:
        f=inputs.ground_tiles.fraction
        t=jnp.where(f>0.,inputs.ground_tiles.temperature,273.15)
        inputs=inputs._replace(ground_temperature=jnp.sum(f*t,axis=-1))
    ta0=.5*(inputs.air_temperature+inputs.ground_temperature)
    virtual=potential_temperature*(1.+.61*inputs.air_humidity)
    difference=(inputs.air_temperature-ta0)*(1.+.61*inputs.air_humidity)+.61*potential_temperature*(inputs.air_humidity-q0)
    seed=initialize_monin(wind,virtual,difference,geometry.wind_height-geometry.displacement,
                          geometry.momentum_roughness,maximum_stable=maximum_stable,
                          gravity=aerodynamic_parameters.gravity)
    shape=jnp.broadcast_shapes(jnp.shape(initial_temperature),jnp.shape(wind),
        jnp.shape(potential_temperature),jnp.shape(leaf_width),jnp.shape(canopy_height),
        jnp.shape(ground_roughness),*canopy_input_shapes(inputs),
        *(jnp.shape(x) for x in geometry),*(jnp.shape(x) for x in aerodynamic_parameters))
    stack=lambda fields:jnp.stack([jnp.broadcast_to(x,shape) for x in fields],axis=-1)
    initial=stack((initial_temperature,1000.*q0,ta0,seed.zeta,seed.effective_wind))
    if warm_start:
        # Fully wetted leaves can make the first humidity/storage-cap switch
        # stiff. Solve fixed-transfer energy first; its state seeds the joint
        # root without changing the converged equations or implicit gradient.
        profiles0=surface_profiles(geometry,seed.effective_wind,seed.zeta,karman=aerodynamic_parameters.karman)
        transfer0=canopy_transfer(seed.effective_wind,profiles0.friction_velocity,profiles0.heat_coefficient,
            profiles0.vapor_coefficient,leaf_width,inputs.exposed_lai,inputs.exposed_sai,
            canopy_height,ground_roughness,ta0,inputs.ground_temperature,aerodynamic_parameters,
            undercanopy_stability=undercanopy_stability)
        warm=solve_energy_canopy(inputs,transfer0,physiology,initial_temperature,
            constants=constants,soil_evaporation_model=soil_evaporation_model)
        tq=warm.energy
        target0=stability_target(geometry,profiles0,wind,inputs.air_temperature,tq.exchange.mixed_air_temperature,
            inputs.air_humidity,tq.canopy_humidity,potential_temperature,maximum_stable=maximum_stable,
            convective_height=convective_height,convective_factor=convective_factor,
            karman=aerodynamic_parameters.karman,gravity=aerodynamic_parameters.gravity)
        candidate=stack((tq.temperature,1000.*tq.canopy_humidity,tq.exchange.mixed_air_temperature,target0.zeta,target0.effective_wind))
        initial=jnp.where(warm.valid[...,None],candidate,initial)
    def evaluate(state):
        t,q,ta,zeta,um=(state[...,0],state[...,1]/1000.,state[...,2],state[...,3],state[...,4])
        profiles=surface_profiles(geometry,um,zeta,karman=aerodynamic_parameters.karman)
        transfer=canopy_transfer(um,profiles.friction_velocity,profiles.heat_coefficient,
            profiles.vapor_coefficient,leaf_width,inputs.exposed_lai,inputs.exposed_sai,
            canopy_height,ground_roughness,ta,inputs.ground_temperature,aerodynamic_parameters,
            undercanopy_stability=undercanopy_stability)
        transfer=transfer._replace(valid=transfer.valid & profiles.valid)
        x=inputs
        if litter_lai is not None:
            x=x._replace(litter_resistance=litter_resistance(transfer.leaf_air_speed,snow_depth,litter_lai,litter_thickness))
        canopy=physiology(t,q,transfer.boundary_resistance)
        flux=canopy_exchange(t,q,canopy.patch.stomatal_resistance,x,transfer,constants,
                             soil_evaporation_model=soil_evaporation_model)
        target=stability_target(geometry,profiles,wind,inputs.air_temperature,ta,
            inputs.air_humidity,q,potential_temperature,maximum_stable=maximum_stable,
            convective_height=convective_height,convective_factor=convective_factor,
            karman=aerodynamic_parameters.karman,gravity=aerodynamic_parameters.gravity)
        residual=stack((flux.energy_residual/50.,1000.*flux.humidity_residual,
                        ta-flux.mixed_air_temperature,zeta-target.zeta,um-target.effective_wind))
        return residual,flux,canopy,transfer,profiles,target
    tolerance=jnp.array([1e-5/50.,1e-6,1e-6,1e-6,1e-6])
    residual=lambda state:evaluate(state)[0]
    def solve(f,guess):
        def body(_,carry):
            state,count=carry
            value,linear=jax.linearize(f,state)
            delta=_linear_solve(linear,-value)
            done=jnp.all(jnp.abs(value)<=tolerance,axis=-1)
            step=jnp.clip(delta,-jnp.array([2.,2.,2.,2.,1.]),jnp.array([2.,2.,2.,2.,1.]))
            norm=jnp.sum(value**2,axis=-1)
            def line(i,carry):
                proposal,found=carry
                candidate=jnp.clip(state+step*(.5**i),jnp.array([230.,0.,230.,-100.,.05]),
                                   jnp.array([340.,100.,340.,maximum_stable,100.]))
                better=(jnp.sum(f(candidate)**2,axis=-1)<norm)&~found
                return jnp.where(better[...,None],candidate,proposal),found|better
            proposal,_=jax.lax.fori_loop(0,12,line,(state,jnp.zeros(shape,dtype=bool)))
            return jnp.where(done[...,None],state,proposal),count+(~done).astype(state.dtype)
        return jax.lax.fori_loop(0,max_iterations,body,(guess,jnp.zeros(shape,dtype=guess.dtype)))
    state,iterations=jax.lax.custom_root(residual,initial,solve,_linear_solve,has_aux=True)
    value,flux,canopy,transfer,profiles,target=evaluate(state)
    t,q=state[...,0],state[...,1]/1000.
    converged=(wind_valid&flux.valid&target.valid&seed.valid&jnp.all(jnp.isfinite(value)&(jnp.abs(value)<=tolerance),axis=-1)
               &(t>230.)&(t<340.))
    water=update_canopy_water(inputs.liquid_water,inputs.snow_water,flux.wet_evaporation,inputs.timestep,t)
    energy=CanopyEnergySolution(t,q,flux,water,converged,iterations.astype(jnp.int32))
    return SurfaceCanopyOutput(energy,canopy,transfer,profiles,state[...,3],state[...,4],state[...,2],
                              value[...,2:],converged&canopy.converged)
