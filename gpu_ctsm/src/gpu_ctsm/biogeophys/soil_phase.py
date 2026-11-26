"""Conservative implicit heat diffusion with soil liquid/ice equilibrium."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..state.soil import SoilState
from ..state.hydrology import SnowState
from .unresolved_snow import decode_unresolved_snow
from .phase_change import decode_enthalpy,enthalpy
from .soil_thermal import thermal_properties
from .soil_water import _linear_solve
from .soil_domain import BedrockParameters,rock_mask,extend_layers,thermal_field


class PhaseHeatStep(NamedTuple):
    state: SoilState
    interface_flux: jax.Array
    energy_residual: jax.Array  # W/m2
    layer_residual: jax.Array  # W/m2
    iterations: jax.Array
    valid: jax.Array
    unresolved_snow: SnowState | None = None
    snow_melt: jax.Array = 0.  # mm per step; route to surface at freezing


def phase_heat_step(grid,total_water,initial_enthalpy,porosity,thermal, surface_flux,bottom_flux,timestep,*,
                     phase_model='isothermal',saturated_suction=None,exponent=None,max_iterations=40,
                     hydrologic_layers=None,bedrock=None,unresolved_snow=None):
    """Backward-Euler nonlinear heat/phase step with physical layer capacities.

    initial_enthalpy includes the dry matrix and all water, referenced to
    liquid at freezing. Optional CH equilibrium retains supercooled liquid.
    Dry thermal layers can use bedrock properties. Optional unresolved_snow
    adds an ice reservoir sharing top-soil temperature under the CH phase law.
    initial_enthalpy still contains SOIL energy only; snow energy is supplied
    separately in its SnowState. Returned snow_melt (mm) must be routed to
    surface water at freezing. Resolved snow and excess ice/heave are separate.
    A pore-volume
    violation from ice expansion invalidates the proposal without losing mass.
    """
    if max_iterations<1:raise ValueError('max_iterations must be positive')
    if unresolved_snow is not None and phase_model!='clapp_hornberger':
        raise ValueError('unresolved snow requires the CH soil phase law')
    if unresolved_snow is not None and (saturated_suction is None or exponent is None):
        raise ValueError('unresolved snow requires CH suction and exponent')
    mask=rock_mask(grid,hydrologic_layers);rock=BedrockParameters() if bedrock is None else bedrock
    porosity=extend_layers(porosity,grid,hydrologic_layers)
    thermal=type(thermal)(*(thermal_field(x,grid,hydrologic_layers) for x in thermal))
    total,old,poro,csol,tkmg,tkdry=jnp.broadcast_arrays(total_water,initial_enthalpy,porosity,*thermal)
    shape=jnp.broadcast_shapes(old.shape[:-1],jnp.shape(surface_flux),jnp.shape(bottom_flux),jnp.shape(timestep),
        jnp.shape(rock.heat_capacity),jnp.shape(rock.conductivity))
    total,old,poro,csol,tkmg,tkdry=[jnp.broadcast_to(x,shape+(old.shape[-1],)) for x in (total,old,poro,csol,tkmg,tkdry)]
    old=old.astype(jnp.result_type(old,1.))
    if unresolved_snow is not None:
        shape=jnp.broadcast_shapes(shape,jnp.shape(unresolved_snow.water),
            jnp.shape(unresolved_snow.enthalpy),jnp.shape(unresolved_snow.depth))
        total,old,poro,csol,tkmg,tkdry=[jnp.broadcast_to(v,shape+(old.shape[-1],))
            for v in (total,old,poro,csol,tkmg,tkdry)]
        old=old.at[...,0].add(unresolved_snow.enthalpy)
    old=old.astype(jnp.result_type(old,1.))
    dry=jnp.where(mask,jnp.asarray(rock.heat_capacity)[...,None],csol*(1.-poro))*grid.thickness
    scale=jnp.maximum(1.,dry*10.+333700.*total)
    if unresolved_snow is not None:
        scale=scale.at[...,0].add(333700.*unresolved_snow.water)
    dt=jnp.asarray(timestep)[...,None]
    opts=dict(model=phase_model,porosity=jnp.where(mask,.45,poro),thickness=grid.thickness,
              saturated_suction=None if saturated_suction is None else extend_layers(saturated_suction,grid,hydrologic_layers,fill=1.),
              exponent=None if exponent is None else extend_layers(exponent,grid,hydrologic_layers,fill=2.))
    thermal=type(thermal)(csol,tkmg,tkdry)
    def evaluate(y):
        phase=decode_enthalpy(total,y*scale,dry,**opts)
        top=None
        if unresolved_snow is not None:
            top=decode_unresolved_snow(total[...,0],unresolved_snow.water,y[...,0]*scale[...,0],
                dry[...,0],poro[...,0],grid.thickness[0],opts['saturated_suction'][...,0],opts['exponent'][...,0])
            phase=phase._replace(temperature=phase.temperature.at[...,0].set(top.temperature),
                liquid=phase.liquid.at[...,0].set(top.liquid),ice=phase.ice.at[...,0].set(top.ice),
                valid=phase.valid.at[...,0].set(top.valid))
        props=thermal_properties(grid,phase.temperature,phase.liquid,phase.ice,poro,thermal,
            hydrologic_layers=hydrologic_layers,bedrock=rock)
        interior=-props.interface_conductance*jnp.diff(phase.temperature,axis=-1)
        faces=jnp.concatenate((jnp.broadcast_to(surface_flux,shape)[...,None],interior,
                               jnp.broadcast_to(bottom_flux,shape)[...,None]),axis=-1)
        residual=(y*scale-old-dt*(faces[...,:-1]-faces[...,1:]))/scale
        return residual,phase,props,faces,top
    residual=lambda y:evaluate(y)[0]
    tolerance=dt*1e-6/scale
    def solve(f,guess):
        def body(_,carry):
            y,count=carry
            value,linear=jax.linearize(f,y)
            delta=_linear_solve(linear,-value)
            delta=jnp.clip(delta,-.5,.5)
            done=jnp.all(jnp.abs(value)<=tolerance,axis=-1)
            norm=jnp.sum(value**2,axis=-1)
            def line(i,carry):
                proposal,found=carry
                candidate=y+delta*(.5**i)
                better=(jnp.sum(f(candidate)**2,axis=-1)<norm)&~found
                return jnp.where(better[...,None],candidate,proposal),found|better
            proposal,_=jax.lax.fori_loop(0,12,line,(y,jnp.zeros(shape,dtype=bool)))
            return jnp.where(done[...,None],y,proposal),count+(~done).astype(y.dtype)
        return jax.lax.fori_loop(0,max_iterations,body,(guess,jnp.zeros(shape,dtype=guess.dtype)))
    y,iterations=jax.lax.custom_root(residual,old/scale,solve,_linear_solve,has_aux=True)
    value,phase,props,faces,top=evaluate(y)
    final=enthalpy(phase.temperature,phase.liquid,phase.ice,dry)
    snow_state=None
    melt=0.
    snow_valid=True
    if top is not None:
        final=final.at[...,0].add(top.snow_enthalpy)
        mass=unresolved_snow.water
        depth=unresolved_snow.depth*top.snow_ice/jnp.where(mass>0.,mass,1.)
        snow_state=SnowState(top.snow_ice,top.snow_enthalpy,depth)
        melt=top.meltwater
        snow_valid=(top.valid&jnp.isfinite(mass)&(mass>=0.)
            &jnp.isfinite(unresolved_snow.enthalpy)
            &(unresolved_snow.enthalpy<=-333700.*mass+1e-8)
            &((mass>0.)|(unresolved_snow.enthalpy==0.))
            &jnp.isfinite(unresolved_snow.depth)&(unresolved_snow.depth>=mass/917.-1e-12))
    layer=value*scale/dt
    budget=jnp.sum(final-old,axis=-1)/timestep-(surface_flux-bottom_flux)
    valid=(snow_valid&grid.valid&props.valid&jnp.all(phase.valid,axis=-1)&jnp.isfinite(timestep)&(timestep>0.)
           &jnp.all(jnp.isfinite(layer)&(jnp.abs(layer)<=1e-6),axis=-1)&jnp.isfinite(budget)&(jnp.abs(budget)<1e-5))
    return PhaseHeatStep(SoilState(phase.temperature,phase.liquid,phase.ice),faces,budget,layer,iterations.astype(jnp.int32),valid,snow_state,melt)
