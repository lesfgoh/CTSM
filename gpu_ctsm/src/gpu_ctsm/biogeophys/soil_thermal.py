"""Local soil thermal properties and conservative unfrozen heat diffusion."""
from typing import NamedTuple
import jax
import jax.numpy as jnp

from .soil_grid import SoilGrid
from .soil_domain import BedrockParameters,rock_mask,extend_layers,thermal_field


class SoilThermalParameters(NamedTuple):
    solid_heat_capacity: jax.Array  # J/m3 solid/K (source csol)
    mineral_conductivity_factor: jax.Array  # source tkmg, already k_solid**(1-porosity)
    dry_conductivity: jax.Array  # W/m/K


class SoilThermalProperties(NamedTuple):
    heat_capacity: jax.Array  # J/m2 layer/K
    conductivity: jax.Array  # W/m/K
    interface_conductance: jax.Array  # W/m2/K, interior faces only
    valid: jax.Array


def thermal_properties(grid: SoilGrid,temperature,liquid,ice,porosity,params: SoilThermalParameters,
                        *,water_density=1000.,ice_density=917.,water_heat_capacity=4188.,ice_heat_capacity=2117.27,
                        hydrologic_layers=None,bedrock=None):
    """SoilThermProp ordinary soil plus optional dry bedrock material override.

    Frozen conductivities also serve the optional soil_phase heat solver; the
    unfrozen heat_diffusion_step below continues to reject freezing.
    """
    mask=rock_mask(grid,hydrologic_layers)
    rock=BedrockParameters() if bedrock is None else bedrock
    porosity=extend_layers(porosity,grid,hydrologic_layers)
    params=SoilThermalParameters(*(thermal_field(x,grid,hydrologic_layers) for x in params))
    temperature,liquid,ice,porosity,csol,tkmg,tkdry=jnp.broadcast_arrays(temperature,liquid,ice,porosity,*params)
    params=SoilThermalParameters(csol,tkmg,tkdry)
    water_volume=liquid/water_density+ice/ice_density
    saturated=water_volume/(grid.thickness*jnp.where(porosity>0.,porosity,1.))
    saturated=jnp.minimum(saturated,1.)
    wet=saturated>1e-7
    kersten=jnp.where(temperature>=273.15,jnp.maximum(0.,jnp.log10(jnp.maximum(saturated,1e-7))+1.),saturated)
    fraction=(liquid/water_density)/jnp.where(water_volume>0.,water_volume,1.)
    conductivity_sat=params.mineral_conductivity_factor*.57**(fraction*porosity)*2.29**((1.-fraction)*porosity)
    conductivity=jnp.where(wet,kersten*conductivity_sat+(1.-kersten)*params.dry_conductivity,params.dry_conductivity)
    capacity=params.solid_heat_capacity*(1.-porosity)*grid.thickness+ice*ice_heat_capacity+liquid*water_heat_capacity
    conductivity=jnp.where(mask,jnp.asarray(rock.conductivity)[...,None],conductivity)
    capacity=jnp.where(mask,jnp.asarray(rock.heat_capacity)[...,None]*grid.thickness,capacity)
    upper=grid.interfaces[1:-1]-grid.centers[:-1]
    lower=grid.centers[1:]-grid.interfaces[1:-1]
    conductance=1./(upper/conductivity[...,:-1]+lower/conductivity[...,1:])
    valid=grid.valid&jnp.all(jnp.isfinite(temperature)&(temperature>0.)&jnp.isfinite(liquid)&(liquid>=0.)
        &jnp.isfinite(ice)&(ice>=0.)&jnp.isfinite(porosity)&(porosity>=0.)&(porosity<1.)
        &jnp.isfinite(capacity)&(capacity>0.)&jnp.isfinite(conductivity)&(conductivity>0.),axis=-1)
    for value in params:valid &= jnp.all(jnp.isfinite(value)&(value>0.),axis=-1)
    valid &= jnp.all(water_volume<=grid.thickness*porosity+1e-12,axis=-1)
    valid &= jnp.all(~mask|((liquid==0.)&(ice==0.)),axis=-1)
    if hydrologic_layers is not None and hydrologic_layers<grid.centers.shape[0]:
        for value in rock:valid &= jnp.isfinite(value)&(value>0.)
    for value in (water_density,ice_density,water_heat_capacity,ice_heat_capacity):
        valid &= jnp.isfinite(value)&(value>0.)
    return SoilThermalProperties(capacity,conductivity,conductance,valid)


def tridiagonal_solve(lower,diagonal,upper,rhs):
    """Differentiable dense-backed tridiagonal solve for small physical columns.

    Bands have full layer length with lower[0]=upper[-1]=0. Replacing this
    with a custom GPU tridiagonal kernel is deferred until profiling warrants it.
    """
    n=rhs.shape[-1];eye=jnp.eye(n,dtype=jnp.result_type(rhs,1.))
    matrix=diagonal[..., :,None]*eye
    matrix=matrix+lower[..., :,None]*jnp.eye(n,k=-1)+upper[..., :,None]*jnp.eye(n,k=1)
    return jnp.linalg.solve(matrix,rhs[...,None])[...,0]


class SoilHeatStep(NamedTuple):
    temperature: jax.Array
    interface_flux: jax.Array  # positive down, N+1 faces, W/m2
    energy_residual: jax.Array  # scheme storage minus net prescribed input, W/m2
    physical_energy_residual: jax.Array  # actual layer capacities, exposes capr tuning
    valid: jax.Array


def heat_diffusion_step(grid: SoilGrid,temperature,properties: SoilThermalProperties,
                        surface_flux,bottom_flux,timestep,*,implicit_fraction=.5,surface_capr=None,
                        allow_subfreezing=False):
    """Crank–Nicolson heat diffusion with prescribed face fluxes (down positive).

    Physical capacity is the conservative default. Explicit surface_capr=.34
    selects the local host's tuned first-layer numerical capacity. In that
    mode the physical-energy residual is reported separately, never hidden.
    Coefficients are frozen at input state, as in the host's linear solve.
    Phase change, building, surface water and snow coupling are not included.
    """
    if not (.5<=implicit_fraction<=1.):raise ValueError('implicit_fraction must be in [0.5,1]')
    old=jnp.asarray(temperature)
    shape=jnp.broadcast_shapes(old.shape[:-1],properties.heat_capacity.shape[:-1],
        properties.conductivity.shape[:-1],jnp.shape(surface_flux),jnp.shape(bottom_flux),jnp.shape(timestep))
    old=jnp.broadcast_to(old,shape+(old.shape[-1],))
    capacity=jnp.broadcast_to(properties.heat_capacity,old.shape)
    if old.shape[-1]!=grid.centers.shape[0]:raise ValueError('temperature/grid layer counts disagree')
    if surface_capr is not None:
        if not surface_capr>0.:raise ValueError('surface_capr must be positive')
        if old.shape[-1]<2:raise ValueError('surface tuning requires two or more layers')
        factor=.5*(grid.centers[0]+surface_capr*grid.centers[1])/grid.thickness[0]
        capacity=capacity.at[...,0].multiply(factor)
    g=jnp.broadcast_to(properties.interface_conductance,shape+(old.shape[-1]-1,))
    left=jnp.pad(g,[(0,0)]*(g.ndim-1)+[(1,0)])
    right=jnp.pad(g,[(0,0)]*(g.ndim-1)+[(0,1)])
    dt=jnp.asarray(timestep)[...,None]
    rate=dt/capacity
    diagonal=1.+implicit_fraction*rate*(left+right)
    lower=-implicit_fraction*rate*left
    upper=-implicit_fraction*rate*right
    old_flux=-g*jnp.diff(old,axis=-1)
    divergence=jnp.pad(old_flux,[(0,0)]*(old_flux.ndim-1)+[(1,0)])-jnp.pad(old_flux,[(0,0)]*(old_flux.ndim-1)+[(0,1)])
    rhs=old+(1.-implicit_fraction)*rate*divergence
    rhs=rhs.at[...,0].add(rate[...,0]*surface_flux)
    rhs=rhs.at[...,-1].add(-rate[...,-1]*bottom_flux)
    new=tridiagonal_solve(lower,diagonal,upper,rhs)
    interior=(1.-implicit_fraction)*old_flux-implicit_fraction*g*jnp.diff(new,axis=-1)
    batch=new.shape[:-1]
    flux=jnp.concatenate((jnp.broadcast_to(surface_flux,batch)[...,None],interior,
                          jnp.broadcast_to(bottom_flux,batch)[...,None]),axis=-1)
    residual=jnp.sum(capacity*(new-old),axis=-1)/timestep-(surface_flux-bottom_flux)
    physical=jnp.sum(properties.heat_capacity*(new-old),axis=-1)/timestep-(surface_flux-bottom_flux)
    minimum = 180. if allow_subfreezing else 273.15
    valid=(properties.valid&grid.valid&jnp.isfinite(timestep)&(timestep>0.)
           &jnp.isfinite(surface_flux)&jnp.isfinite(bottom_flux)
           &jnp.all(jnp.isfinite(new)&(new>=minimum),axis=-1)
           &jnp.all(jnp.isfinite(old)&(old>=minimum),axis=-1)&(jnp.abs(residual)<1e-6))
    return SoilHeatStep(new,flux,residual,physical,valid)


class SourceSoilHeatStep(NamedTuple):
    sensible: SoilHeatStep
    phase: object
    physical_energy_residual: jax.Array  # W/m² after updating water heat capacity
    conservative_temperature: jax.Array
    conservative_energy_residual: jax.Array  # W/m²


def source_soil_heat_step(grid, temperature, liquid, ice, properties,
                          surface_flux, bottom_flux, timestep, *, porosity,
                          saturated_suction, exponent, implicit_fraction=.5):
    """Solve sensible heat with fixed masses, then adjust normal soil ice.

    Reports the native phase temperature and a second temperature that uses
    the updated physical heat capacity to spend the remaining sensible heat.
    Boundary fluxes are prescribed for this snow-free column.
    """
    from .phase_change import CP_ICE, CP_WATER, FREEZING, enthalpy, source_soil_phase

    sensible = heat_diffusion_step(
        grid, temperature, properties, surface_flux, bottom_flux, timestep,
        implicit_fraction=implicit_fraction, allow_subfreezing=True)
    phase = source_soil_phase(
        sensible.temperature, liquid, ice,
        jnp.asarray(timestep)[..., None] / properties.heat_capacity,
        jnp.asarray(timestep)[..., None], porosity=porosity, thickness=grid.thickness,
        saturated_suction=saturated_suction, exponent=exponent)
    dry_capacity = properties.heat_capacity - CP_WATER * liquid - CP_ICE * ice
    initial_energy = enthalpy(temperature, liquid, ice, dry_capacity)
    final_energy = enthalpy(phase.temperature, phase.liquid, phase.ice, dry_capacity)
    residual = jnp.sum(final_energy - initial_energy, axis=-1) / timestep
    residual -= surface_flux - bottom_flux
    final_capacity = dry_capacity + CP_WATER * phase.liquid + CP_ICE * phase.ice
    conservative_temperature = FREEZING + (phase.temperature - FREEZING) * (
        properties.heat_capacity / jnp.where(final_capacity > 0., final_capacity, 1.))
    conservative_energy = enthalpy(
        conservative_temperature, phase.liquid, phase.ice, dry_capacity)
    conservative_residual = jnp.sum(conservative_energy - initial_energy, axis=-1) / timestep
    conservative_residual -= surface_flux - bottom_flux
    return SourceSoilHeatStep(sensible, phase, residual, conservative_temperature,
                              conservative_residual)
