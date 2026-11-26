"""Source virtual surface-layer oxidation, resizing and resource limitation."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class SurfaceGasState(NamedTuple):
    methane: jax.Array  # mol/m3, total surface layer volume
    oxygen: jax.Array
    thickness: jax.Array  # m


class SurfaceMethaneSoil(NamedTuple):
    porosity: jax.Array
    saturated_suction: jax.Array  # mm, positive
    exponent: jax.Array
    water_volume: jax.Array
    potential: jax.Array  # mm, not decomposition MPa
    temperature: jax.Array  # K, first physical soil layer
    microtopography_sigma: jax.Array  # m
    surface_water: jax.Array  # mm


class SurfaceOxidation(NamedTuple):
    methane: jax.Array  # mol/m3/s, potential only
    oxygen: jax.Array
    water_volume: jax.Array  # source field-capacity bound
    valid: jax.Array


def surface_oxidation(methane,oxygen,soil,parameters):
    """Native surface_layer_oxid; field-capacity water differs from soil oxid."""
    f=soil;p=parameters;t=jnp.asarray(f.temperature)
    water=jnp.minimum(f.porosity*(f.saturated_suction/3400.)**(1./f.exponent),f.water_volume)
    pore=jnp.maximum(f.porosity-water,0.)
    moisture=jnp.where(f.potential<0.,jnp.exp(-jnp.minimum(f.potential,3400.)/p.critical_potential),1.)
    def dissolved(c,coefficient,theta):
        inverse=jnp.exp(-coefficient*(1./t-1./298.)+jnp.log(theta))
        henry=t/inverse*.0821
        return c/(water+pore/henry)
    c=dissolved(methane,1600.,714.29);o=dissolved(oxygen,1500.,769.23)
    rate=(p.maximum_unsaturated*water*c/(p.methane_half_unsaturated+c)*o/(p.oxygen_half+o)
        *p.q10**((t-(273.15+12.))/10.)*moisture)
    rate=jnp.where(t<=273.15,0.,rate)
    valid=(jnp.isfinite(methane)&(methane>=0.)&jnp.isfinite(oxygen)&(oxygen>=0.)
        &jnp.isfinite(t)&(t>0.)&jnp.isfinite(f.porosity)&(f.porosity>0.)&(f.porosity<=1.)
        &jnp.isfinite(f.saturated_suction)&(f.saturated_suction>0.)&jnp.isfinite(f.exponent)&(f.exponent>0.)
        &jnp.isfinite(f.water_volume)&(f.water_volume>=0.)&jnp.isfinite(f.potential)
        &jnp.isfinite(rate)&(rate>=0.)&jnp.isfinite(p.maximum_unsaturated)&(p.maximum_unsaturated>=0.)
        &jnp.isfinite(p.methane_half_unsaturated)&(p.methane_half_unsaturated>0.)
        &jnp.isfinite(p.oxygen_half)&(p.oxygen_half>0.)&jnp.isfinite(p.q10)&(p.q10>0.)
        &jnp.isfinite(p.critical_potential)&(p.critical_potential<0.))
    return SurfaceOxidation(rate,2.*rate,water,valid)


class SurfaceGasSources(NamedTuple):
    state: SurfaceGasState  # resized only, BEFORE reaction/diffusion stock update
    potential: SurfaceOxidation
    methane_oxidation: jax.Array  # realized oxidation demand after resource limit
    oxygen_oxidation: jax.Array
    methane_stress: jax.Array
    oxygen_stress: jax.Array
    source: jax.Array  # (...,CH4/O2), includes routed bubble input
    resize_residual: jax.Array  # (...,CH4/O2), mol/m2
    valid: jax.Array


def surface_gas_sources(state,soil,parameters,surface_ebullition,timestep,*,saturated=False):
    """Preserve source order: old-state oxidation -> resize -> competition.

    surface_ebullition is the already routed mol/m2/s flux; pass zero except
    unsaturated jwt=0. The old-thickness layer receives bubbles for the
    potential-oxidation calculation; competition uses the resized state and
    new thickness. This returns proposals, not a committed gas checkpoint.
    """
    dt=jnp.asarray(timestep);old=state;bubbles=jnp.asarray(surface_ebullition)
    if saturated:
        potential=SurfaceOxidation(jnp.zeros_like(old.methane),jnp.zeros_like(old.oxygen),jnp.zeros_like(old.methane),jnp.array(True))
        thickness=jnp.maximum(1e-3*soil.surface_water,.01)
    else:
        potential=surface_oxidation(old.methane+bubbles/old.thickness*dt,old.oxygen,soil,parameters)
        thickness=jnp.maximum(3.*soil.microtopography_sigma-1e-3*soil.surface_water,.05)
    c=old.methane*(old.thickness/thickness);o=old.oxygen*(old.thickness/thickness)
    oxygen_stress=jnp.where(potential.oxygen>0.,jnp.minimum((o/dt)/jnp.where(potential.oxygen>0.,potential.oxygen,1.),1.),1.)
    methane_stress=jnp.where(potential.methane>0.,jnp.minimum((c/dt+bubbles/thickness)/jnp.where(potential.methane>0.,potential.methane,1.),1.),1.)
    factor=jnp.minimum(methane_stress,oxygen_stress)
    cox=potential.methane*factor;oox=potential.oxygen*factor
    source=jnp.stack((-cox+bubbles/thickness,-oox),axis=-1)
    residual=jnp.stack((c*thickness-old.methane*old.thickness,o*thickness-old.oxygen*old.thickness),axis=-1)
    left_c=source[...,0]+c/dt;left_o=source[...,1]+o/dt
    valid=(potential.valid&jnp.isfinite(dt)&(dt>0.)&jnp.isfinite(old.thickness)&(old.thickness>0.)
        &jnp.isfinite(old.methane)&(old.methane>=0.)&jnp.isfinite(old.oxygen)&(old.oxygen>=0.)
        &jnp.isfinite(soil.surface_water)&(soil.surface_water>=0.)&jnp.isfinite(soil.microtopography_sigma)&(soil.microtopography_sigma>=0.)
        &jnp.isfinite(bubbles)&(bubbles>=0.)&jnp.isfinite(left_c)&(left_c>=-1e-12)&jnp.isfinite(left_o)&(left_o>=-1e-12)
        &jnp.where(methane_stress<1.,left_c<=1e-12,True)&jnp.where(oxygen_stress<1.,left_o<=1e-12,True)
        &jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<1e-12),axis=-1))
    if saturated:valid=valid&(bubbles==0.)
    return SurfaceGasSources(SurfaceGasState(c,o,thickness),potential,cox,oox,methane_stress,oxygen_stress,source,residual,valid)
