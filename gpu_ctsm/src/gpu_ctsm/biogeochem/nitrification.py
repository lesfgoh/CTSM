"""SoilBiogeochemNitrifDenitrif potentials with explicit methane oxygen inputs."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class NitrogenGasSoil(NamedTuple):
    temperature: jax.Array  # K, trailing decomposition layer
    porosity: jax.Array
    field_capacity: jax.Array
    exponent: jax.Array  # Clapp-Hornberger b
    organic_matter: jax.Array  # kg/m3
    potential: jax.Array  # MPa, exact HLM soilpsi boundary
    total_water_volume: jax.Array  # includes ice, m3/m3
    liquid: jax.Array  # kg/m2
    thickness: jax.Array  # m
    dry_bulk_density: jax.Array  # kg/m3


class MethaneOxygen(NamedTuple):
    consumption: jax.Array  # unsaturated O2 decomposition consumption, mol/m3/s
    concentration: jax.Array  # unsaturated O2 concentration, mol/m3


class AnaerobicParameters(NamedTuple):
    surface_tension: jax.Array
    coefficient: jax.Array  # rij_kro_a
    alpha: jax.Array
    beta: jax.Array
    gamma: jax.Array
    delta: jax.Array
    organic_scale: jax.Array
    organic_max: jax.Array


class NitrogenGasParameters(NamedTuple):
    maximum_nitrification_per_day: jax.Array
    respiration_coefficient: jax.Array
    respiration_exponent: jax.Array
    nitrate_coefficient: jax.Array
    nitrate_exponent: jax.Array


class SoilAnoxia(NamedTuple):
    fraction: jax.Array
    relative_diffusivity: jax.Array  # unitless, BEFORE free-air conversion
    minimum_radius: jax.Array
    radius: jax.Array
    water_gas_diffusivity_ratio: jax.Array
    organic_fraction: jax.Array
    valid: jax.Array


class NitrogenGasPotentials(NamedTuple):
    nitrification: jax.Array  # gN/m3/s, potentials before competition
    denitrification: jax.Array
    n2_n2o_ratio: jax.Array
    anoxia: SoilAnoxia
    temperature_factor: jax.Array
    ph_factor: jax.Array
    moisture_factor: jax.Array
    rate_constant: jax.Array  # s^-1
    wet_bulk_density: jax.Array
    nitrate_mass_density: jax.Array  # ugN/g soil
    co2_production: jax.Array  # ugC/g soil/day
    maximum_carbon_denitrification: jax.Array
    maximum_nitrate_denitrification: jax.Array
    base_denitrification: jax.Array
    diffusion_ratio_factor: jax.Array
    gas_diffusivity: jax.Array  # m2/s, AFTER free-air conversion
    nitrate_co2_ratio: jax.Array
    water_filled_percent: jax.Array
    water_ratio_factor: jax.Array
    valid: jax.Array


def _nonnegative_power(value,power):
    """Source nonnegative power, with conditional AD at an inactive zero base."""
    return jnp.where(value>0.,jnp.where(value>0.,value,1.)**power,jnp.where(power==0.,1.,0.))


def _soil_arrays(soil):
    values=jnp.broadcast_arrays(*(jnp.asarray(x) for x in soil))
    if values[0].ndim<1:raise ValueError('decomposition-layer axis required')
    return NitrogenGasSoil(*values)


def soil_anoxia(soil,parameters,oxygen,*,use_methane=True,gravity=9.80616):
    """Selected source unsaturated-oxygen anoxia and field-capacity diffusion.

    Source uses soilpsi in MPa directly in its pore-radius expression. Do not
    add an unrequested SI conversion. Inactive O2 consumption leaves anoxia
    zero; methane-off also leaves relative diffusivity zero. Unused methane-
    off diagnostic payloads are zero rather than source's undefined scratch.
    """
    soil=_soil_arrays(soil)
    t=jnp.asarray(soil.temperature);zero=jnp.zeros_like(t)
    if not use_methane:
        return SoilAnoxia(zero,zero,zero,zero,zero,zero,jnp.ones(t.shape[:-1],dtype=bool))
    if parameters is None or oxygen is None:raise ValueError('methane-enabled anoxia requires parameters and oxygen fields')
    p=parameters
    tension,a,alpha,beta,gamma,delta,scale,maximum=(jnp.asarray(x)[...,None] for x in p)
    phi=jnp.asarray(soil.porosity);fc=jnp.asarray(soil.field_capacity);b=jnp.asarray(soil.exponent)
    psi=jnp.asarray(soil.potential);volume=jnp.asarray(soil.total_water_volume)
    air=phi-fc;relative_air=1.-fc/jnp.where(phi>0.,phi,1.)
    needed=maximum>0.
    org=jnp.where(needed,soil.organic_matter,0.)
    organic_fraction=jnp.where(needed,jnp.minimum(scale*org/jnp.where(needed,maximum,1.),1.),1.)
    moldrup=air**2*_nonnegative_power(relative_air,3./jnp.where(b>0.,b,1.))
    millington=_nonnegative_power(air,10./3.)/jnp.where(phi>0.,phi**2,1.)
    relative=organic_fraction*millington+(1.-organic_fraction)*moldrup
    rmin=2.*tension/(1e3*jnp.asarray(gravity)*jnp.where(jnp.abs(psi)>0.,jnp.abs(psi),1.))
    rmax=2.*tension/(1e3*jnp.asarray(gravity)*.1)
    radius=jnp.sqrt(jnp.where(rmin*rmax>0.,rmin*rmax,1.))
    gas=(.1759+.00117*t)*1e-4
    water=(1.172+.03443*t+.0005048*t**2)*1e-9
    ratio=gas/jnp.where(water>0.,water,1.)
    consumption=jnp.asarray(oxygen.consumption);active=consumption>0.
    safe_consumption=jnp.where(active,consumption,1.)
    concentration=jnp.where(active,oxygen.concentration,0.)
    fraction=jnp.where(active,jnp.exp(-a*radius**(-alpha)*safe_consumption**(-beta)
        *_nonnegative_power(concentration,gamma)*_nonnegative_power(volume+ratio*phi,delta)),0.)
    valid=jnp.all(jnp.isfinite(t)&(t>0.)&jnp.isfinite(phi)&(phi>0.)&(phi<=1.)
        &jnp.isfinite(fc)&(fc>=0.)&(fc<=phi)&jnp.isfinite(b)&(b>0.)
        &jnp.where(needed,jnp.isfinite(org)&(org>=0.),True)&jnp.isfinite(psi)&(psi<0.)
        &jnp.isfinite(volume)&(volume>=0.)&jnp.isfinite(consumption)
        &jnp.where(active,jnp.isfinite(concentration)&(concentration>=0.),True)
        &jnp.isfinite(relative)&(relative>=0.)&jnp.isfinite(ratio)&(ratio>0.)
        &jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.),axis=-1)
    for parameter in (tension,a,alpha,beta,gamma,delta,scale,maximum):
        valid=valid&jnp.all(jnp.isfinite(parameter),axis=-1)
    valid=(valid&jnp.all((tension>0.)&(a>=0.)&(alpha>=0.)&(beta>=0.)&(gamma>=0.)
        &(delta>=0.)&(scale>=0.),axis=-1)&jnp.isfinite(gravity)&(jnp.asarray(gravity)>0.))
    return SoilAnoxia(fraction,relative,rmin,radius,ratio,organic_fraction,valid)


def nitrogen_gas_potentials(ammonium,nitrate,potential_respiration,temperature_scalar,moisture_scalar,
        soil,parameters,anoxia_parameters=None,oxygen=None,*,use_methane=True,no_frozen=False):
    """Pinned potential nitrification/denitrification and N2/N2O ratio.

    Respiration is POTENTIAL gC/m3/s, before N limitation. Source pH is the
    fixed 6.5 placeholder. Soil volume includes ice for WFPS, whereas wet bulk
    density adds liquid only. Methane oxygen production/transport is upstream
    work; disabling it selects the real zero-anoxia source branch, not a
    replacement for the methane-enabled default. Parameters remain file inputs.
    """
    p=parameters;soil=_soil_arrays(soil)
    t,nh4,no3,hr,ts,ws=jnp.broadcast_arrays(*(jnp.asarray(x) for x in
        (soil.temperature,ammonium,nitrate,potential_respiration,temperature_scalar,moisture_scalar)))
    maximum,resp_coef,resp_exp,no3_coef,no3_exp=(jnp.asarray(x)[...,None] for x in p)
    anoxia=soil_anoxia(soil,anoxia_parameters,oxygen,use_methane=use_methane)
    temp=jnp.minimum(ts,1.)
    ph=jnp.ones_like(temp)*(.56+jnp.arctan(jnp.pi*.45*(-5.+6.5))/jnp.pi)
    rate=maximum/86400.*temp*ws*ph
    nit=jnp.maximum(nh4*rate,0.)*(1.-anoxia.fraction)
    frozen=(t<=273.15)&jnp.asarray(no_frozen)
    nit=jnp.where(frozen,0.,nit)
    dz=jnp.asarray(soil.thickness)
    bulk=soil.dry_bulk_density+soil.liquid/jnp.where(dz>0.,dz,1.)
    conversion=1e3/jnp.where(bulk>0.,bulk,1.);conversion_day=conversion*86400.
    mass_density=jnp.maximum(no3,0.)*conversion
    co2=hr*conversion_day
    carbon_max=resp_coef*_nonnegative_power(co2,resp_exp)/conversion_day
    nitrate_max=no3_coef*_nonnegative_power(mass_density,no3_exp)/conversion_day
    base=jnp.maximum(jnp.minimum(carbon_max,nitrate_max),0.)
    base=jnp.where(frozen,0.,base);denit=base*anoxia.fraction
    ratio_factor=jnp.maximum(1.7,38.4-350.*anoxia.relative_diffusivity)
    diffusivity=anoxia.relative_diffusivity*(.1759+.00117*t)*1e-4
    ratio=jnp.where(co2>1e-9,mass_density/jnp.where(co2>1e-9,co2,1.),100.)
    phi=jnp.asarray(soil.porosity)
    wfps=jnp.clip(soil.total_water_volume/jnp.where(phi>0.,phi,1.),0.,1.)*100.
    water_factor=jnp.maximum(.1,.015*wfps-.32)
    n_ratio=jnp.maximum(.16*ratio_factor,ratio_factor*jnp.exp(-.8*ratio))*water_factor
    valid=anoxia.valid
    for value in (nh4,no3,hr,ts,ws,soil.liquid,soil.total_water_volume):
        valid=valid&jnp.all(jnp.isfinite(value)&(jnp.asarray(value)>=0.),axis=-1)
    valid=valid&jnp.all(jnp.isfinite(t)&(t>0.)&jnp.isfinite(dz)&(dz>0.)
        &jnp.isfinite(soil.dry_bulk_density)&(jnp.asarray(soil.dry_bulk_density)>0.)
        &jnp.isfinite(phi)&(phi>0.)&(phi<=1.),axis=-1)
    for parameter in (maximum,resp_coef,no3_coef,resp_exp,no3_exp):
        valid=valid&jnp.all(jnp.isfinite(parameter)&(parameter>=0.),axis=-1)
    for value in (nit,denit,n_ratio,rate,bulk,mass_density,co2,carbon_max,nitrate_max,base,diffusivity):
        valid=valid&jnp.all(jnp.isfinite(value)&(value>=0.),axis=-1)
    return NitrogenGasPotentials(nit,denit,n_ratio,anoxia,temp,ph,ws,rate,bulk,mass_density,co2,
        carbon_max,nitrate_max,base,ratio_factor,diffusivity,ratio,wfps,water_factor,valid)
