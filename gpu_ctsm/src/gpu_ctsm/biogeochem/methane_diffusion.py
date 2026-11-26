"""Pinned ch4_tran phase capacities, diffusivity and surface resistances."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class GasSoil(NamedTuple):
    temperature: jax.Array  # physical layers, K
    ground_temperature: jax.Array  # atmospheric boundary Henry temperature
    porosity: jax.Array
    suction: jax.Array  # positive saturated suction, mm
    exponent: jax.Array
    water_volume: jax.Array  # total volumetric water incl ice
    liquid: jax.Array  # kg/m2 per layer
    ice: jax.Array
    organic_matter: jax.Array  # kg/m3
    thickness: jax.Array  # m


class GasPhase(NamedTuple):
    henry: jax.Array  # (N+2,2): atmosphere, virtual surface, resolved layers
    capacity: jax.Array  # (N+1,2): virtual surface + resolved layers
    relative: jax.Array  # (N+2,2), per gas/water volume
    bounded_water: jax.Array  # N+1
    liquid_fraction: jax.Array  # N+1, freeze-out storage multiplier
    valid: jax.Array


def gas_phase_partition(concentration,surface_concentration,atmosphere,soil,water_table_layer,
        *,saturated=False,freeze_out=False):
    """Pointwise physical column, CH4/O2 last. No concentration state changes.

    Unsaturated capacities include Henry partition into liquid; below the
    water table relative concentrations use water volume. The virtual soil
    layer uses field-capacity water even at jwt=0; saturated virtual water
    has capacity one (or source liquid fraction in freeze-out mode).
    """
    f=soil;t=jnp.asarray(f.temperature);n=t.size
    if t.ndim!=1 or jnp.shape(concentration)!=(n,2) or jnp.shape(surface_concentration)!=(2,) or jnp.shape(atmosphere)!=(2,):
        raise ValueError('pointwise physical layer by CH4/O2 mapping required')
    for x in (f.porosity,f.suction,f.exponent,f.water_volume,f.liquid,f.ice,f.organic_matter,f.thickness):
        if jnp.shape(x)!=(n,):raise ValueError('explicit physical soil properties required')
    temperatures=jnp.concatenate((jnp.atleast_1d(f.ground_temperature),t[:1],t))
    inverse=jnp.exp(-jnp.array([1600.,1500.])*(1./temperatures[:,None]-1./298.)+jnp.log(jnp.array([714.29,769.23])))
    henry=temperatures[:,None]/inverse*.0821
    phi=jnp.asarray(f.porosity);water=jnp.asarray(f.water_volume)
    surface_water=jnp.minimum(phi[0]*(f.suction[0]/3400.)**(1./f.exponent[0]),water[0])
    bounded=jnp.concatenate((jnp.atleast_1d(surface_water),jnp.minimum(phi,water)))
    if freeze_out:
        fraction=jnp.maximum(.05,(f.liquid/1000.+1e-12)/(f.liquid/1000.+f.ice/917.+1e-12))
    else:fraction=jnp.ones_like(t)
    fraction=jnp.concatenate((fraction[:1],fraction));extended_phi=jnp.concatenate((phi[:1],phi))
    air_capacity=extended_phi[:,None]-(1.-henry[1:])*bounded[:,None]*fraction[:,None]
    water_capacity=jnp.broadcast_to((extended_phi*fraction)[:,None],(n+1,2))
    capacity=jnp.where((jnp.arange(n+1)<=water_table_layer)[:,None],air_capacity,water_capacity)
    capacity=capacity.at[0].set(fraction[0] if saturated else air_capacity[0])
    total=jnp.concatenate((jnp.asarray(surface_concentration)[None,:],jnp.asarray(concentration)),axis=0)
    relative=jnp.concatenate((jnp.asarray(atmosphere)[None,:],total/capacity),axis=0)
    valid=jnp.array(True)
    for x in (t,f.porosity,f.suction,f.exponent,f.water_volume,f.liquid,f.ice,f.organic_matter,f.thickness):valid=valid&jnp.all(jnp.isfinite(x))
    valid=valid&jnp.all((t>0.)&(phi>0.)&(phi<=1.)&(jnp.asarray(f.suction)>0.)&(jnp.asarray(f.exponent)>0.)
        &(water>=0.)&(jnp.asarray(f.liquid)>=0.)&(jnp.asarray(f.ice)>=0.)&(jnp.asarray(f.organic_matter)>=0.)&(jnp.asarray(f.thickness)>0.))
    for x in (concentration,surface_concentration,atmosphere):valid=valid&jnp.all(jnp.isfinite(x)&(jnp.asarray(x)>=0.))
    jwt=jnp.asarray(water_table_layer)
    valid=valid&jnp.isfinite(jwt)&(jwt==jnp.floor(jwt))&(jwt>=0)&(jwt<=n)&((jwt==0) if saturated else True)
    valid=valid&jnp.isfinite(f.ground_temperature)&(f.ground_temperature>0.)&jnp.all(jnp.isfinite(capacity)&(capacity>0.))&jnp.all(jnp.isfinite(relative))
    return GasPhase(henry,capacity,relative,bounded,fraction,valid)


class GasDiffusionParameters(NamedTuple):
    saturation_power: jax.Array
    gas_scale: jax.Array
    liquid_scale: jax.Array
    organic_maximum: jax.Array  # <=0 selects source pure organic branch
    organic_scale: jax.Array


def _power(base,exponent):
    # Preserve zero values with finite conditional AD at closed air pores.
    return jnp.where(base>0.,jnp.where(base>0.,base,1.)**exponent,0.)


def _air_diffusion(celsius):
    return (jnp.array([.1875,.1759])+jnp.array([.0013,.00117])*celsius[...,None])*1e-4


def _water_diffusion(celsius):
    return (jnp.array([.9798,1.172])+jnp.array([.02986,.03443])*celsius[...,None]
        +jnp.array([.0004381,.0005048])*celsius[...,None]**2)*1e-9


class GasDiffusivity(NamedTuple):
    value: jax.Array  # N+1,CH4/O2, virtual + resolved
    organic_fraction: jax.Array  # N+1
    valid: jax.Array


def soil_gas_diffusivity(soil,phase,parameters,water_table_layer,*,saturated=False):
    """Original peat/mineral blend and cold saturated liquid-water factor.

    Storage freeze_out and cold diffusivity suppression are separate source
    choices. In particular, resolved cold saturated diffusivity uses the
    unfloored water/ice ratio even when storage freeze_out is OFF.
    """
    f=soil;p=parameters;t=jnp.asarray(f.temperature);n=t.size
    if phase.bounded_water.shape!=(n+1,):raise ValueError('matching phase/soil layer mapping required')
    extend=lambda x:jnp.concatenate((jnp.asarray(x)[:1],jnp.asarray(x)))
    tc=extend(t)-273.15;phi=extend(f.porosity);b=extend(f.exponent);om=extend(f.organic_matter)
    water=phase.bounded_water;air=1.-water/phi;eps=phi-water
    fraction=jnp.where(p.organic_maximum>0.,jnp.minimum(p.organic_scale*om/jnp.where(p.organic_maximum>0.,p.organic_maximum,1.),1.),1.)
    blend=fraction*_power(air,10./3.)/phi**2+(1.-fraction)*eps**2*_power(air,3./b)
    gas=_air_diffusion(tc)*blend[:,None]*p.gas_scale
    liquid=_water_diffusion(tc)*phi[:,None]**p.saturation_power*p.liquid_scale
    cold_ratio=(f.liquid/1000.+1e-12)/(f.liquid/1000.+f.ice/917.+1e-12)
    cold_ratio=jnp.concatenate((phase.liquid_fraction[:1],cold_ratio))
    liquid=liquid*jnp.where((tc<=0.)[:,None],cold_ratio[:,None],1.)
    above=jnp.arange(n+1)<=water_table_layer
    above=above.at[0].set(not saturated)
    value=jnp.maximum(jnp.where(above[:,None],gas,liquid),1e-12)
    valid=phase.valid&jnp.all(jnp.where(above,air>=0.,True))&jnp.all(jnp.isfinite(value)&(value>0.))&jnp.all(jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.))
    for x in (p.saturation_power,p.gas_scale,p.liquid_scale,p.organic_scale):valid=valid&jnp.isfinite(x)&(jnp.asarray(x)>=0.)
    valid=valid&jnp.isfinite(p.organic_maximum)
    return GasDiffusivity(value,fraction,valid)


class GasSnow(NamedTuple):
    temperature: jax.Array  # snow capacity slots, top-to-bottom
    thickness: jax.Array
    liquid: jax.Array
    ice: jax.Array
    active: jax.Array  # explicit source snow topology mask


class GasSurfaceConductance(NamedTuple):
    value: jax.Array  # two species, m/s
    ground: jax.Array  # source positive-floored grnd_ch4_cond
    snow_resistance: jax.Array  # two species, s/m
    pond_resistance: jax.Array
    valid: jax.Array


def gas_surface_conductance(soil,snow,parameters,ground_conductance):
    """Non-lake snow + source legacy supersaturated top-layer resistance.

    Explicit pond water is already a virtual layer; do not add its resistance
    twice. Legacy pond resistance applies only with NO snow and top-layer
    water_volume > porosity. Frozen pond diffusivity uses an unfloored liquid
    ratio. Source snow diffusivity and ground conductance have 1e-12 floors.
    """
    f=soil;s=snow;p=parameters;mask=jnp.asarray(s.active)
    if mask.ndim!=1 or any(jnp.shape(x)!=mask.shape for x in (s.temperature,s.thickness,s.liquid,s.ice)):
        raise ValueError('explicit snow capacity and active topology mask required')
    # Inactive snow slots may contain source sentinels; do not evaluate them.
    t=jnp.where(mask,s.temperature,273.15);dz=jnp.where(mask,s.thickness,1.)
    liquid=jnp.where(mask,s.liquid,0.);ice=jnp.where(mask,s.ice,0.)
    water_fraction=liquid/1000./dz;ice_fraction=ice/917./dz
    air=jnp.maximum(1.-ice_fraction-water_fraction,0.)
    filled=air+water_fraction;fa=air/jnp.where(filled>0.,filled,1.)
    gas=_air_diffusion(t-273.15)*_power(fa,10./3.)[:,None]/jnp.where(filled>0.,filled,1.)[:,None]**2*p.gas_scale
    water=_water_diffusion(t-273.15)*_power(water_fraction,p.saturation_power)[:,None]*p.liquid_scale
    diffusivity=jnp.maximum(jnp.where((air>.05)[:,None],gas,water),1e-12)
    terms=jnp.where(mask[:,None],dz[:,None]/diffusivity,0.)
    resistance=jax.lax.scan(lambda carry,x:(carry+x,None),jnp.zeros(2,dtype=t.dtype),terms)[0]
    tc=jnp.asarray(f.temperature)[0]-273.15
    ratio=(f.liquid[0]/1000.+1e-12)/(f.liquid[0]/1000.+f.ice[0]/917.+1e-12)
    pond_diffusion=_water_diffusion(tc)*p.liquid_scale*jnp.where(tc<=0.,ratio,1.)
    pond_depth=f.thickness[0]*(f.water_volume[0]-f.porosity[0])
    pond_active=~jnp.any(mask)&(f.water_volume[0]>f.porosity[0])
    # Preserve zero-conductivity limit as infinite resistance, not a new floor.
    safe_pond=jnp.where(pond_diffusion>0.,pond_diffusion,1.)
    pond=jnp.where(pond_active,jnp.where(pond_diffusion>0.,pond_depth/safe_pond,jnp.inf),0.)
    ground=jnp.maximum(ground_conductance,1e-12)
    value=1./(1./ground+resistance+pond)
    valid=jnp.isfinite(ground_conductance)&jnp.all(jnp.isfinite(value)&(value>=0.))
    valid=valid&jnp.all(mask==(jnp.arange(mask.size)>=mask.size-jnp.sum(mask)))
    valid=valid&jnp.all(jnp.where(mask,jnp.isfinite(s.temperature)&(jnp.asarray(s.temperature)>0.)
        &jnp.isfinite(s.thickness)&(jnp.asarray(s.thickness)>0.)&jnp.isfinite(s.liquid)&(jnp.asarray(s.liquid)>=0.)
        &jnp.isfinite(s.ice)&(jnp.asarray(s.ice)>=0.),True))
    for x in (p.saturation_power,p.gas_scale,p.liquid_scale):valid=valid&jnp.isfinite(x)&(jnp.asarray(x)>=0.)
    # Shared soil/phase validity must also gate the eventual solver.
    return GasSurfaceConductance(value,ground,resistance,pond,valid)
