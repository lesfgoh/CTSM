"""Explicit offline forcing policies and pure JAX atmospheric conversions."""
from dataclasses import asdict, dataclass
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class ForcingPolicy:
    clock_basis: str  # UTC or local_standard; archive itself does not identify it
    utc_offset_hours: float  # zero for UTC, local UTC offset otherwise
    solar_geometry: str  # circular_365 or provided_declination
    visible_fraction: float
    diffuse_fraction: float | None  # fixed partition only
    longwave: str  # provided or constant
    longwave_constant: float | None
    co2_ppm: float
    night_shortwave: str  # zero, error, or preserve atmospheric incident flux
    dry_air_gas_constant: float = 287.04
    air_heat_capacity: float = 1004.64
    shortwave_partition: str = 'fixed'

    def __post_init__(self):
        if self.clock_basis not in ('UTC','local_standard') or not (-14.<=self.utc_offset_hours<=14.):
            raise ValueError('select UTC/local_standard and a valid UTC offset')
        if self.clock_basis=='UTC' and self.utc_offset_hours!=0.:
            raise ValueError('UTC clock basis requires zero offset')
        if self.solar_geometry not in ('circular_365','provided_declination'):
            raise ValueError('select an explicit solar geometry policy')
        if self.shortwave_partition == 'clm4_offline':
            if self.visible_fraction != .5 or self.diffuse_fraction is not None:
                raise ValueError('clm4_offline requires visible_fraction=0.5 and no diffuse_fraction')
        elif self.shortwave_partition == 'fixed':
            if not (0. <= self.visible_fraction <= 1. and self.diffuse_fraction is not None
                    and 0. <= self.diffuse_fraction <= 1.):
                raise ValueError('fixed radiation partition fractions must lie in [0,1]')
        else:
            raise ValueError('select fixed or clm4_offline shortwave partition')
        if self.longwave not in ('provided','constant') or (self.longwave=='constant' and (self.longwave_constant is None or not math.isfinite(self.longwave_constant) or not self.longwave_constant>=0.)):
            raise ValueError('longwave must be provided or have an explicit nonnegative constant')
        if self.longwave=='provided' and self.longwave_constant is not None:
            raise ValueError('provided longwave cannot also specify a constant')
        if not all(math.isfinite(x) and x>0. for x in (self.co2_ppm,self.dry_air_gas_constant,self.air_heat_capacity)):
            raise ValueError('CO2 and thermodynamic constants must be positive')
        if self.night_shortwave not in ('zero','error','preserve'):
            raise ValueError('select a night-shortwave zero/error/preserve policy')


class AtmosphericForcing(NamedTuple):
    time: jax.Array  # seconds since 2003-01-01 on noleap calendar, archive clock
    temperature: jax.Array  # measured air T, K; host thm height correction is separate
    specific_humidity: jax.Array
    pressure: jax.Array
    wind: jax.Array
    height: jax.Array
    precipitation: jax.Array  # kg/m2/s, numerically equal to archive mm/s
    coszen: jax.Array
    direct_shortwave: jax.Array  # (...,VIS/NIR), W/m2
    diffuse_shortwave: jax.Array
    longwave: jax.Array
    co2_partial_pressure: jax.Array
    oxygen_partial_pressure: jax.Array
    density: jax.Array
    potential_temperature: jax.Array
    discarded_shortwave: jax.Array
    valid: jax.Array


def solar_cosine(time_seconds,latitude,longitude,policy,declination=None):
    """Explicit circular noleap orbit or supplied declination (radians).

    circular_365 is a defined approximation: obliquity 23.44 degrees, equinox
    at noleap day 80, no equation of time. It does not reproduce CTSM's orbital
    year and interval-averaged zenith calculation. Longitude is east-positive.
    """
    utc=jnp.asarray(time_seconds)-3600.*policy.utc_offset_hours
    days=utc/86400.
    if policy.solar_geometry=='circular_365':
        if declination is not None:
            raise ValueError('circular orbit does not accept supplied declination')
        phase=2.*jnp.pi*(jnp.mod(days,365.)-79.)/365.
        declination=jnp.arcsin(jnp.sin(jnp.deg2rad(23.44))*jnp.sin(phase))
    elif declination is None:
        raise ValueError('provided_declination requires a declination array in radians')
    latitude=jnp.deg2rad(latitude)
    hour_angle=2.*jnp.pi*(jnp.mod(days,1.)+longitude/360.-.5)
    return jnp.sin(latitude)*jnp.sin(declination)+jnp.cos(latitude)*jnp.cos(declination)*jnp.cos(hour_angle)


def prepare_arrays(time,fields,latitude,longitude,policy: ForcingPolicy,*,longwave=None,declination=None):
    """Pure JAX array adapter; policy is static under jit."""
    time=jnp.asarray(time)
    temperature,pressure,q,wind,height,solar,precipitation=[jnp.asarray(fields[n]) for n in
        ('temperature','pressure','specific_humidity','wind','height','shortwave','precipitation')]
    coszen=solar_cosine(time,latitude,longitude,policy,declination)
    day=coszen>0.
    keep = day | (policy.night_shortwave == 'preserve')
    discarded=jnp.where(keep,0.,solar)
    incoming=jnp.where(keep,solar,0.)
    bands=incoming[...,None]*jnp.array([policy.visible_fraction,1.-policy.visible_fraction])
    if policy.shortwave_partition == 'clm4_offline':
        # CLM4 Technical Note, section 17.1, equations 17.7 and 17.8.
        c0 = jnp.array([.17639, .29548], dtype=bands.dtype)
        c1 = jnp.array([.00380, .00504], dtype=bands.dtype)
        c2 = jnp.array([-9.0039e-6, -1.4957e-5], dtype=bands.dtype)
        c3 = jnp.array([8.1351e-9, 1.4881e-8], dtype=bands.dtype)
        fraction = jnp.clip(c0 + bands * (c1 + bands * (c2 + bands * c3)), .01, .99)
        direct = bands * fraction
        diffuse = bands - direct
    else:
        direct = bands * (1. - policy.diffuse_fraction)
        diffuse = bands * policy.diffuse_fraction
    if policy.longwave=='constant':
        if longwave is not None:
            raise ValueError('constant longwave policy does not accept a supplied array')
        lw=jnp.full_like(temperature,policy.longwave_constant)
    elif longwave is None:
        raise ValueError('provided longwave policy requires a longwave array')
    else:
        lw=jnp.broadcast_to(jnp.asarray(longwave),jnp.shape(temperature))
    density=pressure/(policy.dry_air_gas_constant*temperature*(1.+.61*q))
    potential=temperature*(100000./pressure)**(policy.dry_air_gas_constant/policy.air_heat_capacity)
    valid=jnp.isfinite(coszen)&(latitude>=-90.)&(latitude<=90.)&jnp.isfinite(longitude)
    for value in (temperature,pressure,height):valid &= jnp.isfinite(value)&(value>0.)
    for value in (q,wind,solar,precipitation,lw):valid &= jnp.isfinite(value)&(value>=0.)
    valid &= (q<1.)&jnp.isfinite(density)&(density>0.)&jnp.isfinite(potential)
    if declination is not None:
        valid &= jnp.isfinite(declination)&(jnp.abs(declination)<=jnp.pi/2.)
    if policy.night_shortwave=='error':valid &= day | (solar==0.)
    return AtmosphericForcing(time,temperature,q,pressure,wind,height,precipitation,coszen,direct,diffuse,lw,
        pressure*policy.co2_ppm*1e-6,pressure*.209,density,potential,discarded,valid)


@dataclass(frozen=True)
class PreparedForcing:
    fields: AtmosphericForcing
    manifest: dict


def prepare_forcing(series,policy,*,longwave=None,declination=None):
    """Host wrapper retaining source metadata and every chosen policy."""
    fields=prepare_arrays(series.time,series.fields,series.latitude,series.longitude,policy,
                           longwave=longwave,declination=declination)
    manifest=dict(source=series.metadata,policy=asdict(policy),latitude=series.latitude,
        longitude=series.longitude,records=len(series.time),
        solar_note='circular orbit is approximate; host orbital/interval geometry not reproduced',
        longwave_note='explicit forcing choice; historical longwave construction unavailable',
        density_formula='P / (Rd*T*(1+0.61*q))',potential_temperature_formula='T*(100000/P)**(Rd/cp)',
        historical_replay=False)
    return PreparedForcing(fields,manifest)
