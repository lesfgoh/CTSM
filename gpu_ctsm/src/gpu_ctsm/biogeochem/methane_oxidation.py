"""Source ch4_oxid potentials; oxygen-limited realization belongs to ch4_tran."""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class MethaneOxidationParameters(NamedTuple):
    maximum_saturated: jax.Array  # mol CH4/m3 water/s
    methane_half_saturated: jax.Array  # mol/m3 water
    q10: jax.Array
    critical_potential: jax.Array  # mm, negative moisture inhibition scale
    oxygen_half: jax.Array  # mol/m3 water
    methane_half_unsaturated: jax.Array
    maximum_unsaturated: jax.Array


class MethaneOxidationPotential(NamedTuple):
    methane: jax.Array  # mol/m3 soil/s, demand only, not a realized removal
    oxygen: jax.Array
    dissolved_methane: jax.Array  # relative to water volume
    dissolved_oxygen: jax.Array
    moisture_factor: jax.Array
    valid: jax.Array


def methane_oxidation_potential(methane,oxygen,temperature,water_volume,porosity,potential_mm,
        water_table_layer,parameters,*,saturated=False):
    """ch4_oxid on trailing physical-soil layers; accepts column batching.

    jwt is the one-based last layer above the water table (zero means none).
    The source selects high-affinity upland parameters using sat/jwt, but
    selects Henry partitioning using jwt alone; preserve both decisions.
    Inputs use concentration per total soil volume and matric potential mm,
    not the MPa boundary used by soil decomposition scalars. No stocks advance
    here; subsequent transport resolves oxygen availability and competition.
    """
    ch4,o2,t,water,phi,psi=jnp.broadcast_arrays(*(jnp.asarray(x) for x in
        (methane,oxygen,temperature,water_volume,porosity,potential_mm)))
    if ch4.ndim<1:raise ValueError('physical soil layer axis required')
    p=parameters;j=jnp.arange(ch4.shape[-1])+1;jwt=jnp.asarray(water_table_layer)[...,None]
    above=j<=jwt;low_affinity=jnp.asarray(saturated)[...,None]|~above
    km=jnp.where(low_affinity,jnp.asarray(p.methane_half_saturated)[...,None],jnp.asarray(p.methane_half_unsaturated)[...,None])
    vmax=jnp.where(low_affinity,jnp.asarray(p.maximum_saturated)[...,None],jnp.asarray(p.maximum_unsaturated)[...,None])
    pore=jnp.maximum(phi-water,0.);liquid=jnp.minimum(phi,water)
    moisture=jnp.where(above&(psi<0.),jnp.exp(-jnp.where(above&(psi<0.),psi,0.)/jnp.asarray(p.critical_potential)[...,None]),1.)
    def relative(concentration,coefficient,theta):
        inverse=jnp.exp(-coefficient*(1./t-1./298.)+jnp.log(theta))
        henry=t/inverse*.0821
        return concentration/jnp.where(above,liquid+pore/henry,phi)
    dissolved_ch4=relative(ch4,1600.,714.29);dissolved_o2=relative(o2,1500.,769.23)
    oxidation=(vmax*liquid*dissolved_ch4/(km+dissolved_ch4)
        *dissolved_o2/(jnp.asarray(p.oxygen_half)[...,None]+dissolved_o2)
        *jnp.asarray(p.q10)[...,None]**((t-(273.15+12.))/10.)*moisture)
    oxidation=jnp.where(t<=273.15,0.,oxidation)
    valid=jnp.all(jnp.isfinite(ch4)&(ch4>=0.)&jnp.isfinite(o2)&(o2>=0.)
        &jnp.isfinite(t)&(t>0.)&jnp.isfinite(water)&(water>=0.)&jnp.isfinite(phi)&(phi>0.)&(phi<=1.)
        &jnp.isfinite(psi)&jnp.isfinite(oxidation)&(oxidation>=0.),axis=-1)
    valid=valid&jnp.squeeze(jnp.isfinite(jwt)&(jwt==jnp.floor(jwt))&(jwt>=0)&(jwt<=ch4.shape[-1]),axis=-1)
    for value in (p.methane_half_saturated,p.methane_half_unsaturated,p.oxygen_half,p.q10):
        valid=valid&jnp.isfinite(value)&(jnp.asarray(value)>0.)
    for value in (p.maximum_saturated,p.maximum_unsaturated):valid=valid&jnp.isfinite(value)&(jnp.asarray(value)>=0.)
    valid=valid&jnp.isfinite(p.critical_potential)&(jnp.asarray(p.critical_potential)<0.)
    return MethaneOxidationPotential(oxidation,oxidation*2.,dissolved_ch4,dissolved_o2,moisture,valid)
