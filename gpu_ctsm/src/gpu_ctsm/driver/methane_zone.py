"""Atomic single-zone CH4/O2 source -> reaction/diffusion transaction."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.methane_production import methane_production,update_vertical_redox_lag
from ..biogeochem.methane_oxidation import methane_oxidation_potential
from ..biogeochem.methane_exchange import (AerenchymaForcing,aerenchyma_potential,aerenchyma_column,methane_ebullition)
from ..biogeochem.methane_competition import MethaneDemands,methane_oxygen_competition,route_methane_sources
from ..biogeochem.methane_surface import SurfaceGasState,SurfaceMethaneSoil,surface_gas_sources
from ..biogeochem.methane_diffusion import gas_phase_partition,soil_gas_diffusivity,gas_surface_conductance
from ..biogeochem.methane_solver import gas_diffusion_step


class MethaneZoneState(NamedTuple):
    methane: jax.Array  # physical layer, mol/m3 total volume
    oxygen: jax.Array
    surface: SurfaceGasState
    layer_redox: jax.Array  # only unsaturated call updates global layer memory


class MethanePatchBoundary(NamedTuple):
    effective_roots: jax.Array  # patch,layer
    root_fraction: jax.Array
    transpiration: jax.Array  # patch, mm/s
    annual_npp: jax.Array  # patch, gC/m2/year
    ground_conductance: jax.Array  # patch, m/s
    tiller_porosity: jax.Array  # already mapped FATES source blend
    vegetated: jax.Array  # patch bool
    weight: jax.Array  # complete column patch weights, includes bare patch
    aboveground_npp: object = None
    belowground_npp: object = None


class MethaneZoneForcing(NamedTuple):
    soil: object  # GasSoil
    snow: object  # GasSnow
    nodes: jax.Array
    interfaces: jax.Array
    potential_mm: jax.Array
    production: object  # MethaneProductionForcing: actual soil HR/held FATES inputs
    patches: MethanePatchBoundary
    atmosphere: jax.Array  # CH4/O2 mol/m3 air
    ground_conductance: jax.Array  # column conductance BEFORE this zone call
    surface_water: jax.Array  # mm
    surface_fraction: jax.Array
    microtopography_sigma: jax.Array
    atmospheric_pressure: jax.Array  # Pa


class MethaneZoneParameters(NamedTuple):
    production: object
    oxidation: object
    aerenchyma: object
    diffusion: object
    maximum_saturation: jax.Array
    redox_timescale: jax.Array  # seconds, source parameter days converted upstream


class MethaneZoneStep(NamedTuple):
    state: MethaneZoneState
    production: object
    competition: object
    routing: object
    surface: object
    diffusion: object
    ground_conductance: jax.Array  # native CH4 conductance output; applies on commit
    methane_residual: jax.Array  # mol/m2 whole-zone receipt
    oxygen_residual: jax.Array
    committed: jax.Array  # zone only, not full inundated+unsaturated host record


def methane_zone_step(state,forcing,parameters,water_table_layer,timestep,*,saturated=False,
        anoxia=True,freeze_out=False,prognostic_aerenchyma=True,fixed_aerenchyma_oxidation=0.,annual_inundation_known=True):
    """Selected vertical-soil/FATES source sequence, one zone transaction.

    Explicit daily/yearly plant and soil boundaries remain required. Full
    source driver calls unsaturated then saturated and persists the modified
    column ground conductance between them. The outer gas/land transaction
    must commit both zones, inundation mixing/annual memory and physical/soil
    state together. This routine must not advance those clocks independently.
    """
    f=forcing;p=parameters;soil=f.soil;dz=soil.thickness;n=jnp.size(dz);jwt=water_table_layer
    if jnp.shape(state.methane)!=(n,) or jnp.shape(state.oxygen)!=(n,) or jnp.shape(state.layer_redox)!=(n,):
        raise ValueError('physical gas and redox layer capacities must match')
    lag=update_vertical_redox_lag(state.layer_redox,jwt,timestep,p.redox_timescale)
    memory=state.layer_redox if saturated else lag.value
    mf=f.production._replace(lagged_layer_saturation=memory,oxygen=state.oxygen)
    production=methane_production(mf,p.production,jwt,saturated=saturated,anoxia=anoxia,annual_inundation_known=annual_inundation_known)
    oxidation=methane_oxidation_potential(state.methane,state.oxygen,soil.temperature,soil.water_volume,
        soil.porosity,f.potential_mm,jwt,p.oxidation,saturated=saturated)
    def patch_flux(patch):
        boundary=AerenchymaForcing(soil.porosity,soil.water_volume,soil.temperature,state.methane,state.oxygen,
            patch.effective_roots,patch.root_fraction,f.nodes,dz,patch.transpiration,patch.annual_npp,
            patch.ground_conductance,f.atmosphere[0],f.atmosphere[1],patch.tiller_porosity,
            patch.aboveground_npp,patch.belowground_npp)
        return aerenchyma_potential(boundary,p.aerenchyma,jwt,vegetated=patch.vegetated,saturated=saturated,
            prognostic_oxidation=prognostic_aerenchyma)
    potentials=jax.vmap(patch_flux)(f.patches)
    exchange=aerenchyma_column(state.methane,production.methane,potentials,f.patches.weight,timestep)
    bubbles=methane_ebullition(state.methane,soil.temperature,soil.porosity,f.nodes,f.interfaces,jwt,
        f.atmospheric_pressure,f.surface_water,f.surface_fraction,p.maximum_saturation,timestep,saturated=saturated)
    demands=MethaneDemands(production.methane,oxidation.methane,exchange.methane,bubbles.rate,
        oxidation.oxygen,production.oxygen_demand,exchange.oxygen_import)
    competition=methane_oxygen_competition(state.methane,state.oxygen,demands,timestep,
        prognostic_aerenchyma=prognostic_aerenchyma,fixed_aerenchyma_oxidation=fixed_aerenchyma_oxidation)
    routing=route_methane_sources(competition,dz,jwt,saturated=saturated)
    sf=SurfaceMethaneSoil(soil.porosity[0],soil.suction[0],soil.exponent[0],soil.water_volume[0],
        f.potential_mm[0],soil.temperature[0],f.microtopography_sigma,f.surface_water)
    surface=surface_gas_sources(state.surface,sf,p.oxidation,routing.surface_ebullition,timestep,saturated=saturated)
    old=jnp.stack((state.methane,state.oxygen),axis=-1)
    phase=gas_phase_partition(old,jnp.stack((surface.state.methane,surface.state.oxygen)),f.atmosphere,
        soil,jwt,saturated=saturated,freeze_out=freeze_out)
    d=soil_gas_diffusivity(soil,phase,p.diffusion,jwt,saturated=saturated)
    conductance=gas_surface_conductance(soil,f.snow,p.diffusion,f.ground_conductance)
    source=jnp.concatenate((surface.source[None,:],routing.soil_source))
    diffusion=gas_diffusion_step(phase,d,conductance,dz,surface.state.thickness,source,timestep,jwt,saturated=saturated)
    new=diffusion.concentration
    candidate=MethaneZoneState(new[1:,0],new[1:,1],SurfaceGasState(new[0,0],new[0,1],surface.state.thickness),memory)
    actual=competition.realized;dt=jnp.asarray(timestep)
    carbon=(jnp.sum((candidate.methane-state.methane)*dz)
        +candidate.surface.methane*candidate.surface.thickness-state.surface.methane*state.surface.thickness
        +jnp.sum((actual.oxidation-actual.production)*dz)*dt
        +surface.methane_oxidation*surface.state.thickness*dt
        +(routing.atmospheric_aerenchyma+routing.atmospheric_ebullition+diffusion.surface_flux[0])*dt)
    oxygen=(jnp.sum((candidate.oxygen-state.oxygen)*dz)
        +candidate.surface.oxygen*candidate.surface.thickness-state.surface.oxygen*state.surface.thickness
        +jnp.sum((actual.oxygen_oxidation+actual.oxygen_decomposition-actual.oxygen_aerenchyma)*dz)*dt
        +surface.oxygen_oxidation*surface.state.thickness*dt+diffusion.surface_flux[1]*dt
        +diffusion.scheme_exchange[1]-diffusion.oxygen_correction_mass)
    geometry=(jnp.all(jnp.abs(mf.temperature-soil.temperature)<1e-12)&jnp.all(jnp.abs(mf.thickness-dz)<1e-12)
        &jnp.all(jnp.abs(jnp.diff(f.interfaces)-dz)<1e-12)
        &(jnp.abs(jnp.sum(mf.respiration*dz)-mf.som_respiration-mf.litter_respiration)<1e-12))
    valid=(production.valid&oxidation.valid&exchange.valid&bubbles.valid&competition.valid&routing.valid
        &surface.valid&diffusion.valid&geometry&(lag.valid if not saturated else True)
        &jnp.all(jnp.isfinite(state.layer_redox)&(state.layer_redox>=0.)&(state.layer_redox<=1.))
        &jnp.isfinite(carbon)&(jnp.abs(carbon)<1e-8)&jnp.isfinite(oxygen)&(jnp.abs(oxygen)<1e-8))
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,state)
    return MethaneZoneStep(selected,production,competition,routing,surface,diffusion,conductance.value[0],carbon,oxygen,valid)
