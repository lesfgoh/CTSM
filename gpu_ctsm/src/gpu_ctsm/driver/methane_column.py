"""Atomic unsaturated then saturated gas zones with source area remapping."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.methane_inundation import advance_methane_inundation,mix_methane_inundation,zone_inventory
from .methane_zone import methane_zone_step


class MethaneColumnState(NamedTuple):
    unsaturated: object
    saturated: object
    inundation: object  # MethaneInundationMemory


class MethaneColumnStep(NamedTuple):
    state: MethaneColumnState
    unsaturated: object  # proposed zone results, receipts apply only on final commit
    saturated: object
    mixing: object
    ground_conductance: jax.Array  # final native history value, not next record's fresh physical boundary
    methane_flux: jax.Array  # mol/m2/s, both zones weighted
    methane_flux_kg_carbon: jax.Array
    net_carbon_adjustment: jax.Array  # gC/m2/s, native -production+oxidation NEM diagnostic
    methane_residual: jax.Array  # mol/m2, includes explicit first-step remap
    oxygen_residual: jax.Array  # includes native O2 area/correction exchanges
    native_carbon_residual: jax.Array  # gC/m2, native first-step skip retained
    committed: jax.Array
    annual_update: object = None  # proposal, persist only on final checkpoint commit


def methane_column_step(state,forcing,parameters,water_table_layer,timestep,diagnosed_fraction,
        snow_depth,runoff,latitude,runoff_timescale,high_latitude_factor,surface_redox_timescale,
        *,anoxia=True,freeze_out=False,prognostic_aerenchyma=True,fixed_aerenchyma_oxidation=0.,
        annual_history=None,days_per_year=365.):
    """Selected non-lake column; annual/stream/physical producers stay explicit.

    Diagnosis must follow its actual upstream source producer and updated
    runoff history. This wrapper does not invent an inundation recipe. Full
    host integration must also persist annual statistics and lagged O2
    diagnostics from these results in the same accepted record.
    """
    dz=forcing.soil.thickness;dt=jnp.asarray(timestep)
    update=advance_methane_inundation(state.inundation,diagnosed_fraction,snow_depth,runoff,latitude,
        dt,runoff_timescale,high_latitude_factor,surface_redox_timescale)
    memory=update.memory
    mixed=mix_methane_inundation(state.unsaturated,state.saturated,state.inundation.fraction,
        memory.fraction,state.inundation.first_step,dz)
    annual=None;known=True
    if annual_history is not None:
        from ..biogeochem.methane_history import methane_annual_update
        annual=methane_annual_update(annual_history,forcing.production.som_respiration,memory.fraction,dt,days_per_year)
        known=annual.history.initialized
    mf=forcing.production._replace(inundation=memory.fraction,lagged_inundation=memory.lagged_fraction,
        annual_inundation=forcing.production.annual_inundation if annual is None else annual.history.inundation)
    f=forcing._replace(production=mf)
    dry=methane_zone_step(mixed.unsaturated,f,parameters,water_table_layer,dt,anoxia=anoxia,freeze_out=freeze_out,
        prognostic_aerenchyma=prognostic_aerenchyma,fixed_aerenchyma_oxidation=fixed_aerenchyma_oxidation,annual_inundation_known=known)
    # Source mutates the column conductance after its first zone call. Preserve
    # that handoff, including snow resistance, rather than resetting it here.
    wet_input=mixed.saturated._replace(layer_redox=dry.state.layer_redox)
    wet=methane_zone_step(wet_input,f._replace(ground_conductance=dry.ground_conductance),parameters,0,dt,
        saturated=True,anoxia=anoxia,freeze_out=freeze_out,prognostic_aerenchyma=prognostic_aerenchyma,
        fixed_aerenchyma_oxidation=fixed_aerenchyma_oxidation,annual_inundation_known=known)
    candidate=MethaneColumnState(dry.state,wet.state,memory._replace(first_step=jnp.array(False)))
    fraction=memory.fraction;old_fraction=state.inundation.fraction
    before=(1.-old_fraction)*zone_inventory(state.unsaturated,dz)+old_fraction*zone_inventory(state.saturated,dz)
    after=(1.-fraction)*zone_inventory(candidate.unsaturated,dz)+fraction*zone_inventory(candidate.saturated,dz)
    def budget(out):
        a=out.competition.realized
        export=out.routing.atmospheric_aerenchyma+out.routing.atmospheric_ebullition+out.diffusion.surface_flux[0]
        net=jnp.sum((a.oxidation-a.production)*dz)+out.surface.methane_oxidation*out.surface.state.thickness
        oxygen=(jnp.sum((a.oxygen_oxidation+a.oxygen_decomposition-a.oxygen_aerenchyma)*dz)
            +out.surface.oxygen_oxidation*out.surface.state.thickness+out.diffusion.surface_flux[1])
        return jnp.array([net+export,oxygen]),export,net,out.diffusion.scheme_exchange[1]-out.diffusion.oxygen_correction_mass
    dry_rate,dry_export,dry_net,dry_oxygen_change=budget(dry)
    wet_rate,wet_export,wet_net,wet_oxygen_change=budget(wet)
    residual=after-before+((1.-fraction)*dry_rate+fraction*wet_rate)*dt
    carbon=residual[0]-mixed.methane_change
    oxygen=residual[1]-mixed.oxygen_change+(1.-fraction)*dry_oxygen_change+fraction*wet_oxygen_change
    native_carbon=residual[0]*12.011
    export=(1.-fraction)*dry_export+fraction*wet_export
    nem=((1.-fraction)*dry_net+fraction*wet_net)*12.011
    native_valid=state.inundation.first_step|(jnp.abs(native_carbon)<=1e-7)
    shared_redox=jnp.all(state.unsaturated.layer_redox==state.saturated.layer_redox)
    annual_valid=True if annual is None else annual.valid
    valid=(annual_valid&update.valid&mixed.valid&dry.committed&wet.committed&native_valid&shared_redox
        &jnp.isfinite(carbon)&(jnp.abs(carbon)<1e-8)&jnp.isfinite(oxygen)&(jnp.abs(oxygen)<1e-8))
    selected=jax.tree.map(lambda new,old:jnp.where(valid,new,old),candidate,state)
    return MethaneColumnStep(selected,dry,wet,mixed,wet.ground_conductance,export,export*12.011/1000.,nem,
        carbon,oxygen,native_carbon,valid,annual)
