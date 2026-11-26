"""Cold memory defaults and all-or-nothing daily checkpoints."""
from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_vegetated_land import coupled
from gpu_ctsm.driver.phenology import initialize_environmental_site_memory,commit_environmental_site
from gpu_ctsm.state.phenology import CohortPhenologyState
from gpu_ctsm.biogeochem.running_summary import update_fixed_window


class Clock(NamedTuple):
    step: object


class Day(NamedTuple):
    state: object
    valid: object


class Interval(NamedTuple):
    state: object
    elapsed: object
    valid: object


def initialized():
    land=coupled.LAND._replace(auxiliary=coupled.VegetationMemory(jnp.zeros(2),jnp.asarray(0.)))
    plants=coupled.PLANTS._replace(phenology=CohortPhenologyState(jnp.full(2,2),
        jnp.ones(2),jnp.ones(2),jnp.ones(2)))
    return initialize_environmental_site_memory(land,plants,Clock(jnp.array(0)),2,1)


def test_cold_memory_requires_explicit_cohort_state_and_preserves_physical_pools():
    out=initialized();assert out.valid
    state=out.state
    assert state.phenology.model_date==0
    np.testing.assert_array_equal(state.phenology.temperature_memory,0.)
    np.testing.assert_array_equal(state.phenology.liquid_memory,.5)
    assert state.land.auxiliary.temperature==288.15
    assert state.land.auxiliary.temperature_summary.mean==288.15
    assert state.land.auxiliary.temperature_summary.index==0
    jax.tree.map(np.testing.assert_array_equal,state.plants.carbon,coupled.PLANTS.carbon)
    jax.tree.map(np.testing.assert_array_equal,state.land.land,coupled.LAND.land)
    with pytest.raises(ValueError,match='cohort phenology'):
        initialize_environmental_site_memory(state.land,coupled.PLANTS,state.clock,2,1)
    with pytest.raises(ValueError,match='restore existing'):
        initialize_environmental_site_memory(state.land,state.plants,state.clock,2,1)


def test_record_temperature_uses_one_endpoint_update_and_rejects_incomplete_duration():
    initial=initialized().state.land
    state=initial._replace(auxiliary=initial.auxiliary._replace(temperature=jnp.array(300.)))
    out=jax.jit(coupled.update_record_temperature)(Interval(state,1800.,True))
    assert out.valid
    summary=out.state.auxiliary.temperature_summary
    assert summary.index==1 and summary.mean==288.15
    np.testing.assert_allclose(summary.current_mean,300./48.,rtol=1e-14)
    incomplete=coupled.update_record_temperature(Interval(state,900.,True))
    assert not incomplete.valid
    invalid=coupled.update_record_temperature(Interval(state,1800.,False))
    assert not invalid.valid
    # Neither proposal mutates the checkpoint.
    assert initial.auxiliary.temperature_summary.index==0


def test_daily_commit_selects_entire_checkpoint_and_checks_clock_date_and_cadence():
    initial=initialized().state
    summary=initial.land.auxiliary.temperature_summary
    summary=jax.lax.scan(lambda s,_:(update_fixed_window(s,300.).state,None),summary,None,length=48)[0]
    land=initial.land._replace(auxiliary=initial.land.auxiliary._replace(
        temperature=jnp.array(300.),temperature_summary=summary))
    plants=initial.plants._replace(diameter=initial.plants.diameter+1.)
    clock=Clock(jnp.array(48));day=Day(initial.phenology._replace(model_date=jnp.array(1)),True)
    run=jax.jit(commit_environmental_site)
    accepted=run(initial,land,plants,clock,day,True)
    assert accepted.valid
    jax.tree.map(np.testing.assert_array_equal,accepted.state.land,land)
    jax.tree.map(np.testing.assert_array_equal,accepted.state.plants,plants)
    candidates=[(land,clock,day,False),(land,Clock(jnp.array(47)),day,True),
        (land,clock,day._replace(valid=False),True),
        (land,clock,day._replace(state=initial.phenology),True)]
    bad=summary._replace(definition=summary.definition._replace(update_period=jnp.array(3600.)))
    candidates.append((land._replace(auxiliary=land.auxiliary._replace(temperature_summary=bad)),clock,day,True))
    for candidate,c,d,valid in candidates:
        out=run(initial,candidate,plants,c,d,valid)
        assert not out.valid
        jax.tree.map(np.testing.assert_array_equal,out.state,initial)


def test_persistent_litter_and_held_flux_are_mandatory_checkpoint_fields():
    from gpu_ctsm.biogeochem.litter import cold_fragmenting_litter
    initial=initialized().state._replace(litter=cold_fragmenting_litter(4),soil_litter_flux=jnp.zeros((3,4)))
    summary=initial.land.auxiliary.temperature_summary
    summary=jax.lax.scan(lambda s,_:(update_fixed_window(s,300.).state,None),summary,None,length=48)[0]
    land=initial.land._replace(auxiliary=initial.land.auxiliary._replace(temperature_summary=summary))
    day=Day(initial.phenology._replace(model_date=jnp.array(1)),True);clock=Clock(jnp.array(48))
    litter=jax.tree.map(lambda x:x+.1,initial.litter)
    with pytest.raises(ValueError,match='checkpoint fields'):
        commit_environmental_site(initial,land,initial.plants,clock,day,True)
    def commit(flux):
        return commit_environmental_site(initial,land,initial.plants,clock,day,True,
            litter=litter,soil_litter_flux=flux)
    out=jax.jit(commit)(jnp.full((3,4),.001))
    assert out.valid
    jax.tree.map(np.testing.assert_array_equal,out.state.litter,litter)
    invalid=jax.jit(commit)(jnp.full((3,4),jnp.nan))
    assert not invalid.valid
    jax.tree.map(np.testing.assert_array_equal,invalid.state,initial)


def test_daily_respiration_hold_publishes_only_with_entire_midnight_checkpoint():
    from gpu_ctsm.biogeochem.fates_gas_boundary import cold_respiration_hold,prepare_respiration_hold
    from gpu_ctsm.biogeochem.carbon_balance import daily_carbon_budget
    from gpu_ctsm.state.carbon import DailyCarbonState
    initial=initialized().state
    raw=initial.land._replace(auxiliary=initial.land.auxiliary._replace(temperature_summary=None))
    initialized_hold=initialize_environmental_site_memory(raw,initial.plants,initial.clock,2,1,
        respiration_hold=cold_respiration_hold(2))
    assert initialized_hold.valid
    initial=initialized_hold.state
    buffers=DailyCarbonState(jnp.array([.01,.02]),jnp.array([.005,.015]),jnp.zeros(2),jnp.full(2,86400.))
    budget=daily_carbon_budget(buffers,.25,jnp.ones(2))
    published=prepare_respiration_hold(initial.respiration_hold,budget,365.)
    summary=jax.lax.scan(lambda s,_:(update_fixed_window(s,300.).state,None),
        initial.land.auxiliary.temperature_summary,None,length=48)[0]
    land=initial.land._replace(auxiliary=initial.land.auxiliary._replace(temperature_summary=summary))
    day=Day(initial.phenology._replace(model_date=jnp.array(1)),True)
    def commit(flag,hold):
        return commit_environmental_site(initial,land,initial.plants,Clock(jnp.array(48)),day,flag,
            respiration_hold=hold)
    accepted=jax.jit(commit)(published.valid,published.state)
    assert accepted.valid and jnp.all(accepted.state.respiration_hold.initialized)
    np.testing.assert_allclose(accepted.state.respiration_hold.maintenance,buffers.maintenance*365.)
    for flag,hold in [(False,published.state),(True,published.state._replace(maintenance=jnp.full(2,jnp.nan)))]:
        failed=commit(flag,hold)
        assert not failed.valid
        jax.tree.map(np.testing.assert_array_equal,failed.state,initial)
    with pytest.raises(ValueError,match='respiration hold checkpoint'):
        commit_environmental_site(initial,land,initial.plants,Clock(jnp.array(48)),day,True)


def test_patch_npp_checkpoint_retains_signed_exports_and_rolls_back_with_day():
    from gpu_ctsm.biogeochem.fates_npp_boundary import cold_patch_npp
    from test_fates_npp_boundary import export
    initial=initialized().state._replace(patch_npp=cold_patch_npp(2))
    summary=jax.lax.scan(lambda s,_:(update_fixed_window(s,300.).state,None),
        initial.land.auxiliary.temperature_summary,None,length=48)[0]
    land=initial.land._replace(auxiliary=initial.land.auxiliary._replace(temperature_summary=summary))
    day=Day(initial.phenology._replace(model_date=jnp.array(1)),True)
    proposed=export(3)
    def commit(flag,npp):
        return commit_environmental_site(initial,land,initial.plants,Clock(jnp.array(48)),day,flag,patch_npp=npp)
    out=jax.jit(commit)(True,proposed)
    assert out.valid
    jax.tree.map(np.testing.assert_array_equal,out.state.patch_npp,proposed)
    for flag,npp in [(False,proposed),(True,proposed._replace(annual_sum=proposed.annual_sum+1.))]:
        failed=commit(flag,npp)
        assert not failed.valid
        jax.tree.map(np.testing.assert_array_equal,failed.state,initial)
    with pytest.raises(ValueError,match='patch NPP checkpoint'):
        commit_environmental_site(initial,land,initial.plants,Clock(jnp.array(48)),day,True)
