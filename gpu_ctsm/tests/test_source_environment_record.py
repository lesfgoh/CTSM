"""Source carbon/temperature windows and atomic environmental selection."""
from typing import NamedTuple
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_environmental_state import initialized,Clock
from gpu_ctsm.state.carbon import CohortCarbonTotals
from gpu_ctsm.driver.source_carbon_phase import cold_source_carbon_phase
from gpu_ctsm.driver.source_environment_record import (prepare_source_environment_record,
    commit_source_environment_record,prepare_source_site_phenology)


class Interval(NamedTuple):
    state: object
    elapsed: object
    valid: object
    completed: object
    integrated_rates: object


def prepare(site,phase,index):
    temperature=jnp.where(index==48,400.,300.)
    state=site.land._replace(auxiliary=site.land.auxiliary._replace(temperature=temperature))
    shape = phase.buffer.gross.shape
    totals=CohortCarbonTotals(jnp.full(shape,(index+1)*.001),jnp.full(shape,.0001),jnp.zeros(shape))
    raw=Interval(state,jnp.array(1800.),jnp.array(True),jnp.array(True),totals)
    return prepare_source_environment_record(site,phase,raw,jnp.mod((index+1)*1800.,86400.))


def candidate(site,p):
    return site._replace(land=p.interval.state,clock=Clock(site.clock.step+1),
        phenology=site.phenology._replace(model_date=site.phenology.model_date+p.carbon.due.astype(jnp.int32)))


def test_completed_temperature_mean_and_shifted_carbon_are_distinct_at_gate():
    initial=initialized().state;phase=cold_source_carbon_phase(2,0.,1800.).state
    def step(carry,i):
        site,carbon=carry;p=prepare(site,carbon,i)
        out=commit_source_environment_record(site,carbon,p,candidate(site,p),True)
        return (out.site,out.carbon_phase),(p.daily_temperature,p.carbon.daily.gross,p.carbon.due,out.committed)
    (site,phase),(temperature,gross,due,valid)=jax.jit(lambda:jax.lax.scan(step,(initial,phase),jnp.arange(49)))()
    assert jnp.all(valid) and jnp.sum(due)==2 and due[0] and due[-1]
    assert temperature[0]==288.15 and temperature[-1]==300.
    np.testing.assert_allclose(gross[-1],jnp.full(2,.001*(sum(range(1,50))-1)),rtol=1e-14)
    assert site.land.auxiliary.temperature_summary.index==1
    np.testing.assert_allclose(site.land.auxiliary.temperature_summary.current_mean,400./48.,rtol=1e-14)
    assert site.clock.step==49 and site.phenology.model_date==2 and phase.records==49


def test_invalid_optics_or_daily_proposal_restores_both_site_and_carbon_phase():
    site=initialized().state;phase=cold_source_carbon_phase(2,0.,1800.).state
    p=prepare(site,phase,jnp.array(0));next_site=candidate(site,p)
    for record_valid,dynamics_valid in [(False,True),(True,False)]:
        out=commit_source_environment_record(site,phase,p,next_site,record_valid,dynamics_valid=dynamics_valid)
        assert not out.committed
        jax.tree.map(np.testing.assert_array_equal,out.site,site)
        jax.tree.map(np.testing.assert_array_equal,out.carbon_phase,phase)
    repeated=prepare_source_environment_record(site,phase,p.interval,1800.)
    assert not repeated.valid


def test_nongate_cannot_publish_daily_plant_changes_or_skip_clock():
    site=initialized().state;phase=cold_source_carbon_phase(2,0.,1800.).state
    first=prepare(site,phase,jnp.array(0))
    out=commit_source_environment_record(site,phase,first,candidate(site,first),True)
    site,phase=out.site,out.carbon_phase
    p=prepare(site,phase,jnp.array(1));assert p.valid and not p.carbon.due
    wrong=candidate(site,p)._replace(plants=site.plants._replace(diameter=site.plants.diameter+1.))
    assert not commit_source_environment_record(site,phase,p,wrong,True).committed
    wrong=candidate(site,p)._replace(clock=Clock(site.clock.step+2))
    assert not commit_source_environment_record(site,phase,p,wrong,True).committed


def test_actual_site_phenology_uses_completed_tveg24_and_postdrainage_soil():
    from test_environmental_cohort_phenology import setup
    from test_water_cycle import GRID,HYDRAULICS
    _,site_memory,parameters,_,_=setup()
    site=initialized().state._replace(phenology=site_memory)
    phase=cold_source_carbon_phase(2,0.,1800.).state
    proposal=prepare(site,phase,jnp.array(0))
    roots=jnp.array([[.1,.4,.5,0.],[.2,.3,.5,0.]])
    day=jax.jit(lambda p:prepare_source_site_phenology(site,p,10.,200,parameters,jnp.ones(1),
        GRID,HYDRAULICS,roots,3))(proposal)
    assert day.valid and day.state.model_date==200
    np.testing.assert_allclose(day.state.temperature_memory[0],288.15-273.15,atol=1e-12)
    assert proposal.interval.state.auxiliary.temperature==300.
    # A first-step update is not a new completed temperature window.
    assert proposal.daily_temperature!=proposal.interval.state.auxiliary.temperature
    with pytest.raises(ValueError,match='every phenology patch'):
        prepare_source_site_phenology(site,proposal,10.,200,parameters,jnp.ones(2),GRID,HYDRAULICS,roots,3)


def test_demographic_checkpoint_commits_only_at_daily_gate_and_restores_on_late_failure():
    from test_patch_pair import inputs

    patch, _ = inputs()
    patch = patch._replace(cohorts=jax.tree.map(lambda x: x[:2], patch.cohorts),
                           canopy=jax.tree.map(lambda x: x[:2], patch.canopy))
    patches = jax.tree.map(lambda x: x[None, ...], patch)
    from gpu_ctsm.state.environment import SourcePatchTopology
    from gpu_ctsm.demography.patch_area import patch_numbers

    topology = SourcePatchTopology(jnp.array(20, jnp.int32), jnp.ones(1, bool),
                                   patch_numbers(patches), jnp.array(0.))
    site = initialized().state._replace(demography=patches, patch_topology=topology)
    phase = cold_source_carbon_phase(2, 0., 1800.).state
    changed = patches._replace(cohorts=patches.cohorts._replace(
        number=patches.cohorts.number.at[0, 0].multiply(.9)))
    proposal = prepare(site, phase, jnp.array(0))
    next_site = candidate(site, proposal)._replace(demography=changed,
        patch_topology=topology._replace(next_identifier=topology.next_identifier + 1))
    commit = jax.jit(commit_source_environment_record)
    rejected = commit(site, phase, proposal, next_site, False)
    assert not rejected.committed
    jax.tree.map(np.testing.assert_array_equal, rejected.site.demography, patches)
    accepted = commit(site, phase, proposal, next_site, True)
    assert accepted.committed and accepted.site.patch_topology.next_identifier == 21
    assert rejected.site.patch_topology.next_identifier == 20
    jax.tree.map(np.testing.assert_array_equal, accepted.site.demography, changed)

    site, phase = accepted.site, accepted.carbon_phase
    proposal = prepare(site, phase, jnp.array(1))
    conductance = proposal.interval.state.auxiliary.conductance[None, :]
    updated = changed._replace(cohorts=changed.cohorts._replace(
        memory=changed.cohorts.memory._replace(conductance=conductance)))
    unchanged = candidate(site, proposal)._replace(demography=updated)
    assert commit(site, phase, proposal, unchanged, True).committed
    rejected = commit(site, phase, proposal, unchanged._replace(demography=patches), True)
    assert not rejected.committed
    jax.tree.map(np.testing.assert_array_equal, rejected.site.demography, changed)


def test_daily_demographic_coordinator_rejects_failed_patch_before_publication():
    from typing import NamedTuple
    from test_patch_pair import inputs
    from gpu_ctsm.state.environment import SourcePatchTopology
    from gpu_ctsm.demography.patch_area import patch_numbers
    from gpu_ctsm.driver.source_patch_dynamics import (
        DailyPatchProposal, SourcePatchDynamics, advance_source_demographic_day)

    patch, _ = inputs()
    inactive = patch._replace(active=jnp.array(False))
    patches = jax.tree.map(lambda a, b: jnp.stack((a, b)), patch, inactive)
    numbers = patch_numbers(patches)
    topology = SourcePatchTopology(jnp.array(20), jnp.ones(1, bool), numbers, jnp.array(0.))
    site = initialized().state._replace(demography=patches, patch_topology=topology)
    phase = cold_source_carbon_phase(patches.cohorts.number.shape, 0., 1800.).state
    proposal = prepare(site, phase, jnp.array(0))

    class Day(NamedTuple):
        state: object
        valid: object

    day = Day(candidate(site, proposal).phenology, jnp.array(True))

    def run(patch_valid):
        def advance(slot, p, prepared, day):
            return DailyPatchProposal(p._replace(cohorts=p.cohorts._replace(
                number=p.cohorts.number * (500. * prepared.carbon.daily.gross[0] + slot))), jnp.zeros(4), jnp.zeros(1), patch_valid)

        def restructure(inventory, rates, lu, old):
            return SourcePatchDynamics(inventory, old.next_identifier,
                old.landuse_allowed, numbers, jnp.array(0.), None, None, None, jnp.array(True))

        return advance_source_demographic_day(site, proposal, day, advance,
                                               restructure, None, None)

    compiled = jax.jit(run)
    accepted = compiled(True)
    assert accepted.valid
    np.testing.assert_allclose(accepted.site.demography.cohorts.number[0], patch.cohorts.number * .5)
    np.testing.assert_array_equal(accepted.site.demography.cohorts.number[1], patch.cohorts.number)
    rejected = compiled(False)
    assert not rejected.valid
    jax.tree.map(np.testing.assert_array_equal, rejected.site, site)


def test_tropical_daily_binding_publishes_post_structure_litter(monkeypatch):
    import source_environmental_record as example
    from gpu_ctsm.driver import source_patch_dynamics as driver
    from gpu_ctsm.demography.patch_area import patch_numbers
    from gpu_ctsm.state.environment import SourcePatchTopology
    from test_patch_pair import inputs

    patch, _ = inputs()
    inventory = jax.tree.map(lambda x: x[None, ...], patch)
    topology = SourcePatchTopology(jnp.array(20), jnp.ones(1, bool),
        patch_numbers(inventory), jnp.array(0.), jnp.array(.5))
    site = initialized().state._replace(demography=inventory, patch_topology=topology,
        soil_litter_flux=jnp.zeros((3, 2)))
    phase = cold_source_carbon_phase(patch.cohorts.number.size, 0., 1800.).state
    proposal = prepare(site, phase, jnp.array(0))
    from types import SimpleNamespace
    day = SimpleNamespace(state=candidate(site, proposal).phenology, valid=jnp.array(True))

    def patch_day(patch, prepared, day, *, cleanup, rate):
        return driver.DailyPatchProposal(patch, jnp.array([rate, 0., 0., 0.]),
                                       jnp.zeros(1), jnp.array(True))

    def restructure(patches, rates, landuse, *callbacks, **options):
        litter = patches.litter._replace(fragmented=jax.tree.map(
            lambda x: x * rates[0, 0], patches.litter.fragmented))
        return driver.SourcePatchDynamics(patches._replace(litter=litter), jnp.array(21),
            topology.landuse_allowed, topology.patch_numbers, jnp.array(0.),
            None, None, None, jnp.array(True))

    monkeypatch.setattr(example, 'advance_tropical_demographic_patch', patch_day)
    monkeypatch.setattr(driver, 'source_treefall_patch_dynamics', restructure)
    out = jax.jit(lambda: example.advance_tropical_demographic_day(
        site, proposal, day, lambda *args: {'rate': .5},
        site_area=patch.area, create_patch=None, transfer=None, cleanup=None,
        cohort_fusion=None, canopy_update=None, structure_options={},
        litter_boundary=dict(decomp_thickness=jnp.array([.1, .2]),
            decomp_id=jnp.arange(2), max_rooting_index=2,
            wood_cellulose=.6, wood_lignin=.4, seed_leaf_chemistry=jnp.eye(3))))()
    assert out.valid and out.site.patch_topology.next_identifier == 21
    assert jnp.sum(out.site.soil_litter_flux) > 0.
    np.testing.assert_allclose(out.site.demography.litter.fragmented.leaf,
                               inventory.litter.fragmented.leaf * .5)
