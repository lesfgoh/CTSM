import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.state.carbon import CohortCarbonTotals
from gpu_ctsm.driver.source_carbon_phase import (cold_source_carbon_phase,prepare_source_carbon_record,
    source_phase_carbon_budget,commit_source_carbon_record,source_phase_carbon_day)


def totals(scale=1.):return CohortCarbonTotals(jnp.array([.001,.002])*scale,jnp.array([.0001,.0002]),jnp.zeros(2))


def test_cold_gate_includes_first_canopy_flux_without_fake_full_day_or_rescaling():
    initial=cold_source_carbon_phase(2,0.,1800.)
    assert initial.valid and jnp.all(initial.state.buffer.elapsed==0.)
    p=jax.jit(prepare_source_carbon_record)(initial.state,totals(),1800.,1800.)
    assert p.valid and p.due and p.window_seconds==1800.
    np.testing.assert_array_equal(p.daily.gross,totals().gross)
    budget=source_phase_carbon_budget(p,.25,jnp.ones(2))
    assert jnp.all(budget.valid)
    np.testing.assert_allclose(budget.growth,.25*(totals().gross-totals().maintenance))
    committed=commit_source_carbon_record(initial.state,p,True)
    assert committed.committed and not committed.state.first_dynamics
    jax.tree.map(lambda x:np.testing.assert_array_equal(x,jnp.zeros(2)),committed.state.buffer)


def steady_cycle(scale):
    state=cold_source_carbon_phase(2,0.,1800.).state
    first=prepare_source_carbon_record(state,totals(scale),1800.,1800.)
    state=commit_source_carbon_record(state,first,True).state
    def step(old,i):
        p=prepare_source_carbon_record(old,totals(scale),1800.,jnp.mod((i+2)*1800.,86400.))
        return commit_source_carbon_record(old,p,True).state,(p.daily.gross,p.due,p.valid)
    return jax.lax.scan(step,state,jnp.arange(48))


def test_shifted_steady_window_spans_48_records_and_includes_current_first_step():
    state,(gross,due,valid)=jax.jit(steady_cycle)(1.)
    assert jnp.all(valid) and jnp.sum(due)==1 and due[-1]
    assert state.time_of_day==1800. and state.records==49
    np.testing.assert_allclose(gross[-1],48.*totals().gross,rtol=1e-14)
    np.testing.assert_array_equal(state.buffer.elapsed,jnp.zeros(2))
    gradient=jax.jit(jax.grad(lambda s:jnp.sum(steady_cycle(s)[1][0][-1])))(1.)
    np.testing.assert_allclose(gradient,48.*jnp.sum(totals().gross),rtol=1e-14)


def test_failed_dynamics_duplicate_or_skipped_source_record_never_updates_phase():
    state=cold_source_carbon_phase(2,0.,1800.).state
    p=prepare_source_carbon_record(state,totals(),1800.,1800.)
    failed=commit_source_carbon_record(state,p,False)
    assert not failed.committed
    jax.tree.map(np.testing.assert_array_equal,failed.state,state)
    accepted=commit_source_carbon_record(state,p,True)
    duplicate=commit_source_carbon_record(accepted.state,p,True)
    assert not duplicate.committed
    jax.tree.map(np.testing.assert_array_equal,duplicate.state,accepted.state)
    assert not prepare_source_carbon_record(state,totals(),1800.,3600.).valid
    assert not prepare_source_carbon_record(state,totals(),900.,1800.).valid
    assert not cold_source_carbon_phase(2,0.,86400.).valid
    assert not cold_source_carbon_phase(2,0.,1000.).valid


def test_original_call_chain_accumulates_in_canopy_not_late_fire_accumulator():
    from pathlib import Path
    root=Path(__file__).parents[2]/'src'
    driver=(root/'main/clm_driver.F90').read_text()
    canopy=(root/'biogeophys/CanopyFluxesMod.F90').read_text()
    interface=(root/'utils/clmfates_interfaceMod.F90').read_text()
    accumulation=(root/'fates/biogeophys/EDAccumulateFluxesMod.F90').read_text()
    assert driver.index('call CanopyFluxes(')<driver.index('call clm_fates%dynamics_driv(')
    assert 'call clm_fates%wrap_accumulatefluxes' in canopy
    wrapper=interface[interface.index(' subroutine wrap_accumulatefluxes('):interface.index(' end subroutine wrap_accumulatefluxes')]
    assert 'AccumulateFluxes_ED' in wrapper
    assert 'ccohort%gpp_acc  = ccohort%gpp_acc  + ccohort%gpp_tstep' in accumulation
    late=interface[interface.index('    subroutine UpdateAccVars('):interface.index('  end subroutine UpdateAccVars')]
    assert 'fates_fire_data_method%UpdateAccVars' in late and 'gpp_acc' not in late


def test_actual_turnover_allocation_and_hold_use_cold_partial_carbon_without_rescaling():
    from test_vegetation import POOLS,PARAMS,targets
    from gpu_ctsm.state.carbon import CohortPlantState
    from gpu_ctsm.biogeochem.fates_gas_boundary import cold_respiration_hold,prepare_respiration_hold
    pools=jax.tree.map(lambda x:jnp.asarray(x)[None,...],POOLS)
    plants=CohortPlantState(jnp.array([10.]),pools)
    initial=cold_source_carbon_phase(1,0.,1800.).state
    flux=CohortCarbonTotals(jnp.array([.001]),jnp.array([.0001]),jnp.zeros(1))
    p=prepare_source_carbon_record(initial,flux,1800.,1800.)
    stage=jax.jit(lambda p:source_phase_carbon_day(p,plants,targets(),PARAMS,.25,1.,1,False))(p)
    assert jnp.all(stage.valid) and jnp.all(stage.budget.valid)
    np.testing.assert_array_equal(stage.budget.gross,flux.gross)
    assert jnp.sum(stage.turnover.litter.leaf)>0.
    held=prepare_respiration_hold(cold_respiration_hold(1),stage.budget,365.)
    assert held.valid
    np.testing.assert_allclose(held.state.maintenance,flux.maintenance*365.)
    failed=commit_source_carbon_record(initial,p,jnp.all(stage.valid)&False)
    assert not failed.committed
    jax.tree.map(np.testing.assert_array_equal,failed.state,initial)


def test_patch_carbon_windows_preserve_active_masks_and_site_clock():
    from gpu_ctsm.driver.source_carbon_phase import (
        cold_source_carbon_phase, prepare_source_carbon_record, patch_carbon_window)
    from gpu_ctsm.state.carbon import CohortCarbonTotals

    phase = cold_source_carbon_phase((2, 2), 0., 1800.).state
    gross = jnp.array([[1., jnp.nan], [2., 3.]])
    active = jnp.array([[True, False], [True, True]])
    zero = jnp.zeros_like(gross)
    proposal = prepare_source_carbon_record(phase, CohortCarbonTotals(gross, zero, zero),
                                            1800., 1800., active=active)
    assert proposal.valid and proposal.due
    patch = patch_carbon_window(proposal, 0)
    np.testing.assert_array_equal(patch.daily.gross, [1., 0.])
    np.testing.assert_array_equal(patch.daily.elapsed, [1800., 0.])
    assert patch.state.records == proposal.state.records
    assert patch.window_seconds == proposal.window_seconds
