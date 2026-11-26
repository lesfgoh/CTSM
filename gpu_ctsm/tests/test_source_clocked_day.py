"""Full-day source-snow optical clock, FATES physiology and carbon allocation."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
from gpu_ctsm.driver.snow_record import initialize_evolving_snow
from gpu_ctsm.driver.vegetation_snow_record import SnowRecordParameters
from gpu_ctsm.state.hydrology import SnowLayers
from test_snow_optical_proposal import tables
from test_source_snow_land import PARAMETERS
from test_vegetated_land import coupled
import cold_vegetated_land as cold


@pytest.fixture(scope='module')
def day_run(tables):
    rad,fits,grain=tables
    land,clock,_=cold.initial_conditions(snow=0.,ground_optics=True)
    snow=SnowLayers(*(jnp.zeros(5) for _ in range(3)))
    land=initialize_evolving_snow(land._replace(land=land.land._replace(snow=snow)),grain.minimum)
    clock=cold_radiation_clock(clock.geometry,ground=clock.ground,snow_capacity=5)
    config=SnowRecordParameters(PARAMETERS,17,fits,grain,rad,
        shape='hexagonal_plate',bc_internal=True,dust_internal=False)
    forcing=coupled.records()
    def advance(land,plants,clock,forcing):
        next_forcing=jax.tree.map(lambda x:jnp.concatenate((x[1:],x[:1])),forcing)
        return coupled.advance_clocked_day(land,plants,clock,forcing,next_forcing,
            jnp.ones(48,dtype=bool),source_snow=config,max_attempts=16)
    run=jax.jit(advance)
    result=run(land,coupled.PLANTS,clock,forcing)
    return land,clock,forcing,run,result


def test_full_clocked_day_closes_independent_carbon_water_heat_and_sw_ledgers(day_run):
    land,clock,forcing,run,(final,plants,memory,audit)=day_run
    assert audit.committed and jnp.all(audit.record_committed)
    assert audit.ledger.records==48 and audit.ledger.elapsed==86400.
    assert memory.step==48 and memory.updates==48
    np.testing.assert_array_equal(audit.buffer.elapsed,jnp.full(2,86400.))
    assert jnp.all(audit.buffer.gross>0.) and jnp.all(audit.stage.valid)
    assert abs(audit.water_residual)<1e-7 and abs(audit.energy_residual)<1e-4
    np.testing.assert_allclose(audit.carbon_residual,0.,atol=1e-10)
    assert abs(audit.shortwave_residual)<.0864
    jax.tree.map(np.testing.assert_array_equal,plants,audit.stage.state)
    # Receipts survive daily allocation; no buffer reset hides carbon fluxes.
    assert audit.stage.turnover.litter.leaf.shape==plants.carbon.leaf.shape
    assert audit.stage.pending_carbon.shape==(2,)


def test_failed_record_stops_the_day_and_rolls_back_external_state(day_run):
    land,clock,forcing,run,result=day_run
    invalid=forcing._replace(valid=forcing.valid.at[20].set(False))
    final,plants,memory,audit=run(land,coupled.PLANTS,clock,invalid)
    assert not audit.committed
    np.testing.assert_array_equal(audit.record_committed[:20],True)
    np.testing.assert_array_equal(audit.record_committed[20:],False)
    assert audit.ledger.records==20 and audit.ledger.elapsed==20.*1800.
    np.testing.assert_array_equal(audit.buffer.elapsed,jnp.full(2,20.*1800.))
    jax.tree.map(np.testing.assert_array_equal,final,land)
    jax.tree.map(np.testing.assert_array_equal,plants,coupled.PLANTS)
    jax.tree.map(np.testing.assert_array_equal,memory,clock)


def test_two_clocked_days_feed_allocated_plants_back_and_preserve_all_receipts(day_run):
    land,clock,forcing,run,(first,plants,first_clock,first_audit)=day_run
    final,final_plants,final_clock,second=run(first,plants,first_clock,forcing)
    assert first_audit.committed and second.committed
    assert final_clock.step==96 and final_clock.updates==96
    assert jnp.any(jnp.abs(final_plants.diameter-coupled.PLANTS.diameter)>1e-10)
    assert jnp.any(jnp.abs(final_clock.geometry.exposed_lai-first_clock.geometry.exposed_lai)>1e-10)
    water=(coupled.total_water(final.land)-coupled.total_water(land.land)
        +first_audit.ledger.water_loss+second.ledger.water_loss
        -first_audit.ledger.water_input-second.ledger.water_input)
    heat=(coupled.land_enthalpy(coupled.GRID,final.land,coupled.HYDRAULICS.porosity,coupled.THERMAL)
        -coupled.land_enthalpy(coupled.GRID,land.land,coupled.HYDRAULICS.porosity,coupled.THERMAL)
        +first_audit.ledger.energy_output+second.ledger.energy_output
        -first_audit.ledger.energy_input-second.ledger.energy_input)/(2.*86400.)
    carbon=coupled.carbon_total(final_plants.carbon)-coupled.carbon_total(coupled.PLANTS.carbon)
    for day in (first_audit,second):
        carbon=carbon+coupled.carbon_total(day.stage.turnover.litter)+day.stage.pending_carbon-day.stage.budget.net
    np.testing.assert_allclose(water,0.,atol=1e-7)
    np.testing.assert_allclose(heat,0.,atol=1e-4)
    np.testing.assert_allclose(carbon,0.,atol=1e-10)


def test_clocked_day_leaf_carbon_gradient_matches_finite_difference(day_run,tables):
    land,clock,forcing,run,result=day_run
    rad,fits,grain=tables
    config=SnowRecordParameters(PARAMETERS,17,fits,grain,rad,
        shape='hexagonal_plate',bc_internal=True,dust_internal=False)
    next_forcing=jax.tree.map(lambda x:jnp.concatenate((x[1:],x[:1])),forcing)
    def response(vcmax):
        _,plants,_,audit=coupled.advance_clocked_day(land,coupled.PLANTS,clock,forcing,next_forcing,
            jnp.ones(48,dtype=bool),vcmax,source_snow=config,max_attempts=16)
        return jnp.sum(coupled.DENSITY*jnp.sum(plants.carbon.leaf,axis=-1)),audit.committed
    f=jax.jit(response)
    derivative=jax.jit(jax.grad(lambda vc:response(vc)[0]))(50.)
    plus,valid_plus=f(50.01);minus,valid_minus=f(49.99)
    assert valid_plus and valid_minus and jnp.isfinite(derivative) and abs(derivative)>1e-10
    np.testing.assert_allclose(derivative,(plus-minus)/.02,rtol=5e-3,atol=1e-10)


def test_clocked_day_grazing_keeps_litter_and_atmospheric_carbon_explicit(day_run,tables):
    from gpu_ctsm.biogeochem.herbivory import GrazingInputs
    from gpu_ctsm.biogeophys.vegetation_geometry import cohort_geometry
    land,clock,forcing,run,(normal,normal_plants,normal_clock,normal_audit)=day_run
    rad,fits,grain=tables
    config=SnowRecordParameters(PARAMETERS,17,fits,grain,rad,
        shape='hexagonal_plate',bc_internal=True,dust_internal=False)
    geometry=cohort_geometry(coupled.PLANTS,coupled.ALL,coupled.CROWN,coupled.AREA,.5,50.,
        jnp.sum(coupled.WIDTHS),height_mode=3,leaf_mode=2)
    grazing=GrazingInputs(.01,.5,geometry.height,geometry.crown_depth,20.,geometry.lai,False,True,.7)
    next_forcing=jax.tree.map(lambda x:jnp.concatenate((x[1:],x[:1])),forcing)
    final,plants,memory,audit=jax.jit(lambda:coupled.advance_clocked_day(land,coupled.PLANTS,
        clock,forcing,next_forcing,jnp.ones(48,dtype=bool),source_snow=config,
        grazing=grazing,max_attempts=16))()
    assert audit.committed and jnp.all(audit.stage.herbivory.valid)
    loss=audit.stage.herbivory
    assert jnp.all(loss.consumed>0.) and jnp.all(loss.litter>0.) and jnp.all(loss.atmosphere>0.)
    residual=(coupled.carbon_total(plants.carbon)-coupled.carbon_total(coupled.PLANTS.carbon)
        +coupled.carbon_total(audit.stage.turnover.litter)+audit.stage.pending_carbon
        +loss.litter+loss.atmosphere-audit.stage.budget.net)
    np.testing.assert_allclose(residual,0.,atol=1e-10)
    np.testing.assert_allclose(audit.carbon_residual,0.,atol=1e-10)
    # Grazing follows the physical records; it changes next-day plant state.
    jax.tree.map(np.testing.assert_array_equal,final,normal)
    jax.tree.map(np.testing.assert_array_equal,memory,normal_clock)
    assert jnp.any(jnp.abs(plants.carbon.leaf-normal_plants.carbon.leaf)>1e-10)


def test_clocked_day_prescribed_phenology_retains_combined_litter_receipts(day_run,tables):
    from gpu_ctsm.biogeochem.phenology_fluxes import PhenologyInputs,PhenologyEvent
    land,clock,forcing,run,result=day_run
    rad,fits,grain=tables
    config=SnowRecordParameters(PARAMETERS,17,fits,grain,rad,
        shape='hexagonal_plate',bc_internal=True,dust_internal=False)
    events=PhenologyInputs((PhenologyEvent('drop','leaf',.02),
        PhenologyEvent('flush','leaf',.05),PhenologyEvent('drop','fine_root',.01)))
    next_forcing=jax.tree.map(lambda x:jnp.concatenate((x[1:],x[:1])),forcing)
    final,plants,memory,audit=jax.jit(lambda:coupled.advance_clocked_day(land,coupled.PLANTS,
        clock,forcing,next_forcing,jnp.ones(48,dtype=bool),source_snow=config,
        phenology=events,deciduous=True,max_attempts=16))()
    assert audit.committed and jnp.all(audit.stage.phenology.valid)
    stage=audit.stage
    assert jnp.all(stage.phenology.transferred>0.)
    assert jnp.all(jnp.sum(stage.phenology.litter.leaf,axis=-1)>0.)
    assert jnp.all(stage.phenology.litter.fine_root>0.)
    jax.tree.map(lambda total,a,b:np.testing.assert_allclose(total,a+b),
        stage.total_litter,stage.phenology.litter,stage.turnover.litter)
    residual=(coupled.carbon_total(plants.carbon)-coupled.carbon_total(coupled.PLANTS.carbon)
        +coupled.carbon_total(stage.total_litter)+stage.pending_carbon-stage.budget.net)
    np.testing.assert_allclose(residual,0.,atol=1e-10)
    np.testing.assert_allclose(audit.carbon_residual,0.,atol=1e-10)
    assert abs(audit.water_residual)<1e-7 and abs(audit.energy_residual)<1e-4


def test_clocked_day_cohort_controller_commits_status_and_target_feedback(day_run,tables):
    from gpu_ctsm.state.phenology import CohortPhenologyState
    from gpu_ctsm.biogeochem.cohort_phenology import CohortPhenologyParameters,SitePhenologyDrivers,cohort_phenology_step
    from gpu_ctsm.biogeochem.growth import growth_targets
    land,clock,forcing,run,result=day_run
    rad,fits,grain=tables
    config=SnowRecordParameters(PARAMETERS,17,fits,grain,rad,
        shape='hexagonal_plate',bc_internal=True,dust_internal=False)
    plants=coupled.PLANTS._replace(phenology=CohortPhenologyState(jnp.full(2,2),
        jnp.ones(2),jnp.ones(2),jnp.ones(2)))
    params=CohortPhenologyParameters(jnp.array([4,1]),True,.5,.5,0.,1.)
    site=SitePhenologyDrivers(jnp.array(2),jnp.array([4,2]),jnp.array([.5,1.]))
    def controller(s):
        def targets(d,el,er,es,active):
            return growth_targets(d,coupled.ALL._replace(leaf_elongation=el,
                root_elongation=er,stem_elongation=es),height_mode=3,leaf_mode=2,wood_mode=3,active=active)
        return cohort_phenology_step(s.phenology,s.carbon,s.diameter,params,site,targets)
    next_forcing=jax.tree.map(lambda x:jnp.concatenate((x[1:],x[:1])),forcing)
    final,updated,memory,audit=jax.jit(lambda:coupled.advance_clocked_day(land,plants,
        clock,forcing,next_forcing,jnp.ones(48,dtype=bool),source_snow=config,
        cohort_phenology=controller,deciduous=jnp.array([True,False]),max_attempts=16))()
    assert audit.committed and jnp.all(audit.stage.cohort_phenology.valid)
    np.testing.assert_array_equal(updated.phenology.status,[3,2])
    np.testing.assert_allclose(updated.phenology.leaf_elongation,[.5,1.])
    np.testing.assert_allclose(updated.phenology.root_elongation,[.75,1.])
    jax.tree.map(np.testing.assert_array_equal,updated.phenology,audit.stage.cohort_phenology.plan.state)
    assert jnp.sum(audit.stage.phenology.litter.leaf[0])>0.
    assert jnp.sum(audit.stage.phenology.litter.leaf[1])==0.
    residual=(coupled.carbon_total(updated.carbon)-coupled.carbon_total(plants.carbon)
        +coupled.carbon_total(audit.stage.total_litter)+audit.stage.pending_carbon-audit.stage.budget.net)
    np.testing.assert_allclose(residual,0.,atol=1e-10)
    assert abs(audit.water_residual)<1e-7 and abs(audit.energy_residual)<1e-4
