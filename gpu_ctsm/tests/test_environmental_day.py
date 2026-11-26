"""Full-day site memory/cohort/physics transactions and midnight optics."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from test_vegetated_land import coupled
from test_snow_optical_proposal import tables
from test_source_snow_land import PARAMETERS
from test_environmental_cohort_phenology import setup as phenology_setup
from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
from gpu_ctsm.driver.snow_record import initialize_evolving_snow
from gpu_ctsm.driver.vegetation_snow_record import SnowRecordParameters
from gpu_ctsm.driver.phenology import initialize_environmental_site_memory
from gpu_ctsm.state.phenology import CohortPhenologyState
from gpu_ctsm.state.hydrology import SnowLayers
from gpu_ctsm.state.litter import TissueLitterParameters,FragmentationParameters
from gpu_ctsm.biogeochem.litter import cold_fragmenting_litter,litter_total
from gpu_ctsm.biogeochem.fates_gas_boundary import cold_respiration_hold
from gpu_ctsm.biogeochem.fates_npp_boundary import cold_patch_npp
import cold_vegetated_land as cold
from environmental_day import EnvironmentalParameters,EnvironmentalLitterParameters,advance_environmental_day


def test_complete_prototype_environmental_day_and_whole_state_rollback(tables):
    rad,fits,grain=tables
    land,clock,_=cold.initial_conditions(snow=0.,ground_optics=True)
    snow=SnowLayers(*(jnp.zeros(5) for _ in range(3)))
    land=initialize_evolving_snow(land._replace(land=land.land._replace(snow=snow)),grain.minimum)
    clock=cold_radiation_clock(clock.geometry,ground=clock.ground,snow_capacity=5)
    plants=coupled.PLANTS._replace(phenology=CohortPhenologyState(jnp.full(2,2),
        jnp.ones(2),jnp.ones(2),jnp.ones(2)))
    litter=cold_fragmenting_litter(4)
    litter=jax.tree.map(lambda x:x+.1,litter)
    initialized=initialize_environmental_site_memory(land,plants,clock,2,1,
        litter=litter,soil_litter_flux=jnp.zeros((3,4)),respiration_hold=cold_respiration_hold(2),patch_npp=cold_patch_npp(1))
    assert initialized.valid
    _,site,p,cp,_=phenology_setup()
    p=p._replace(moist_threshold=jnp.array([.5,.5]))
    # Deliberately constructed checkpoint to exercise shedding; no archived
    # initial state is available. Cold initialization is checked separately.
    initial=initialized.state._replace(phenology=site)
    parameters=EnvironmentalParameters(10.,p,cp,4)
    config=SnowRecordParameters(PARAMETERS,17,fits,grain,rad,
        shape='hexagonal_plate',bc_internal=True,dust_internal=False)
    forcing=coupled.records()
    next_forcing=jax.tree.map(lambda x:jnp.concatenate((x[1:],x[:1])),forcing)
    tissue=TissueLitterParameters(jnp.ones(2,dtype=bool),jnp.full(2,.7),
        jnp.tile(jnp.array([.4,.35,.25]),(2,1)),jnp.tile(jnp.array([.3,.4,.3]),(2,1)),
        jnp.tile(jnp.array([.1,.2,.3,.4]),(2,1)))
    def advance(doy,rate_multiplier,vcmax):
        lp=EnvironmentalLitterParameters(tissue,
            FragmentationParameters(jnp.array([.9,.5,.2,.1])*rate_multiplier,1.7,jnp.array(4)),
            jnp.full(4,.8),jnp.full(4,.7),coupled.GRID.thickness,jnp.arange(4),.7,.3)
        return advance_environmental_day(initial,forcing,next_forcing,
            jnp.ones(48,dtype=bool),doy,parameters,source_snow=config,max_attempts=16,litter_parameters=lp,vcmax=vcmax)
    run=jax.jit(advance)
    out=run(jnp.array(201,jnp.int32),1.,50.)
    assert out.committed and out.audit.committed and jnp.all(out.audit.record_committed)
    assert out.state.clock.step==48 and out.state.clock.updates==48
    assert jnp.all(out.state.respiration_hold.initialized)
    np.testing.assert_allclose(out.state.respiration_hold.maintenance,out.audit.stage.budget.maintenance*365.)
    np.testing.assert_allclose(out.state.respiration_hold.growth,out.audit.stage.budget.growth*365.)
    assert out.state.patch_npp.valid
    np.testing.assert_allclose(out.state.patch_npp.annual_sum[0],
        jnp.sum(coupled.DENSITY*(out.audit.stage.budget.net-out.audit.stage.pending_carbon))*1000.*365.,rtol=1e-10,atol=1e-9)
    assert out.state.phenology.model_date==200
    summary=out.state.land.auxiliary.temperature_summary
    assert summary.index==0 and summary.definition.count==48
    assert summary.mean!=288.15
    np.testing.assert_allclose(out.state.phenology.temperature_memory[0],summary.mean-273.15,atol=1e-12)
    np.testing.assert_array_equal(out.state.plants.phenology.status,[3,2])
    assert out.audit.stage.phenology.litter.leaf[0].sum()>0.
    np.testing.assert_allclose(out.audit.carbon_residual,0.,atol=1e-10)
    assert abs(out.audit.water_residual)<1e-7 and abs(out.audit.energy_residual)<1e-4
    assert abs(out.audit.shortwave_residual)<.0864
    assert out.litter.valid and out.soil_boundary.valid
    assert litter_total(out.litter.fragmented)>0. and out.litter.input.source>0.
    assert abs(out.plant_litter_residual)<1e-10
    jax.tree.map(np.testing.assert_array_equal,out.state.litter,out.litter.state)
    np.testing.assert_array_equal(out.state.soil_litter_flux,out.soil_boundary.flux)
    np.testing.assert_allclose(jnp.sum(out.state.soil_litter_flux*coupled.GRID.thickness)*86400./1000.,
        litter_total(out.litter.fragmented),rtol=1e-12)
    # Next-step geometry must use post-dynamics leaf carbon and elongation.
    record=jax.tree.map(lambda x:x[-1],forcing)
    traits=coupled.CanopyTraits(50.,83.5,1e6,1.5,.00963,2.43,2.525e-6,coupled.RATES)
    env=coupled.LeafEnvironment(record.temperature,record.specific_humidity,record.pressure,
        record.co2_partial_pressure,record.oxygen_partial_pressure,100.,.8,record.coszen,
        record.direct_shortwave,record.diffuse_shortwave)
    def geometry(plants):
        return coupled.prepare_vegetation_radiation(plants,coupled.DENSITY,coupled.ALL,coupled.CROWN,
            coupled.AREA,.5,coupled.WIDTHS,coupled.OPTICS,traits,env,height_mode=3,leaf_mode=2,
            cohort_pft=coupled.PFT_IDS,snow_depth=out.state.land.cover.depth,
            radiation_clock=out.state.clock).radiation_geometry
    np.testing.assert_allclose(out.state.clock.geometry.exposed_lai,geometry(out.state.plants).exposed_lai,rtol=1e-12)
    assert not jnp.allclose(out.state.clock.geometry.exposed_lai,geometry(initial.plants).exposed_lai)
    rejected=run(jnp.array(0,jnp.int32),1.,50.)
    assert not rejected.committed
    jax.tree.map(np.testing.assert_array_equal,rejected.state,initial)
    failed_litter=run(jnp.array(201,jnp.int32),1e6,50.)
    assert not failed_litter.committed and not failed_litter.litter.valid
    jax.tree.map(np.testing.assert_array_equal,failed_litter.state,initial)
    # Differentiate through accepted physical records, environmental histories,
    # cohort decisions, allocation and persistent litter routing, at fixed
    # active branches. Include persistent carbon rather than a diagnostic rate.
    def response(vcmax):
        output=run(jnp.array(201,jnp.int32),1.,vcmax)
        return (jnp.sum(coupled.DENSITY*jnp.sum(output.state.plants.carbon.leaf,axis=-1))
            +litter_total(output.state.litter))
    derivative=jax.jit(jax.grad(response))(50.)
    eps=.01;numerical=(response(50.+eps)-response(50.-eps))/(2*eps)
    assert jnp.isfinite(derivative) and abs(derivative)>1e-12
    np.testing.assert_allclose(derivative,numerical,rtol=5e-3,atol=1e-10)
