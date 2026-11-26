import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.state.evolving_land import EvolvingLandState
from gpu_ctsm.state.snow_cover import SnowCoverState
from gpu_ctsm.state.hydrology import SurfaceWater
from gpu_ctsm.biogeophys.snow_cover import SnowCoverParameters
from gpu_ctsm.driver.evolving_land import EvolvingCoverParameters,evolving_land_step
from test_fractional_land import STATE
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology

PARAMS=EvolvingCoverParameters(.05,SnowCoverParameters(.1,2.,100.))
START=EvolvingLandState(STATE,SnowCoverState(.4,.4,.125,100.),0.)
SW=jnp.array([50.,20.,30.]);EMISS=jnp.array([.96,.99,.97])


def advance(state=START,solar=1.):
    return evolving_land_step(GRID,state,HYDRAULICS,THERMAL,FORCING,INPUT,TRANSFER,
        physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
        PARAMS,solar*SW,EMISS,phase_change_model=None)


def test_evolving_cover_routes_separate_fluxes_and_synchronizes_history():
    out=jax.jit(advance)()
    assert out.valid
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-4
    np.testing.assert_allclose(out.land.ground.total.evaporation,
        jnp.sum(out.land.ground.local.evaporation*jnp.stack((out.fractions.bare_flux,out.fractions.snow_flux,out.fractions.pond))),
        atol=1e-14)
    np.testing.assert_allclose(out.state.cover.depth,
        out.state.land.snow.depth/out.state.cover.flux_fraction,atol=1e-12)
    assert out.state.previous_snow_drainage>=0.
    following=jax.jit(advance)(out.state)
    assert following.valid
    assert abs(following.water_residual)<1e-8 and abs(following.energy_residual)<1e-4


def test_adaptive_shared_column_carries_patch_water_and_accepted_plant_flux():
    from gpu_ctsm.biogeophys.root_profiles import PFTRootBoundary, RootDistribution
    from gpu_ctsm.driver.evolving_interval import evolving_interval_step, interval_proposal
    from gpu_ctsm.driver.fractional_land import FractionalCanopyPatches
    from gpu_ctsm.driver.land import land_enthalpy
    from gpu_ctsm.driver.vegetation_snow_record import plant_water_record_rates, plant_water_record_template
    from gpu_ctsm.state.hydrology import CanopyWater
    from gpu_ctsm.state.vegetation import PatchVegetationMemory

    weights = jnp.array([.7, .3])
    state = EvolvingLandState(INITIAL, SnowCoverState(0., 0., 0., 0.), 0.,
        auxiliary=PatchVegetationMemory(jnp.zeros((2, 1)), jnp.zeros(2),
            canopy_water=CanopyWater(jnp.zeros(2), jnp.zeros(2))))
    root = PFTRootBoundary(RootDistribution(jnp.array(.8), ROOTS, jnp.array(True)),
                           jnp.array(.8), None, None, jnp.array(True))

    def prepare(slot):
        lai = INPUT.exposed_lai * jnp.array([1., .5])[slot]
        return INPUT._replace(exposed_lai=lai), TRANSFER, None, root, INPUT.air_temperature, SW

    patches = FractionalCanopyPatches(weights, None, prepare,
        lambda slot, t, q, rb, stress: physiology(t, q, rb, stress))

    def trial(old, elapsed, dt):
        out = evolving_land_step(GRID, old, HYDRAULICS, THERMAL, FORCING, INPUT, TRANSFER,
            physiology, ROOTS, -150000., -500., dt, INTERCEPTION, AQUIFER,
            PARAMS, None, EMISS, phase_change_model=None, patches=patches)
        proposal = interval_proposal(out, FORCING, rates=plant_water_record_rates(out))
        return proposal._replace(valid=proposal.valid & (dt <= 450.))

    def run(initial, *, differentiate=True):
        return evolving_interval_step(trial, initial, 900.,
            lambda s: land_enthalpy(GRID, s.land, HYDRAULICS.porosity, THERMAL),
            maximum_timestep=900., max_attempts=12,
            rate_template=plant_water_record_template(initial), differentiate=differentiate)

    out = jax.jit(run)(state)
    assert out.valid and out.completed and out.accepted_steps == 2
    assert jnp.any(out.trace.used & ~out.trace.accepted)
    actual = out.state.auxiliary.canopy_water.liquid
    assert actual[0] > actual[1]
    np.testing.assert_allclose(out.state.land.canopy.liquid, weights @ actual, atol=1e-12)
    assert out.integrated_rates.transpiration > 0.
    np.testing.assert_allclose(out.integrated_rates.transpiration,
                               out.integrated_rates.root_extraction.sum(), atol=1e-12)
    patch_transpiration, patch_extraction = out.integrated_rates.patches
    np.testing.assert_allclose(out.integrated_rates.transpiration, weights @ patch_transpiration)
    np.testing.assert_allclose(out.integrated_rates.root_extraction, weights @ patch_extraction)
    forward = jax.jit(lambda s: run(s, differentiate=False))(state)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12),
                 out, forward)


def test_source_optical_and_thermal_budgets_preserve_the_same_physical_step():
    sw=jnp.array([50.,20.,50.]);cached=.2
    expected=(1.-cached)*sw[0]+cached*sw[1]
    def run(policy,expectation):
        return evolving_land_step(GRID,START,HYDRAULICS,THERMAL,FORCING,INPUT,TRANSFER,
            physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,PARAMS,sw,EMISS,
            phase_change_model=None,expected_ground_shortwave=expectation,
            ground_budget_policy=policy,cached_snow_fraction=cached)
    source=jax.jit(lambda:run('source',expected))()
    strict=jax.jit(lambda:run('strict',expected))()
    assert source.valid and not strict.valid
    assert abs(source.shortwave_residual)>1.
    assert abs(source.shortwave_budget.residual)<1e-12
    np.testing.assert_allclose(source.shortwave_budget.area_exchange,
        (source.fractions.snow_flux-cached)*(sw[1]-sw[0]),atol=1e-12)
    jax.tree.map(np.testing.assert_array_equal,source.state,strict.state)
    assert abs(source.energy_residual)<1e-4
    wrong=jax.jit(lambda:run('source',expected+1.))()
    assert not wrong.valid and abs(wrong.shortwave_budget.reconstruction_residual)> .9


def test_tiny_pond_transfer_and_source_history_first_snowfall():
    bare=EvolvingLandState(INITIAL._replace(surface=SurfaceWater(5e-9,4188.*5e-9*20.)),
        SnowCoverState(0.,0.,0.,0.),0.)
    out=jax.jit(advance)(bare)
    assert out.valid and out.tiny_transfer.surface.water==0.
    np.testing.assert_allclose(out.tiny_transfer.water,5e-9,atol=1e-20)
    assert out.fractions.pond==0.
    assert abs(out.energy_residual)<1e-4
    def snowfall():
        return evolving_land_step(GRID,EvolvingLandState(INITIAL,SnowCoverState(0.,0.,0.,0.),0.),
            HYDRAULICS,THERMAL,FORCING._replace(rain=0.,snow=.001,air_temperature=268.),
            INPUT._replace(air_temperature=268.,air_humidity=.001,incoming_longwave=240.,absorbed_shortwave=0.),
            TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,PARAMS,jnp.zeros(3),EMISS,
            phase_change_model='clapp_hornberger')
    fresh=jax.jit(snowfall)()
    assert fresh.valid
    assert fresh.fractions.snow_flux>0.
    # This snowfall is below dzmin(1): it shares the initially warm top soil
    # and melts completely, rather than creating an insulating thin layer.
    assert fresh.state.land.snow.water==0. and not fresh.state.unresolved_snow
    assert fresh.land.water.soil.snow_melt>0. and fresh.state.previous_snow_drainage>0.
    assert fresh.state.cover.integrated_snow==0.
    assert abs(fresh.energy_residual)<1e-4


def test_evolving_short_trajectory_gradient_and_batch():
    def trajectory(solar):
        def step(state,_):
            out=advance(state,solar)
            return out.state,out.valid
        final,valid=jax.lax.scan(step,START,jnp.arange(2))
        return final.land.soil.temperature[0],jnp.all(valid)
    f=jax.jit(trajectory)
    assert f(1.)[1]
    eps=1e-3
    np.testing.assert_allclose(jax.jit(jax.grad(lambda x:trajectory(x)[0]))(1.),
        (f(1.+eps)[0]-f(1.-eps)[0])/(2*eps),rtol=1e-4,atol=1e-8)
    batch=jax.tree.map(lambda x:jnp.stack((jnp.asarray(x),jnp.asarray(x))),START)
    out=jax.jit(advance)(batch)
    assert np.all(out.valid)
    assert out.land.surface_temperature.shape==(2,3)


def test_melt_out_clears_cover_for_following_step_and_layered_history():
    from gpu_ctsm.state.hydrology import SnowState,SnowLayers
    from gpu_ctsm.biogeophys.phase_change import enthalpy
    small=START._replace(land=START.land._replace(snow=SnowState(.02,enthalpy(270.,0.,.02),.0001)),
        cover=SnowCoverState(.4,.4,.00025,.2))
    out=jax.jit(advance)(small)
    assert out.valid
    assert out.state.land.snow.water==0.
    assert out.state.cover.flux_fraction==0. and out.state.cover.albedo_fraction==0.
    assert out.state.cover.integrated_snow==0.
    following=jax.jit(advance)(out.state)
    assert following.valid and following.fractions.snow_flux==0.
    assert abs(following.energy_residual)<1e-4
    water=jnp.array([4.,6.,0.])
    layered=START._replace(land=START.land._replace(
        snow=SnowLayers(water,enthalpy(jnp.array([268.,270.,273.15]),0.,water),jnp.array([.02,.03,0.]))))
    result=jax.jit(advance)(layered)
    assert result.valid and abs(result.water_residual)<1e-8
    np.testing.assert_allclose(result.state.cover.depth,
        result.state.land.snow.depth.sum()/result.state.cover.flux_fraction,atol=1e-12)


def test_new_pond_ice_without_diagnosed_snow_area_becomes_unresolved():
    from gpu_ctsm.biogeophys.phase_change import supercooled_liquid
    from gpu_ctsm.state.soil import SoilState
    t=jnp.array([268.,276.,278.,278.]);total=INITIAL.soil.liquid
    liquid=supercooled_liquid(t,total,.45,GRID.thickness,120.,4.)
    state=EvolvingLandState(INITIAL._replace(soil=SoilState(t,liquid,total-liquid),
        surface=SurfaceWater(2.,0.)),SnowCoverState(0.,0.,0.,0.),0.)
    out=jax.jit(lambda:evolving_land_step(GRID,state,HYDRAULICS,THERMAL,
        FORCING._replace(rain=0.,air_temperature=268.,ground_shortwave=0.),
        INPUT._replace(air_temperature=268.,air_humidity=.001,incoming_longwave=240.,absorbed_shortwave=0.),
        TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,INTERCEPTION,AQUIFER,
        PARAMS,jnp.zeros(3),EMISS,phase_change_model='clapp_hornberger',pond_freezing=True))()
    assert out.land.valid
    assert out.state.land.snow.water>0. and out.fractions.snow_flux==0.
    assert out.valid and out.state.unresolved_snow
    np.testing.assert_allclose(out.state.land.snow.enthalpy,
        -333700.*out.state.land.snow.water+2117.27*out.state.land.snow.water*(out.state.land.soil.temperature[0]-273.15),atol=1e-6)
    assert abs(out.water_residual)<1e-8 and abs(out.energy_residual)<1e-4
