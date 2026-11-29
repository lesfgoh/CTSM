"""Stored bare-soil humidity factor held through the fractional energy solve."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from gpu_ctsm.biogeophys.leaf import saturation_specific_humidity
from gpu_ctsm.biogeophys.phase_change import enthalpy
from gpu_ctsm.biogeophys.soil_domain import layer_count,hydrologic_grid,hydrologic_parameters
from gpu_ctsm.biogeophys.soil_water import matric_suction
from gpu_ctsm.driver.fractional_land import (FractionalSurfaceInputs,bare_soil_relative_humidity,
    bare_soil_specific_humidity,bare_soil_suction,fractional_land_step)
from gpu_ctsm.state.hydrology import SnowState,SurfaceWater
from test_water_cycle import GRID,HYDRAULICS,THERMAL,ROOTS,INITIAL,INTERCEPTION,AQUIFER
from test_land import INPUT,FORCING,TRANSFER,physiology

H=layer_count(GRID,None)
HG=hydrologic_grid(GRID,H)
HP=hydrologic_parameters(HYDRAULICS,GRID,H)
PSI=matric_suction(INITIAL.soil.liquid[...,:H],HG,HP)[...,0]
STORED_T=278.
VAPOR_GAS_CONSTANT=(6.02214e26*1.38065e-23)/18.016
SURFACES=FractionalSurfaceInputs(jnp.array([.4,.4,.2]),jnp.array([50.,20.,30.]),jnp.array([.96,.99,.97]))
STATE=INITIAL._replace(snow=SnowState(10.,enthalpy(268.,0.,10.),.05),surface=SurfaceWater(2.,4188.*2.),
    soil=INITIAL.soil._replace(temperature=jnp.array([278.,280.,282.,284.])))
NO_SNOW=STATE._replace(snow=SnowState(0.,0.,0.),surface=SurfaceWater(0.,0.))
NO_SNOW_SURFACES=FractionalSurfaceInputs(jnp.array([1.,0.,0.]),jnp.array([70.,0.,0.]),jnp.array([.96,.99,.97]))


def run(state,surfaces,air_humidity):
    return jax.jit(lambda: fractional_land_step(GRID,state,HYDRAULICS,THERMAL,
        FORCING._replace(ground_shortwave=jnp.sum(surfaces.fraction*surfaces.absorbed_shortwave)),
        INPUT._replace(air_humidity=air_humidity),TRANSFER,physiology,ROOTS,-150000.,-500.,1800.,
        INTERCEPTION,AQUIFER,surfaces,phase_change_model=None))()


def implied_soil_humidity(out):
    # ground_exchange: evaporation = density*conductance*(q_tile - q_canopy).
    evaporation=out.ground.local.evaporation[...,0]
    conductance=jnp.where(evaporation<0.,1.,INPUT.soil_evaporation_beta)/(
        TRANSFER.vapor_below+INPUT.litter_resistance)
    return out.canopy.energy.canopy_humidity+evaporation/(INPUT.air_density*conductance)


def gates(out):
    return (bool(out.valid)&bool(jnp.abs(out.energy_residual)<1e-4)
        &bool(jnp.abs(out.water.water_residual)<1e-8)
        &bool(jnp.max(jnp.abs(out.surface_residual))<1e-6))


def test_relative_humidity_uses_stored_top_soil_temperature():
    hr=bare_soil_relative_humidity(PSI,STORED_T)
    scale=VAPOR_GAS_CONSTANT/9.80616*1000.
    np.testing.assert_allclose(hr,jnp.exp(PSI/scale/STORED_T),rtol=1e-14)
    derivative=jax.grad(lambda t:bare_soil_relative_humidity(PSI,t))(STORED_T)
    np.testing.assert_allclose(derivative,hr*(-PSI/scale/STORED_T**2),rtol=1e-12)
    assert derivative>0.


def test_bare_soil_suction_liquid_only_matches_existing_formula():
    # No ice: SurfaceHumidityMod.F90:132-137 reduces to the prior liquid-only
    # matric_suction, so Darcy-independent liquid cases are unchanged.
    liquid=INITIAL.soil.liquid[...,:H]
    ice=jnp.zeros_like(liquid)
    np.testing.assert_array_equal(bare_soil_suction(liquid,ice,HG,HP),
        matric_suction(liquid,HG,HP)[...,0])


def test_bare_soil_suction_frozen_uses_ice_volume_at_ice_density():
    # Frozen top layer: liquid and ice masses enter as separate volume
    # fractions with denh2o=1000 and denice=917 kg/m3 (F90:132-137).
    liquid=INITIAL.soil.liquid[...,:H]
    ice=.1*liquid
    psi=bare_soil_suction(liquid,ice,HG,HP)
    fac=jnp.clip(((liquid/1000.+ice/917.)/HG.thickness)/HP.porosity,.01,1.)
    expected=jnp.maximum(-1e8,-HP.saturated_suction*fac**(-HP.exponent))[...,0]
    np.testing.assert_allclose(psi,expected,rtol=1e-14)
    liquid_only=bare_soil_suction(liquid,jnp.zeros_like(ice),HG,HP)
    assert jnp.all(psi>liquid_only)
    # Separate density matters: dividing ice by 1000 would understate volume.
    ice_as_liquid=jnp.clip(((liquid/1000.+ice/1000.)/HG.thickness)/HP.porosity,.01,1.)
    psi_ice_as_liquid=jnp.maximum(-1e8,-HP.saturated_suction
        *ice_as_liquid**(-HP.exponent))[...,0]
    assert jnp.all(psi>psi_ice_as_liquid)


def test_bare_soil_humidity_branches_and_trial_derivatives():
    trial=279.5;air=.012
    hr=bare_soil_relative_humidity(PSI,STORED_T)
    qsat,qsat_derivative=jax.jvp(
        lambda t:saturation_specific_humidity(t,INPUT.pressure)[0],
        (jnp.asarray(trial),),(jnp.ones(()),))
    value,derivative=jax.jvp(lambda t:bare_soil_specific_humidity(hr,
        saturation_specific_humidity(t,INPUT.pressure)[0],air,False),
        (jnp.asarray(trial),),(jnp.ones(()),))
    # qsat-replacement inactive (F90:187-191): qg_soil=hr*qsat and dqgdT=hr*qsatdT.
    np.testing.assert_allclose(value,hr*qsat)
    np.testing.assert_allclose(derivative,hr*qsat_derivative)
    # A trial-dependent hr would add the hr'(trial)*qsat term that CTSM omits.
    _,trial_dependent=jax.jvp(lambda t:bare_soil_relative_humidity(PSI,t)
        *saturation_specific_humidity(t,INPUT.pressure)[0],
        (jnp.asarray(trial),),(jnp.ones(()),))
    assert trial_dependent>derivative
    # qsat-replacement active (F90:187-190): qsatg=forc_q and qsatgdT_soil=0.
    value_held,derivative_held=jax.jvp(lambda t:bare_soil_specific_humidity(hr,
        saturation_specific_humidity(t,INPUT.pressure)[0],air,True),
        (jnp.asarray(trial),),(jnp.ones(()),))
    np.testing.assert_allclose(value_held,hr*air)
    np.testing.assert_allclose(derivative_held,0.)


def test_step_holds_stored_relative_humidity_in_both_qsat_branches():
    hr=bare_soil_relative_humidity(PSI,STORED_T)
    stored_qsat,_=saturation_specific_humidity(jnp.asarray(STORED_T),INPUT.pressure)
    assert stored_qsat<INPUT.air_humidity
    replacement=float((hr*stored_qsat+stored_qsat)/2.)
    for air,held in ((INPUT.air_humidity,False),(replacement,True)):
        out=run(STATE,SURFACES,air)
        assert gates(out)
        implied=implied_soil_humidity(out)
        qsat,_=saturation_specific_humidity(out.surface_temperature[...,0],INPUT.pressure)
        expected=hr*jnp.where(held,air,qsat)
        trial_hr=bare_soil_relative_humidity(PSI,out.surface_temperature[...,0])
        unfrozen=trial_hr*jnp.where(held,air,qsat)
        np.testing.assert_allclose(implied,expected,rtol=0.,atol=1e-14)
        assert abs(float(implied-unfrozen))>1e-9


def test_step_holds_stored_relative_humidity_covered_and_bare_ground():
    hr=bare_soil_relative_humidity(PSI,STORED_T)
    for state,surfaces in ((STATE,SURFACES),(NO_SNOW,NO_SNOW_SURFACES)):
        out=run(state,surfaces,INPUT.air_humidity)
        assert gates(out)
        implied=implied_soil_humidity(out)
        qsat,_=saturation_specific_humidity(out.surface_temperature[...,0],INPUT.pressure)
        np.testing.assert_allclose(implied,hr*qsat,rtol=0.,atol=1e-14)
        trial_hr=bare_soil_relative_humidity(PSI,out.surface_temperature[...,0])
        assert abs(float(implied-trial_hr*qsat))>1e-9


def test_snow_cover_switches_snow_trial_derivative():
    hr=bare_soil_relative_humidity(PSI,STORED_T)
    temperatures=jnp.array([280.,269.,275.])
    def ground_humidity(fractions):
        def value(t):
            q=jnp.stack((hr*saturation_specific_humidity(t[0],INPUT.pressure)[0],
                saturation_specific_humidity(t[1],INPUT.pressure)[0],
                saturation_specific_humidity(t[2],INPUT.pressure)[0]))
            return jnp.sum(fractions*q)
        return value
    covered=jax.jacrev(ground_humidity(jnp.array([.5,.3,.2])))(temperatures)
    bare=jax.jacrev(ground_humidity(jnp.array([.8,0.,.2])))(temperatures)
    _,derivative_snow=jax.jvp(
        lambda t:saturation_specific_humidity(t,INPUT.pressure)[0],
        (temperatures[1],),(jnp.ones(()),))
    # snl<0 carries frac_sno*qsatdT_snow (F90:193-198); snl=0 has no snow term.
    np.testing.assert_allclose(covered[1],.3*derivative_snow)
    np.testing.assert_allclose(bare[1],0.)
    assert covered[1]>0.
