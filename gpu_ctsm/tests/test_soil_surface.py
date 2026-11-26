import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from gpu_ctsm.biogeophys.soil_surface import ground_exchange
from test_canopy_energy import configuration,CASES,solve


def test_canopy_ground_network_conservation():
    inputs,transfer=configuration(CASES[0])
    canopy=solve(inputs,transfer)
    ground=ground_exchange(inputs.ground_temperature,inputs.ground_humidity,canopy.temperature,
        canopy.exchange.mixed_air_temperature,canopy.canopy_humidity,transfer,75.,inputs.incoming_longwave,
        inputs.air_density,inputs.canopy_emissivity,inputs.ground_emissivity,
        litter_resistance=inputs.litter_resistance,soil_beta=inputs.soil_evaporation_beta)
    assert ground.valid
    atmosphere_h=inputs.air_density*1004.64/transfer.heat_above*(canopy.exchange.mixed_air_temperature-inputs.air_temperature)
    atmosphere_e=inputs.air_density/transfer.vapor_above*(canopy.canopy_humidity-inputs.air_humidity)
    np.testing.assert_allclose(canopy.exchange.sensible_heat+ground.sensible_heat,atmosphere_h,atol=1e-9)
    np.testing.assert_allclose(canopy.exchange.evaporation+ground.evaporation,atmosphere_e,atol=1e-12)
    net=inputs.absorbed_shortwave+75.+canopy.exchange.net_longwave+ground.net_longwave
    np.testing.assert_allclose(net-atmosphere_h-2.501e6*atmosphere_e,ground.soil_heat,atol=1e-5)
