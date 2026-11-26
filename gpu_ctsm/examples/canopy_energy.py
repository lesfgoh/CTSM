"""Coupled synthetic radiation/physiology/energy evaluation at fixed transfer.

PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/canopy_energy.py

Surface-layer coefficients, emissivity, longwave, soil state and partitioned
shortwave are explicit examples, not recovered BCI run settings.
"""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp

from gpu_ctsm.biogeophys.aerodynamics import AerodynamicParameters, canopy_transfer, litter_resistance
from gpu_ctsm.biogeophys.canopy_energy import CanopyEnergyInputs
from gpu_ctsm.biogeophys.canopy_profiles import canopy_profiles, map_canopy_layers
from gpu_ctsm.biogeophys.leaf import saturation_specific_humidity, velocity_to_molar_conductance
from gpu_ctsm.biogeophys.photosynthesis import LeafInputs
from gpu_ctsm.biogeophys.rates import RateParameters, canopy_gas_parameters
from gpu_ctsm.driver.canopy_energy import solve_energy_canopy
from gpu_ctsm.driver.surface_canopy import solve_surface_canopy
from gpu_ctsm.biogeophys.surface_layer import roughness_zeng_wang
from gpu_ctsm.driver.prescribed_canopy import solve_prescribed_canopy
from gpu_ctsm.radiation import NormanInputs, apply_shortwave, norman_radiation


def evaluate(vcmax25top=50.,solar_scale=1.,liquid_water=.05,initial_temperature=298.15,*,night=False,surface_layer=False,leaf_tolerance=1e-6,forcing=None,ground_temperature=None,ground_humidity=None,height_reference='host_offset',soil_stress=.8,timestep=1800.,maintenance_factor=1.,return_problem=False,**solver_options):
    coszen=(-.2 if night else .7) if forcing is None else forcing.coszen
    geometry=NormanInputs(
        jnp.array([[[.5,.6,.4]]]),jnp.array([[[.1,.1,.1]]]),jnp.ones((1,1,3)),jnp.array([[3]]),
        jnp.array([[.1,.4]]),jnp.array([[.15,.3]]),jnp.array([[.05,.3]]),jnp.array([[.01,.2]]),
        jnp.array([.1]),jnp.array([.8]),jnp.array([.12,.24]),jnp.array([.1,.2]),0.,coszen)
    radiation=norman_radiation(geometry)
    direct=jnp.zeros(2) if night else solar_scale*jnp.array([250.,200.])
    diffuse=jnp.zeros(2) if night else solar_scale*jnp.array([80.,100.])
    if forcing is not None:
        direct,diffuse=forcing.direct_shortwave,forcing.diffuse_shortwave
    shortwave=apply_shortwave(geometry,radiation,direct,diffuse)
    lai,sai=jnp.sum(geometry.exposed_lai),jnp.sum(geometry.exposed_sai)
    ground_t=297.15 if night else 299.15
    air_t=295.15 if night else 298.15
    pressure=101325.
    air_q=.014 if night else .012
    qground=.018
    lw=360. if night else 400.
    density=1.18
    co2,oxygen=40.,21000.
    wind,observation_height=3.,30.
    potential_t=air_t
    if forcing is not None:
        if ground_temperature is None or ground_humidity is None:
            raise ValueError('site forcing requires explicit prescribed ground T and q')
        ground_t,qground=ground_temperature,ground_humidity
        air_t,air_q,pressure=forcing.temperature,forcing.specific_humidity,forcing.pressure
        lw,density=forcing.longwave,forcing.density
        co2,oxygen=forcing.co2_partial_pressure,forcing.oxygen_partial_pressure
        wind,observation_height=forcing.wind,forcing.height
        potential_t=forcing.potential_temperature
    surface=roughness_zeng_wang(lai,sai,13.,2.,.01,observation_height,observation_height,
        observation_height,height_reference=height_reference)
    if forcing is not None:
        air_t=air_t+.0098*surface.heat_height  # host thm correction
    transfer=canopy_transfer(3.,.3,.1,.12,.04,lai,sai,20.,.01,air_t,ground_t,
                             AerodynamicParameters(.01,13.,.45,.004))
    # Same power and cap as the host wet-fraction diagnostic; parameters explicit.
    # Use a safe base at zero water so an unused fractional power has finite AD.
    positive=liquid_water>0.
    wet=jnp.where(positive,jnp.minimum((jnp.where(positive,liquid_water,1.)/((lai+sai)*.1))**.666666666666,1.),0.)
    energy_inputs=CanopyEnergyInputs(
        air_t,air_q,ground_t,qground,pressure,density,
        jnp.sum(shortwave.canopy_absorbed),lw,.85,.96,
        lai,sai,wet,soil_stress,liquid_water,0.,timestep,
        litter_resistance(transfer.leaf_air_speed,0.,.2,.05),.6,100.)
    params=RateParameters(65330.,43540.,149250.,152040.,485.,495.,10000.,8.,4.1)
    ids=jnp.array([0,0])
    def gather(table):
        return map_canopy_layers(table,ids,ids).values
    def gather_sunshade(table):
        return jnp.stack([gather(table[...,i]) for i in range(2)],axis=-1)
    par=gather_sunshade(shortwave.leaf_par)
    leaf_area=gather_sunshade(shortwave.leaf_area)
    fraction=gather(radiation.sunlit_fraction)
    def physiology(t,q,rb,stress=soil_stress):
        profiles=canopy_profiles(geometry.exposed_lai,0.,vcmax25top,83.5,1e6,1.5,.00963,2.43,
                                t,1.,stress,params,2.525e-6)
        vc,jm,kp,g0,g1,g2=[gather(x)[...,None] for x in profiles.rates]
        gas=canopy_gas_parameters(pressure,oxygen,t)
        _,es=saturation_specific_humidity(t,pressure)
        inputs=LeafInputs(par,vc,jm,gather(profiles.respiration)[...,None],.1,g0,g1,
            velocity_to_molar_conductance(pressure,t)/rb,pressure,co2,oxygen,
            pressure*q/.622,t,gas.co2_compensation,gas.kc,gas.ko,kp,g2,es)
        out=solve_prescribed_canopy(inputs,fraction,leaf_area,gather(geometry.exposed_lai),
            gather(profiles.respiration),jnp.array([.6,.4]),jnp.array([.02,.03]),rb,pressure,t,
            maintenance_factor=maintenance_factor,tolerance_pa=leaf_tolerance)
        return out._replace(converged=out.converged & shortwave.valid & (True if forcing is None else forcing.valid))
    if return_problem:
        return energy_inputs,transfer,physiology,shortwave
    if surface_layer:
        return solve_surface_canopy(energy_inputs,surface,wind,potential_t,.04,20.,.01,
            AerodynamicParameters(.01,13.,.45,.004),physiology,initial_temperature,
            litter_lai=.2,litter_thickness=.05,**solver_options)
    return solve_energy_canopy(energy_inputs,transfer,physiology,initial_temperature,**solver_options)


if __name__=='__main__':
    day=jax.jit(evaluate)()
    if not bool(day.valid):
        raise RuntimeError('Daytime energy/physiology solve failed')
    night=jax.jit(lambda water,t:evaluate(liquid_water=water,initial_temperature=t,night=True))(
        day.energy.water.liquid,day.energy.temperature)
    if not bool(night.valid):
        raise RuntimeError('Nighttime energy/physiology solve failed')
    gradient=jax.jit(jax.grad(lambda vc:evaluate(vcmax25top=vc).canopy.patch.leaf_gpp))(50.)
    for label,out in [('day',day),('night',night)]:
        print(f'{label}: Tveg={float(out.energy.temperature):.5f} K, '
              f'energy residual={float(out.energy.exchange.energy_residual):.3g} W/m2, '
              f'GPP={float(out.canopy.patch.leaf_gpp):.8g} kg C/m2/s')
    print(f'd(day GPP)/d(vcmax25top)={float(gradient):.8g}')
