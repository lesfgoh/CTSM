"""Synthetic Norman radiation and differentiable patch leaf flux example.

Run from the checkout root:
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/radiation_canopy.py

Direct/diffuse VIS/NIR forcing, optics and structure are explicit example
inputs. This does not derive them from the BCI site's broadband forcing.
"""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

from gpu_ctsm.biogeophys.canopy_profiles import canopy_profiles, map_canopy_layers
from gpu_ctsm.biogeophys.leaf import velocity_to_molar_conductance
from gpu_ctsm.biogeophys.photosynthesis import LeafInputs
from gpu_ctsm.biogeophys.rates import RateParameters, canopy_gas_parameters
from gpu_ctsm.driver.radiation_canopy import solve_norman_canopy
from gpu_ctsm.radiation import NormanInputs


def geometry(lai_scale=1., coszen=.7):
    return NormanInputs(
        exposed_lai=jnp.array([[[.5,.6,.4]]])*lai_scale,
        exposed_sai=jnp.array([[[.1,.1,.1]]]),
        canopy_area=jnp.ones((1,1,3)),nrad=jnp.array([[3]]),
        leaf_reflectance=jnp.array([[.1,.4]]),stem_reflectance=jnp.array([[.15,.3]]),
        leaf_transmittance=jnp.array([[.05,.3]]),stem_transmittance=jnp.array([[.01,.2]]),
        orientation=jnp.array([.1]),clumping=jnp.array([.8]),
        ground_albedo_direct=jnp.array([.12,.24]),ground_albedo_diffuse=jnp.array([.1,.2]),
        canopy_snow=jnp.array(0.),coszen=jnp.asarray(coszen))


def evaluate(vcmax25top=50., lai_scale=1., coszen=.7, **options):
    rad = geometry(lai_scale,coszen)
    params = RateParameters(65330.,43540.,149250.,152040.,485.,495.,10000.,8.,4.1)
    profiles = canopy_profiles(rad.exposed_lai,0.,vcmax25top,83.5,1e6,1.5,.00963,2.43,
                               298.15,1.,.8,params,2.525e-6)
    canopy_ids,pft_ids = jnp.array([0,0]),jnp.array([0,0])
    def gather(table):
        return map_canopy_layers(table,canopy_ids,pft_ids).values
    r = [gather(x)[...,None] for x in profiles.rates]
    vc,jm,kp,g0,g1,g2 = r
    pressure,temperature,rb = 101325.,298.15,50.
    gas = canopy_gas_parameters(pressure,21000.,temperature)
    inputs = LeafInputs(0.,vc,jm,gather(profiles.respiration)[...,None],.1,g0,g1,
                        velocity_to_molar_conductance(pressure,temperature)/rb,
                        pressure,40.,21000.,1000.,temperature,gas.co2_compensation,
                        gas.kc,gas.ko,kp,g2)
    direct = jnp.where(coszen>0.,jnp.array([250.,200.]),0.)
    diffuse = jnp.where(coszen>0.,jnp.array([80.,100.]),0.)
    return solve_norman_canopy(rad,direct,diffuse,inputs,canopy_ids,pft_ids,
        gather(profiles.respiration),jnp.array([.6,.4]),jnp.array([.02,.03]),
        rb,pressure,temperature,**options)


if __name__=='__main__':
    output = jax.jit(evaluate)()
    if not bool(output.valid):
        raise RuntimeError('Radiation/canopy evaluation failed')
    gradient = jax.jit(jax.grad(lambda lai: evaluate(lai_scale=lai).canopy.patch.leaf_gpp))(1.)
    print(f'Leaf GPP: {float(output.canopy.patch.leaf_gpp):.8g} kg C/m2 ground/s')
    print(f'd(GPP)/d(LAI scale): {float(gradient):.8g}')
    print('Raw normalized radiation budget error:',output.radiation.raw_budget_error)
    print('Corrected shortwave budget error (W/m2):',output.shortwave.budget_error)
