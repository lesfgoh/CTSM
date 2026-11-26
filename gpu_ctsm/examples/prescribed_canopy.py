"""One prescribed patch: profiles -> cohort mapping -> leaf/patch fluxes.

Run from the CTSM root:
PYTHONPATH=gpu_ctsm/src python gpu_ctsm/examples/prescribed_canopy.py
All values are synthetic examples, not inferred historical initialization.
"""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

from gpu_ctsm.biogeophys.canopy_profiles import (
    absorbed_par_to_leaf, canopy_profiles, map_canopy_layers)
from gpu_ctsm.biogeophys.leaf import velocity_to_molar_conductance
from gpu_ctsm.biogeophys.photosynthesis import LeafInputs
from gpu_ctsm.biogeophys.rates import RateParameters, canopy_gas_parameters
from gpu_ctsm.driver.prescribed_canopy import solve_prescribed_canopy


def evaluate(vcmax25top):
    # One canopy stratum, one PFT, two leaf layers; two cohorts share rates.
    total_lai = jnp.array([[[.5,1.]]])
    params = RateParameters(65330.,43540.,149250.,152040.,485.,495.,10000.,8.,4.1)
    profiles = canopy_profiles(
        total_lai,0.,vcmax25top,83.5,1e6,1.5,.00963,2.43,
        298.15,1.,.8,params,2.525e-6)
    canopy_ids, pft_ids = jnp.array([0,0]), jnp.array([0,0])
    def gather(value):
        return map_canopy_layers(value,canopy_ids,pft_ids)
    mapped = gather(profiles.respiration)
    rates = [gather(x).values[...,None] for x in profiles.rates]
    vc,jm,kp,gs0,gs1,gs2 = rates
    # Prescribed sunlit/shaded area and absorbed PAR, both per crown footprint.
    # Multiplying each by the same canopy footprint gives ConvertPar inputs.
    area = jnp.array([[[.3,.2],[.4,.6]],[[.3,.2],[.4,.6]]])
    absorbed_par = jnp.array([[[40.,5.],[25.,4.]],[[40.,5.],[25.,4.]]])
    pressure, temperature, rb = 101325.,298.15,50.
    gas = canopy_gas_parameters(pressure,21000.,temperature)
    inputs = LeafInputs(
        absorbed_par_to_leaf(area,absorbed_par),vc,jm,mapped.values[...,None],
        .1,gs0,gs1,velocity_to_molar_conductance(pressure,temperature)/rb,
        pressure,40.,21000.,1000.,temperature,gas.co2_compensation,
        gas.kc,gas.ko,kp,gs2)
    return solve_prescribed_canopy(
        inputs,jnp.array([[.6,.4],[.6,.4]]),area,
        gather(total_lai).values,mapped.values,
        jnp.array([.4,.3]),jnp.array([.02,.03]),rb,pressure,temperature,
        mapping_valid=mapped.valid)


if __name__ == '__main__':
    output = jax.jit(evaluate)(50.)
    if not bool(output.converged):
        raise RuntimeError('Active canopy calculation failed')
    gradient = jax.jit(jax.grad(lambda vc: evaluate(vc).patch.leaf_gpp))(50.)
    print(f'Leaf GPP: {float(output.patch.leaf_gpp):.8g} kg C/m2 ground/s')
    print(f'Stomatal resistance: {float(output.patch.stomatal_resistance):.8g} s/m')
    print(f'd(GPP)/d(vcmax25top): {float(gradient):.8g}')
