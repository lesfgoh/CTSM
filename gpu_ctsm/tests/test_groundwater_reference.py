import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.groundwater import water_table_equilibrium,perched_water_table
from gpu_ctsm.biogeophys.soil_hydraulics import SoilHydraulics
from gpu_ctsm.biogeophys.soil_water import richards_step,water_fluxes
from gpu_ctsm.state.soil import SoilState
from test_soil_column import GRID,PARAMS

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/subsurface_reference.json').read_text())
PARAMETERS=SoilHydraulics(jnp.array([.45,.4,.35,.5]),jnp.full(4,.002),jnp.array([120.,100.,200.,90.]),jnp.array([4.,5.,3.,4.]))


@pytest.mark.parametrize('index,depth',list(enumerate([0.,.025,.2,.75,1.,3.])))
def test_source_integrated_equilibrium_and_extra_gap(index,depth):
    out=jax.jit(water_table_equilibrium)(GRID,PARAMETERS,depth)
    assert out.valid
    ref=np.array(REFERENCE['equilibrium'][index])
    np.testing.assert_allclose(out.volume,ref[:4],rtol=2e-13,atol=1e-14)
    np.testing.assert_allclose(out.matric_potential,ref[4:8],rtol=2e-13,atol=1e-11)
    if depth>GRID.interfaces[-1]:
        np.testing.assert_allclose([out.gap_volume,out.gap_potential],ref[8:],rtol=2e-13)
    grad=jax.grad(lambda d:jnp.sum(water_table_equilibrium(GRID,PARAMETERS,d).volume))(.7)
    eps=1e-6
    f=lambda d:jnp.sum(water_table_equilibrium(GRID,PARAMETERS,d).volume)
    np.testing.assert_allclose(grad,(f(.7+eps)-f(.7-eps))/(2*eps),rtol=1e-6,atol=1e-10)


@pytest.mark.parametrize('case',range(4))
def test_source_perched_water_frost_and_table_above_frost(case):
    temps=[[280.]*4,[280.,280.,268.,268.],[280.,280.,268.,268.],[268.,268.,280.,280.]]
    t=jnp.array(temps[case]);sat=jnp.array([.3,.88,1.,1.])
    liquid=jnp.where(t>273.15,sat*.45*GRID.thickness*1000.,0.)
    ice=jnp.where(t<=273.15,sat*.45*GRID.thickness*917.,0.)
    state=SoilState(t,liquid,ice)
    table=.1 if case==2 else 3.
    out=jax.jit(perched_water_table)(GRID,state,PARAMS.porosity,table)
    assert out.valid
    np.testing.assert_allclose([out.frost_depth,out.perched_depth],REFERENCE['perched'][case],atol=1e-13)
    assert bool(out.has_perched)==(case==1)
    if case==1:
        loss=lambda amount:perched_water_table(GRID,state._replace(liquid=state.liquid.at[1].add(amount)),PARAMS.porosity,table).perched_depth
        grad=jax.grad(loss)(0.);eps=1e-4
        np.testing.assert_allclose(grad,(loss(eps)-loss(-eps))/(2*eps),rtol=1e-6)


def test_equilibrium_flux_root_conservation_and_boundary_consistency():
    for depth in (.025,.75,3.):
        eq=water_table_equilibrium(GRID,PARAMETERS,depth)
        water=eq.volume*1000.*GRID.thickness
        out=richards_step(GRID,water,PARAMETERS,0.,0.,jnp.zeros(4),1800.,bottom='impermeable',equilibrium_water_table=depth)
        assert out.valid
        np.testing.assert_allclose(out.liquid,water,atol=1e-10)
        np.testing.assert_allclose(out.interface_flux,0.,atol=1e-16)
    water=water_table_equilibrium(GRID,PARAMETERS,3.).volume*1000.*GRID.thickness
    q=water_fluxes(water,GRID,PARAMETERS,0.,bottom='aquifer',water_table_depth=3.,equilibrium_water_table=3.)
    np.testing.assert_allclose(q,0.,atol=1e-16)
    failed=richards_step(GRID,water,PARAMETERS,0.,0.,jnp.zeros(4),1800.,bottom='aquifer',water_table_depth=3.,equilibrium_water_table=2.)
    assert not failed.valid
    assert not water_table_equilibrium(GRID,PARAMETERS._replace(exponent=jnp.ones(4)),3.).valid
    # Fully saturated forcing must fail rather than discard storage overflow.
    full=PARAMETERS.porosity*GRID.thickness*1000.
    assert not richards_step(GRID,full,PARAMETERS,.01,0.,jnp.zeros(4),1800.,bottom='impermeable',equilibrium_water_table=0.).valid


def test_perched_undefined_source_case_and_batched_diagnostics():
    t=jnp.array([280.,280.,268.,268.]);sat=jnp.ones(4)
    full=SoilState(t,jnp.where(t>273.15,sat*.45*GRID.thickness*1000.,0.),jnp.where(t<=273.15,sat*.45*GRID.thickness*917.,0.))
    assert not perched_water_table(GRID,full,PARAMS.porosity,3.).valid
    eq=jax.jit(water_table_equilibrium)(GRID,PARAMETERS,jnp.array([.1,3.]))
    assert np.all(eq.valid) and eq.volume.shape==(2,4)
