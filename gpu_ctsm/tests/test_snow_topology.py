import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.snow_topology import SnowTopologyState,divide_snow_layers

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/snow_division_reference.json').read_text())


def state(case):return SnowTopologyState(**{k:jnp.asarray(v) for k,v in case['state'].items()})


def run(case,initial=None):
    return jax.jit(divide_snow_layers)(state(case) if initial is None else initial,
        jnp.array(case['bottom_maximum']),jnp.array(case['upper_maximum']),
        minimum_radius=case['minimum_radius'],lake_offset=case['lake_offset'])


@pytest.mark.parametrize('case',REFERENCE['cases'])
def test_compiled_source_snow_division(case):
    out=run(case)
    assert out.valid
    for name,value in case['expected'].items():
        np.testing.assert_allclose(getattr(out.state,name),value,rtol=5e-13,atol=1e-12)
    assert abs(out.water_residual)<1e-12
    assert abs(out.energy_residual)<1e-6
    np.testing.assert_allclose(out.aerosol_residual,0.,atol=1e-20)


def test_padding_batching_and_conditional_radius_gradient():
    case=REFERENCE['cases'][1];initial=state(case)
    padded=SnowTopologyState(*[jnp.where(initial.active,x,jnp.nan) for x in initial[:5]],
                            jnp.where(initial.active[:,None],initial.aerosol,jnp.nan),initial.active)
    out=run(case,padded)
    assert out.valid
    np.testing.assert_allclose(out.state.radius,run(case).state.radius,rtol=1e-13)
    def radius_response(r):return run(case,padded._replace(radius=r)).state.radius.sum()
    grad=jax.grad(radius_response)(padded.radius)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.all(grad[1:]==0.)
    # Above the clipping boundary, every split inherits the original radius.
    r=padded.radius.at[0].set(100.)
    analytic=jax.grad(radius_response)(r)[0]
    fd=(radius_response(r.at[0].add(1e-3))-radius_response(r.at[0].add(-1e-3)))/.002
    np.testing.assert_allclose(analytic,fd,rtol=1e-9)
    batch=jax.vmap(lambda s:run(case,s))(jax.tree.map(lambda x:jnp.stack((x,x)),padded))
    assert jnp.all(batch.valid)
    np.testing.assert_allclose(batch.state.aerosol[0],out.state.aerosol,rtol=1e-13)


def test_water_depth_aerosol_gradients_and_invalid_prefix():
    case=REFERENCE['cases'][4];initial=state(case)
    def response(depth):return run(case,initial._replace(depth=depth)).state.ice[1]
    grad=jax.grad(response)(initial.depth)
    assert jnp.all(jnp.isfinite(grad))
    eps=1e-6
    fd=(response(initial.depth.at[0].add(eps))-response(initial.depth.at[0].add(-eps)))/(2*eps)
    np.testing.assert_allclose(grad[0],fd,rtol=1e-7)
    assert not run(case,initial._replace(active=jnp.array([False,True,True,False,False]))).valid
    assert not run(case,initial._replace(aerosol=initial.aerosol.at[0,0].set(-1.))).valid
    empty=jax.tree.map(jnp.zeros_like,initial)
    out=run(case,empty)
    assert out.valid&~jnp.any(out.state.active)

COMBINATIONS=json.loads((Path(__file__).parents[1]/'fixtures/snow_combination_reference.json').read_text())['cases']
from gpu_ctsm.biogeophys.snow_topology import combine_thin_snow_layers


def combine(case,initial=None):
    return jax.jit(combine_thin_snow_layers)(state(case) if initial is None else initial,
        jnp.array(case['minimum_depth']),lake_offset=case['lake_offset'])


@pytest.mark.parametrize('case',COMBINATIONS)
def test_compiled_source_thin_snow_merges(case):
    out=combine(case)
    assert out.valid
    for name,value in case['expected'].items():
        np.testing.assert_allclose(getattr(out.state,name),value,rtol=5e-13,atol=1e-12)
    assert out.merges==sum(case['state']['active'])-sum(case['expected']['active'])
    assert abs(out.energy_residual)<1e-6
    np.testing.assert_allclose(out.aerosol_residual,0.,atol=1e-20)


def test_thin_merge_padding_gradient_and_mass_weighting():
    case=COMBINATIONS[1];initial=state(case)
    padded=SnowTopologyState(*[jnp.where(initial.active,x,jnp.nan) for x in initial[:5]],
        jnp.where(initial.active[:,None],initial.aerosol,jnp.nan),initial.active)
    out=combine(case,padded)
    assert out.valid
    def response(radius):return combine(case,padded._replace(radius=radius)).state.radius[0]
    derivative=jax.grad(response)(padded.radius)
    assert jnp.all(jnp.isfinite(derivative))
    mass=initial.liquid+initial.ice
    np.testing.assert_allclose(derivative[:2],mass[:2]/jnp.sum(mass[:2]),rtol=1e-13)
    assert jnp.all(derivative[2:]==0)
    batch=jax.vmap(lambda s:combine(case,s))(jax.tree.map(lambda x:jnp.stack((x,x)),padded))
    assert jnp.all(batch.valid)


def test_merge_divide_age_to_snicar_aerosol_gradient():
    from gpu_ctsm.io.snicar import read_snow_optics,read_snow_aging
    from gpu_ctsm.radiation.snow_radiation import snow_radiation,radiation_tables
    from gpu_ctsm.biogeophys.snow_grain import age_snow_grains,GrainFits,GrainParameters
    root=Path(__file__).parents[1]
    directory=root/'data/model_reference/snicardata'
    optical=directory/'snicar_optics_5bnd_c013122.nc';aging=directory/'snicar_drdt_bst_fit_60_c070416.nc'
    if not optical.exists() or not aging.exists():pytest.skip('fetch pinned SNICAR assets')
    tables=radiation_tables(read_snow_optics(optical,solar_spectrum='mid_latitude_winter',dust_optics='sahara'))
    data=read_snow_aging(aging);fits=GrainFits(*map(jnp.asarray,(data.tau,data.kappa,data.drdt0)))
    params=GrainParameters(**json.loads((root/'fixtures/snow_grain_reference.json').read_text())['parameters'])
    case=COMBINATIONS[1];initial=state(case);limits=REFERENCE['cases'][0]
    def prepare(scale):
        merged=combine_thin_snow_layers(initial._replace(aerosol=initial.aerosol*scale),
            jnp.array(case['minimum_depth']))
        divided=divide_snow_layers(merged.state,jnp.array(limits['bottom_maximum']),
            jnp.array(limits['upper_maximum']),minimum_radius=params.minimum)
        s=divided.state
        grains=age_snow_grains(s.radius,s.temperature,s.depth/.5,s.liquid,s.ice,jnp.zeros(5),
            s.active,.5,272.,.02,0.,260.,1800.,fits,params)
        concentration=jnp.where(s.active[:,None],s.aerosol/jnp.where(s.active,s.liquid+s.ice,1.)[:,None],0.)
        rt=snow_radiation(grains.radius,s.liquid,s.ice,concentration,s.active,jnp.sum(s.liquid+s.ice),
            jnp.array([[.17,.29],[.17,.29]]),.7,tables,minimum_radius=params.minimum,
            shape='hexagonal_plate',bc_internal=True,dust_internal=False)
        return merged,divided,grains,rt
    merged,divided,grains,rt=jax.jit(prepare)(1.)
    assert merged.valid&divided.valid&grains.valid&rt.valid
    assert merged.merges>0 and divided.splits>0
    np.testing.assert_allclose(jnp.sum(divided.state.aerosol,axis=0),jnp.sum(initial.aerosol,axis=0),atol=1e-20)
    response=lambda scale:jnp.sum(prepare(scale)[3].albedo)
    grad=jax.jit(jax.grad(response))(1.)
    f=jax.jit(response)
    fd=(f(1.0001)-f(.9999))/.0002
    assert jnp.isfinite(grad)&(grad<0)
    np.testing.assert_allclose(grad,fd,rtol=2e-5,atol=1e-9)
