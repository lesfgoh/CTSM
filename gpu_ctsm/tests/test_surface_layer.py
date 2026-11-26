import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeophys.surface_layer import (
    SurfaceGeometry,initialize_monin,roughness_zeng_wang,stability_target,surface_profiles)

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/surface_reference.json').read_text())
GEOMETRY=SurfaceGeometry(0.,1.5,.7,.4,30.,35.,40.,True)


@pytest.mark.parametrize('case',REFERENCE['profiles'],ids=lambda c:str(c['zeta']))
def test_compiled_ctsm_profiles_and_feedback(case):
    profile=jax.jit(surface_profiles)(GEOMETRY,3.,case['zeta'])
    assert profile.valid
    target=stability_target(GEOMETRY,profile,3.,298.15,300. if case['zeta']<0 else 295.,
                            .012,.016 if case['zeta']<0 else .010,298.15)
    assert target.valid
    np.testing.assert_allclose(jnp.array([*profile[:3],target.zeta,target.effective_wind]),case['expected'],rtol=1e-13)
    eps=1e-5
    grad=jax.grad(lambda z:surface_profiles(GEOMETRY,3.,z).friction_velocity)(case['zeta'])
    fd=(surface_profiles(GEOMETRY,3.,case['zeta']+eps).friction_velocity-surface_profiles(GEOMETRY,3.,case['zeta']-eps).friction_velocity)/(2*eps)
    np.testing.assert_allclose(grad,fd,rtol=1e-7)


def test_compiled_initialization_and_roughness():
    for difference,expected in zip((-2.,2.),REFERENCE['initialization']):
        out=initialize_monin(3.,300.,difference,30.,1.5)
        assert out.valid
        np.testing.assert_allclose([out.effective_wind,out.obukhov_length],expected,rtol=1e-13)
    for i,expected in enumerate(REFERENCE['roughness']):
        out=roughness_zeng_wang(i*.6,0.,13.,2.,.01,30.,30.,30.,height_reference='host_offset')
        assert out.valid
        np.testing.assert_allclose([out.displacement,out.momentum_roughness],expected,rtol=1e-13)
        np.testing.assert_allclose(out.wind_height,30.+out.displacement+out.momentum_roughness)


def test_neutral_profiles_and_geometry_failures():
    neutral=surface_profiles(GEOMETRY,3.,0.)
    np.testing.assert_allclose(neutral.friction_velocity,.4*3./np.log(30./1.5))
    assert np.isfinite(jax.grad(lambda z:surface_profiles(GEOMETRY,3.,z).heat_coefficient)(0.))
    bad=GEOMETRY._replace(wind_height=1.)
    assert not surface_profiles(bad,3.,.1).valid
    out=roughness_zeng_wang(1.5,.3,13.,2.,.01,5.,5.,5.,height_reference='above_ground')
    assert not out.valid
    with pytest.raises(ValueError,match='height_reference'):
        roughness_zeng_wang(1.5,.3,13.,2.,.01,30.,30.,30.,height_reference='guess')
