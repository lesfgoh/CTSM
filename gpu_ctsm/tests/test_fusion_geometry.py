import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.fusion_geometry import fuse_geometry
from gpu_ctsm.biogeochem.allometry import HeightParameters,LeafParameters,height_allometry
from gpu_ctsm.biogeochem.woody_allometry import WoodyParameters,woody_allometry
from gpu_ctsm.biogeophys.vegetation_geometry import CrownParameters,crown_area

HP=HeightParameters(2.,.6,1.,50.)
LP=LeafParameters(.1,1.8,.2,.6,2.,.02,50.)
CP=CrownParameters(.2,.4,.2,.5,.1)
WP=WoodyParameters(.07,.98,.5,.93,.7,.3,10.,.1)


def run(d1=5.,d2=8.,mass=0.,*,leaf_mode=2,woody=False,damage=0.,active=True):
    return fuse_geometry(d1,2.,d2,3.,HP,LP,CP,WP,.3,damage,mass,.8,1.,1.,
        woody=woody,height_mode=3,leaf_mode=leaf_mode,wood_mode=2,active=active)


@pytest.mark.parametrize('mode',range(1,6))
def test_default_fusion_conserves_number_and_undamaged_crown_area(mode):
    result=jax.jit(lambda d:run(d1=d,leaf_mode=mode))(5.)
    assert result.valid and not result.used_cap_fallback
    assert result.number==5.
    h=height_allometry(result.diameter,HP,mode=3)
    area=crown_area(result.diameter,h,LP,CP,.3,0.,leaf_mode=mode).value*5.
    np.testing.assert_allclose(area,result.original_crown_area,rtol=2e-12)
    np.testing.assert_allclose(result.crown_area,area,rtol=2e-12)
    # These nonlinear allometries must not silently become mean diameter.
    assert abs(float(result.diameter)-6.8)>.01
    derivative=jax.jit(jax.grad(lambda d:run(d1=d,leaf_mode=mode).diameter))(5.)
    delta=1e-4
    expected=(run(d1=5.+delta,leaf_mode=mode).diameter-run(d1=5.-delta,leaf_mode=mode).diameter)/(2*delta)
    np.testing.assert_allclose(derivative,expected,rtol=1e-7)


@pytest.mark.parametrize('mode',[1,3,4,5])
def test_capped_nonwoody_fusion_uses_mean_dbh_and_recomputes_area(mode):
    result=jax.jit(lambda d:run(d1=d,d2=80.,leaf_mode=mode))(60.)
    assert result.valid and result.used_cap_fallback
    np.testing.assert_allclose(result.diameter,72.)
    np.testing.assert_allclose(result.crown_area,result.original_crown_area,rtol=2e-12)


def test_capped_woody_fusion_corrects_mean_dbh_against_fused_structural_pool():
    curve=lambda d:woody_allometry(d,HP,LP,WP,.8,0.,1.,height_mode=3,
        leaf_mode=3,wood_mode=2).structural.value
    mass=curve(90.)
    result=jax.jit(lambda mass:run(d1=60.,d2=80.,mass=mass,leaf_mode=3,woody=True))(mass)
    assert result.valid and result.used_cap_fallback
    np.testing.assert_allclose(result.diameter,90.,rtol=3e-9)
    np.testing.assert_allclose(curve(result.diameter),mass,atol=1e-9)


def test_source_damage_inverse_mutation_is_retained_in_fusion_receipt():
    out=run(leaf_mode=2,damage=.25)
    assert out.valid
    np.testing.assert_allclose(out.crown_area,out.original_crown_area/.75,rtol=1e-14)


def test_inactive_pair_and_bad_counts_do_not_claim_valid_physical_fusion():
    out=run(d1=jnp.nan,d2=jnp.nan,active=False)
    assert out.valid and out.number==0. and out.diameter==0.
    out=fuse_geometry(5.,-2.,8.,3.,HP,LP,CP,WP,.3,0.,0.,.8,1.,1.,
        woody=False,height_mode=3,leaf_mode=2,wood_mode=2)
    assert not out.valid
