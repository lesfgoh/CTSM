import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.state.litter import FragmentingLitter
from gpu_ctsm.driver.soil_bgc_flux import soil_litter_boundary
from gpu_ctsm.biogeochem.litter import litter_total

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/soil_litter_reference.json').read_text())


def inputs(c):
    p=FragmentingLitter(*(jnp.array([patch[name] for patch in c['fragmented']]) for name in FragmentingLitter._fields))
    return (p,jnp.array(c['patch_fraction']),jnp.array(c['decomp_thickness']),jnp.array(c['decomp_id']),
        jnp.array(c['max_rooting_index']),c['wood_cellulose'],c['wood_lignin'])


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_source_patch_chemical_depth_mapping_surface_profile_and_units(c):
    args=inputs(c);out=jax.jit(soil_litter_boundary)(*args)
    assert out.valid
    np.testing.assert_allclose(out.surface_profile,c['expected']['profile'],rtol=1e-13,atol=1e-15)
    np.testing.assert_allclose(out.flux,c['expected']['flux'],rtol=1e-13,atol=1e-15)
    np.testing.assert_allclose(jnp.sum(out.flux*args[2][None,:])*86400./1000.,
        jnp.sum(litter_total(args[0])*args[1]),rtol=1e-13)
    assert abs(out.residual)<1e-12


def test_boundary_preserves_explicit_imports_and_gradient_units():
    args=inputs(REFERENCE['cases'][0]);imported=jnp.full((3,3),.001)
    base=soil_litter_boundary(*args)
    out=jax.jit(lambda x:soil_litter_boundary(*args,daily_import=x))(imported)
    assert out.valid
    np.testing.assert_allclose(out.daily_mass-base.daily_mass,imported,rtol=1e-13)
    f=lambda amount:jnp.sum(soil_litter_boundary(*args,daily_import=imported*amount).flux*args[2])
    analytic=jax.jit(jax.grad(f))(1.);eps=1e-4
    np.testing.assert_allclose(analytic,imported.sum()*1000./86400.,rtol=1e-13)
    np.testing.assert_allclose(analytic,(f(1.+eps)-f(1.-eps))/(2*eps),rtol=1e-8)
    batched=jax.vmap(lambda scale:soil_litter_boundary(
        jax.tree.map(lambda x:x*scale,args[0]),*args[1:]))(jnp.array([1.,2.]))
    assert jnp.all(batched.valid)
    np.testing.assert_allclose(batched.flux[1],2.*batched.flux[0],rtol=1e-13)


def test_invalid_area_depth_chemistry_and_unmapped_mass_are_not_silently_lost():
    p,area,dz,ids,depth,cell,lig=inputs(REFERENCE['cases'][0])
    for args in [(p,area*.5,dz,ids,depth,cell,lig),(p,area,-dz,ids,depth,cell,lig),
            (p,area,dz,ids.at[1].set(4),depth,cell,lig),(p,area,dz,ids,jnp.array(4),cell,lig),
            (p,area,dz,ids,depth,.3,.3),(p,area,dz,ids,jnp.array(1),cell,lig)]:
        assert not soil_litter_boundary(*args).valid
    with pytest.raises(ValueError,match='integer'):
        soil_litter_boundary(p,area,dz,ids.astype(float),depth,cell,lig)


def test_demographic_litter_export_weights_final_areas_and_routes_seed_decay_directly():
    from gpu_ctsm.driver.soil_bgc_flux import demographic_soil_litter_boundary
    from test_patch_pair import inputs as patches

    young, old = patches()
    inactive = jax.tree.map(lambda x: jnp.full_like(x, jnp.nan)
        if jnp.issubdtype(x.dtype, jnp.floating) else x, old)._replace(active=jnp.array(False))
    inventory = jax.tree.map(lambda *x: jnp.stack(x), young, old, inactive)
    chemistry = jnp.eye(3)
    out = jax.jit(demographic_soil_litter_boundary)(inventory, 5.,
        jnp.array([.1, .2]), jnp.arange(2), 2, .6, .4, chemistry)
    assert out.valid
    weights = jnp.array([.4, .6])
    seed = sum(w * (p.litter.seed_decay.viable + p.litter.seed_decay.germinated)
               for w, p in zip(weights, (young, old)))
    reference = soil_litter_boundary(jax.tree.map(lambda x: x[:2], inventory.litter.fragmented),
        weights, jnp.array([.1, .2]), jnp.arange(2), 2, .6, .4)
    np.testing.assert_allclose(out.daily_mass - reference.daily_mass,
                               seed[:, None] * reference.surface_profile, rtol=1e-13)
