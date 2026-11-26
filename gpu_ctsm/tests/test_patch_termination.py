"""Complete native neighbor/retry/fallback/area-check reference and journals."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.demography.patch_termination import terminate_patches
from gpu_ctsm.demography.patch_area import check_patch_area
from gpu_ctsm.demography.canopy import CanopyMemory
from gpu_ctsm.biogeochem.litter import litter_total
from test_patch_traversal import initial as base_initial
from test_patch_pair import extra

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/patch_termination_reference.json').read_text())


def initial(case):
    n=len(case['area'])
    s=base_initial({**case,'density':[1. if x else 0. for x in case['landuse']]})
    area=jnp.pad(jnp.asarray(case['area']),(0,6-n))
    foreground=s.active&(s.landuse>0)
    c=s.cohorts;m=c.active&foreground[:,None]
    factor=jnp.where(foreground,area,0.)
    pools=jax.tree.map(lambda x:x*factor.reshape((6,)+(1,)*(x.ndim-1)),c.plants.carbon)
    pft=jnp.broadcast_to(jnp.maximum(s.nocomp_label-1,0)[:,None],m.shape) if case['nocomp'] else jnp.zeros(m.shape,jnp.int32)
    c=c._replace(active=m,number=jnp.where(m,c.number,0.),pft=jnp.where(m,pft,-1),plants=c.plants._replace(carbon=pools))
    identity=jnp.arange(1.,7.)
    seed=jnp.where(foreground,.1*identity,0.)
    leaf=jnp.where(foreground,.2*identity,0.)
    litter=s.litter._replace(pools=s.litter.pools._replace(leaf=s.litter.pools.leaf.at[:,0].set(leaf)),
        seeds=s.litter.seeds._replace(viable=s.litter.seeds.viable.at[:,0].set(seed)))
    return s._replace(area=area,anthropogenic_age=jnp.where(s.landuse==2,s.age,-1e36),cohorts=c,
        canopy=CanopyMemory(jnp.where(m,c.number*.1,0.),jnp.where(m,1.,0.)),litter=litter)


def run(s,driver,minimum,*,nocomp,max_steps=None):
    return terminate_patches(s,driver,jnp.ones(2,bool),minimum,10.,pft_capacity=3,
        nocomp=nocomp,patch_extra=extra,max_steps=max_steps)


compiled=jax.jit(run,static_argnames=('nocomp','max_steps'))


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_complete_native_small_patch_termination_and_area_correction(case):
    s=initial(case)
    out=compiled(s,jnp.asarray(case['driver']),jnp.array(case['minimum']),nocomp=case['nocomp'])
    assert bool(out.valid)==case['valid']
    if not case['valid']:
        jax.tree.map(np.testing.assert_array_equal,out.patches,s)
        assert bool(out.area_failure)==(case['failure']=='area')
        assert bool(out.cycle_failure)==(case['failure']=='cycles')
        return
    summary=[out.steps,out.fusions,out.warnings,out.fallbacks,*out.landuse_allowed.astype(jnp.int32),out.resize_error]
    np.testing.assert_allclose(summary,case['summary'],rtol=3e-12,atol=2e-15)
    np.testing.assert_array_equal(out.merge_trace[:int(out.fusions)],jnp.asarray(case['trace']).reshape(-1,2))
    p=out.patches;m=p.active
    rows=jnp.stack((p.identifier,out.patch_number,p.area,p.age,p.anthropogenic_age,p.landuse,p.nocomp_label,
        jnp.sum(p.litter.seeds.viable+p.litter.seeds.germinated,axis=-1),litter_total(p.litter.pools)),axis=-1)[m]
    np.testing.assert_allclose(rows,jnp.asarray(case['expected']).reshape(-1,9),rtol=3e-12,atol=2e-15)
    assert abs(out.area_residual)<1e-12 and abs(out.number_residual)<1e-12 and abs(out.carbon_residual)<1e-10


def test_largest_tie_correction_changes_area_without_scaling_live_plant_numbers():
    case=next(c for c in REFERENCE['cases'] if c['name']=='largest tie uses oldest')
    s=initial(case);out=check_patch_area(s,10.)
    assert out.valid and out.adjusted and out.largest==1
    np.testing.assert_array_equal(out.patches.cohorts.number,s.cohorts.number)
    jax.tree.map(np.testing.assert_array_equal,out.patches.cohorts.plants,s.cohorts.plants)
    assert out.resize_error>0.


def test_step_exhaustion_restores_allowed_flags_and_previous_patch_numbers():
    case=next(c for c in REFERENCE['cases'] if c['name']=='rare class removes all labels')
    s=initial(case);numbers=jnp.arange(30,36,dtype=jnp.int32)
    out=terminate_patches(s,jnp.asarray(case['driver']),jnp.ones(2,bool),case['minimum'],10.,
        pft_capacity=3,nocomp=True,patch_extra=extra,max_steps=1,initial_patch_numbers=numbers)
    assert not out.valid and out.exhausted
    jax.tree.map(np.testing.assert_array_equal,out.patches,s)
    np.testing.assert_array_equal(out.landuse_allowed,jnp.ones(2,bool))
    np.testing.assert_array_equal(out.patch_number,numbers)


def test_late_actual_history_failure_undoes_a_successful_tiny_patch_merge():
    from gpu_ctsm.demography.patch_fusion import fuse_patch_pair
    case=next(c for c in REFERENCE['cases'] if c['name']=='tiny merge stays until sufficient')
    s=initial(case)
    temperature=s.extra['temperature']._replace(index=s.extra['temperature'].index.at[2].set(4))
    s=s._replace(extra={**s.extra,'temperature':temperature})
    a=jax.tree.map(lambda x:x[0],s);b=jax.tree.map(lambda x:x[1],s)
    first=fuse_patch_pair(a,b,pft_capacity=3,nocomp=True,extra_fusion=extra)
    assert first.valid and first.recipient.area<=.0001
    out=compiled(s,jnp.asarray(case['driver']),jnp.array(case['minimum']),nocomp=True)
    assert not out.valid and not out.cycle_failure
    jax.tree.map(np.testing.assert_array_equal,out.patches,s)
    np.testing.assert_array_equal(out.landuse_allowed,jnp.ones(2,bool))


def test_area_resize_error_derivative_retains_absolute_stock_boundary():
    case=next(c for c in REFERENCE['cases'] if c['name']=='negative area roundoff')
    s=initial(case);out=check_patch_area(s,10.)
    assert out.valid and out.largest==1 and out.resize_error<0.
    def value(leaf):
        p=s._replace(litter=s.litter._replace(pools=s.litter.pools._replace(leaf=leaf)))
        return check_patch_area(p,10.).resize_error
    gradient=jax.jit(jax.grad(value))(s.litter.pools.leaf)
    expected=jnp.zeros_like(gradient).at[1,:].set(out.delta)
    np.testing.assert_allclose(gradient,expected,rtol=2e-15,atol=1e-22)


def test_inactive_nan_payloads_and_whole_termination_reverse_gradient():
    from gpu_ctsm.biogeochem.turnover import active_pools,carbon_total
    case=next(c for c in REFERENCE['cases'] if c['name']=='middle prefers older')
    s=initial(case);m=s.active
    def poison(x):
        mask=m.reshape((m.size,)+(1,)*(x.ndim-1))
        return jnp.where(mask,x,jnp.nan) if jnp.issubdtype(x.dtype,jnp.floating) else x
    s=jax.tree.map(poison,s)
    out=compiled(s,jnp.asarray(case['driver']),jnp.array(case['minimum']),nocomp=False,max_steps=6)
    assert out.valid and out.fusions==1
    def value(storage):
        altered=s._replace(cohorts=s.cohorts._replace(plants=s.cohorts.plants._replace(
            carbon=s.cohorts.plants.carbon._replace(storage=storage))))
        r=run(altered,jnp.asarray(case['driver']),jnp.array(case['minimum']),nocomp=False,max_steps=6)
        def one(p):
            def active(p):
                c=p.cohorts
                return (jnp.sum(carbon_total(active_pools(c.plants.carbon,c.active))*jnp.where(c.active,c.number,0.))
                    +p.area*(litter_total(p.litter.pools)+jnp.sum(p.litter.seeds.viable+p.litter.seeds.germinated)))
            return jax.lax.cond(p.active,active,lambda p:jnp.array(0.),p)
        return jnp.sum(jax.lax.map(one,r.patches))-r.resize_error
    gradient=jax.jit(jax.grad(value))(s.cohorts.plants.carbon.storage)
    expected=jnp.where(s.active[:,None]&s.cohorts.active,s.cohorts.number,0.)
    np.testing.assert_allclose(gradient,expected,rtol=1e-12,atol=1e-12)


def test_fallback_self_target_is_rejected_without_substituting_bareground_neighbor():
    # Largest starts at youngest, then only strictly larger non-bare candidates
    # can replace it. This ordering can name current itself; native pair aliasing
    # is not a valid physical transfer, so reject rather than choose another target.
    case=dict(area=[5e-5,9.99995],age=[1,2],landuse=[1,0],labels=[1,0],nocomp=True,
        driver=[0.,1.],minimum=.001)
    s=initial(case)
    out=compiled(s,jnp.asarray(case['driver']),jnp.array(case['minimum']),nocomp=True)
    assert not out.valid and out.self_fusion and not out.cycle_failure
    jax.tree.map(np.testing.assert_array_equal,out.patches,s)
    np.testing.assert_array_equal(out.landuse_allowed,jnp.ones(2,bool))
