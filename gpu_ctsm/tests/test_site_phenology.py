import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.phenology_memory import cold_site_phenology
from gpu_ctsm.biogeochem.site_phenology import SitePhenologyParameters,transition_site_phenology

REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/site_phenology_reference.json').read_text())
CASES={c['name']:c for c in REFERENCE['cases']}


def setup(c):
    s=cold_site_phenology(1,1).state
    i=lambda x:jnp.asarray(x,jnp.int32)
    v=lambda x:jnp.array([x])
    s=s._replace(model_date=i(c['date']),temperature_memory=jnp.array(c['temperature']),
        liquid_memory=jnp.full((1,10),c['liquid']),suction_memory=jnp.full((1,10),c['suction']),
        chilling_days=i(c['chilling']),growing_degree_days=jnp.asarray(c['gdd']),cold_status=i(c['cold_status']),
        cold_on_date=i(c['cold_on']),cold_off_date=i(c['cold_off']),cold_day_count=i(c['cold_day_field']),
        cold_days_on=i(999),cold_days_off=i(999),drought_status=v(c['drought_status']).astype(jnp.int32),
        drought_on_date=v(c['drought_on']).astype(jnp.int32),drought_off_date=v(c['drought_off']).astype(jnp.int32),
        drought_days_on=v(999).astype(jnp.int32),drought_days_off=v(999).astype(jnp.int32),elongation=v(c['elongation']))
    if 'liquid_history' in c:s=s._replace(liquid_memory=jnp.array([c['liquid_history']]))
    p=SitePhenologyParameters(c['a'],c['b'],c['c'],c['chilling_temperature'],c['cold_temperature'],
        c['minimum_on'],c['cold_limit'],v(c['habit']).astype(jnp.int32),v(c['dry']),v(c['wet']),
        v(c['minimum_off']),jnp.array([c['leaf_lifetime']]))
    return s,p


def flatten(out):
    s=out.state
    return jnp.concatenate((jnp.array([s.model_date,s.growing_degree_days,s.cold_status,s.cold_on_date,
        s.cold_off_date,s.chilling_days,s.cold_day_count,s.cold_days_on,s.cold_days_off]),s.drought_status,
        s.drought_on_date,s.drought_off_date,s.drought_days_on,s.drought_days_off,s.elongation,
        jnp.array([out.gdd_threshold,out.cold_days]),out.leaf_lifespan))


@pytest.mark.parametrize('c',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_full_source_environmental_phenology_branches_and_dates(c):
    s,p=setup(c)
    out=jax.jit(lambda s:transition_site_phenology(s,c['latitude'],c['doy'],p))(s)
    assert out.valid
    np.testing.assert_allclose(flatten(out),c['expected'],rtol=1e-13,atol=1e-12)
    assert out.state.model_date==s.model_date  # memory advances once, transitions never twice
    assert out.state.cold_day_count==s.cold_day_count  # source uses local ncolddays only
    np.testing.assert_array_equal(out.state.temperature_memory,s.temperature_memory)
    np.testing.assert_array_equal(out.state.liquid_memory,s.liquid_memory)


def test_cold_if_order_preserves_flush_then_nevercold_and_off_counter_quirk():
    c=CASES['cold_sequential_flush_then_nevercold'];s,p=setup(c)
    out=transition_site_phenology(s,c['latitude'],c['doy'],p)
    assert out.valid and out.state.cold_status==0
    assert out.state.cold_on_date==s.model_date and out.state.cold_off_date==s.model_date
    assert out.state.cold_days_on==0 and out.state.cold_days_off==0


def test_multi_pft_and_site_batch_match_independent_compiled_cases():
    names=['evergreen','cold_habit_warm','hard_dry','semi_partial']
    cases=[CASES[name] for name in names];single,p=setup(cases[0])
    s=cold_site_phenology(4,1).state
    scalar_names=('model_date','temperature_memory','chilling_days','growing_degree_days','cold_status',
        'cold_on_date','cold_off_date','cold_days_on','cold_days_off','cold_day_count')
    s=s._replace(**{name:getattr(single,name) for name in scalar_names})
    s=s._replace(liquid_memory=jnp.stack([jnp.full(10,c['liquid']) for c in cases]),
        suction_memory=jnp.stack([jnp.full(10,c['suction']) for c in cases]),
        drought_status=jnp.array([c['drought_status'] for c in cases],jnp.int32),
        drought_on_date=jnp.array([c['drought_on'] for c in cases],jnp.int32),
        drought_off_date=jnp.array([c['drought_off'] for c in cases],jnp.int32),
        elongation=jnp.array([c['elongation'] for c in cases]))
    p=p._replace(habit=jnp.array([c['habit'] for c in cases],jnp.int32),
        drought_threshold=jnp.array([c['dry'] for c in cases]),moist_threshold=jnp.array([c['wet'] for c in cases]),
        minimum_off_days=jnp.full(4,30.),leaf_lifetime=jnp.array([c['leaf_lifetime'] for c in cases]))
    out=jax.jit(lambda s:transition_site_phenology(s,10.,100,p))(s)
    assert out.valid
    for j,c in enumerate(cases):
        actual=[out.state.drought_status[j],out.state.drought_on_date[j],out.state.drought_off_date[j],
            out.state.drought_days_on[j],out.state.drought_days_off[j],out.state.elongation[j]]
        np.testing.assert_allclose(actual,c['expected'][9:15],rtol=1e-13,atol=1e-12)
    batch=jax.tree.map(lambda x:jnp.stack((x,x)),s)
    batched=jax.jit(lambda s:transition_site_phenology(s,jnp.array([10.,-10.]),jnp.array([100,100]),p))(batch)
    assert jnp.all(batched.valid)
    np.testing.assert_allclose(batched.state.elongation[0],batched.state.elongation[1],rtol=1e-13)


def test_semi_deciduous_active_branch_moisture_gradient():
    c=CASES['semi_partial'];s,p=setup(c)
    def response(liquid):
        out=transition_site_phenology(s._replace(liquid_memory=jnp.full((1,10),liquid)),10.,100,p)
        return out.state.elongation[0]
    derivative=jax.jit(jax.grad(response))(.25);eps=1e-5
    np.testing.assert_allclose(derivative,.95/(c['wet']-c['dry']),rtol=1e-13)
    np.testing.assert_allclose(derivative,(response(.25+eps)-response(.25-eps))/(2.*eps),rtol=1e-10)


def test_invalid_dates_status_parameters_and_history_fail_without_repair():
    c=CASES['semi_partial'];s,p=setup(c)
    assert not transition_site_phenology(s,10.,366,p).valid
    assert not transition_site_phenology(s._replace(model_date=jnp.array(0)),10.,100,p).valid
    assert not transition_site_phenology(s,91.,100,p).valid
    assert not transition_site_phenology(s,10.,100,p._replace(moist_threshold=p.drought_threshold)).valid
    assert not transition_site_phenology(s._replace(elongation=jnp.array([1.1])),10.,100,p).valid
    assert not transition_site_phenology(s._replace(liquid_memory=jnp.full((1,10),jnp.nan)),10.,100,p).valid
    hard,p_hard=setup(CASES['hard_dry'])
    assert transition_site_phenology(hard,10.,100,p_hard._replace(moist_threshold=jnp.nan)).valid
    with pytest.raises(ValueError,match='integer'):transition_site_phenology(s,10.,100.,p)
    with pytest.raises(ValueError,match='ten-day'):
        transition_site_phenology(s._replace(temperature_memory=jnp.zeros(9)),10.,100,p)
