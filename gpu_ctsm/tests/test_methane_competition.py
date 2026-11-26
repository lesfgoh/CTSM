"""Native resource competition/source routing and independent gas receipts."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from gpu_ctsm.biogeochem.methane_competition import MethaneDemands,methane_oxygen_competition,route_methane_sources
REFERENCE=json.loads((Path(__file__).parents[1]/'fixtures/methane_competition_reference.json').read_text())


def run(c,carbon_scale=1.,oxygen_scale=1.):
    demands=MethaneDemands(*(jnp.array(c[k]) for k in MethaneDemands._fields))
    return methane_oxygen_competition(jnp.array(c['methane'])*carbon_scale,jnp.array(c['oxygen'])*oxygen_scale,
        demands,c['timestep'],prognostic_aerenchyma=c['prognostic_aerenchyma'],fixed_aerenchyma_oxidation=c['fixed_aerenchyma_oxidation'])


@pytest.mark.parametrize('case',REFERENCE['cases'],ids=lambda c:c['name'])
def test_compiled_native_competition_soil_sources_and_routing(case):
    out=jax.jit(lambda:run(case))();expected=case['expected']
    assert out.valid
    for field in ['oxidation','aerenchyma','ebullition','oxygen_oxidation','oxygen_decomposition']:
        np.testing.assert_allclose(getattr(out.realized,field),expected[field],rtol=2e-13,atol=1e-20)
    for field in ['methane_stress','oxygen_stress']:
        np.testing.assert_allclose(getattr(out,field),expected[field],rtol=2e-13,atol=1e-20)
    routed=jax.jit(lambda:route_methane_sources(out,jnp.array(case['thickness']),case['water_table_layer'],saturated=case['saturated']))()
    assert routed.valid
    np.testing.assert_allclose(routed.soil_source[:,0],expected['methane_source'][1:],rtol=2e-13,atol=1e-20)
    np.testing.assert_allclose(routed.soil_source[:,1],expected['oxygen_source'][1:],rtol=2e-13,atol=1e-20)
    np.testing.assert_allclose(routed.surface_ebullition/case['surface_thickness'],expected['methane_source'][0],rtol=2e-13,atol=1e-20)
    np.testing.assert_allclose([routed.ebullition_total,routed.atmospheric_aerenchyma],
        [expected['ebullition_total'][0],expected['atmospheric_aerenchyma'][0]],rtol=2e-13,atol=1e-20)
    assert abs(routed.methane_residual)<1e-15
    assert jnp.all(out.methane_available>=-1e-12) and jnp.all(out.oxygen_available>=-1e-12)


def test_independent_carbon_and_oxygen_flux_journals_after_bubble_routing():
    for name in ['both_limited','bubbles_to_virtual_unsaturated_layer','bubbles_to_atmosphere_saturated','fixed_rhizosphere_fraction']:
        c=next(c for c in REFERENCE['cases'] if c['name']==name);out=run(c);dz=jnp.array(c['thickness'])
        r=route_methane_sources(out,dz,c['water_table_layer'],saturated=c['saturated']);f=out.realized
        carbon=jnp.sum((r.soil_source[:,0]+f.oxidation-f.production)*dz)+r.surface_ebullition+r.atmospheric_ebullition+r.atmospheric_aerenchyma
        oxygen=jnp.sum((r.soil_source[:,1]+f.oxygen_oxidation+f.oxygen_decomposition-f.oxygen_aerenchyma)*dz)
        assert abs(carbon)<1e-16 and abs(oxygen)<1e-16


def test_recalculation_releases_other_resource_and_fixed_mode_matches_source():
    c=REFERENCE['cases'][0];out=run(c)
    initial_oxygen=jnp.minimum((jnp.array(c['oxygen'])/c['timestep']+jnp.array(c['oxygen_aerenchyma']))
        /(jnp.array(c['oxygen_decomposition'])+jnp.array(c['oxygen_oxidation'])),1.)
    assert jnp.any(out.oxygen_stress>initial_oxygen)
    fixed=run(dict(c,prognostic_aerenchyma=False));ordinary=run(c)
    np.testing.assert_allclose(fixed.realized.oxidation-ordinary.realized.oxidation,
        ordinary.realized.aerenchyma*c['fixed_aerenchyma_oxidation'],rtol=1e-13,atol=1e-20)
    np.testing.assert_array_equal(fixed.realized.oxygen_oxidation,ordinary.realized.oxygen_oxidation)
    np.testing.assert_allclose(fixed.source,ordinary.source,rtol=1e-13,atol=1e-20)


def test_conditional_two_resource_gradients_and_column_batching():
    c=REFERENCE['cases'][0]
    f=lambda x:jnp.sum(run(c,x[0],x[1]).realized.oxidation+jnp.array([1.,2.,3.])*run(c,x[0],x[1]).realized.oxygen_decomposition)
    point=jnp.array([1.,1.]);eps=1e-4;gradient=jax.jit(jax.grad(f))(point)
    fd=jnp.array([(f(point.at[k].add(eps))-f(point.at[k].add(-eps)))/(2*eps) for k in range(2)])
    np.testing.assert_allclose(gradient,fd,rtol=1e-8,atol=1e-13)
    # More CH4 redirects oxygen toward oxidation, reducing the weighted
    # non-methanotroph response. More available O2 increases it.
    assert gradient[0]<0. and gradient[1]>0.
    out=jax.vmap(lambda scale:run(c,scale,1.))(jnp.array([.5,1.]))
    assert jnp.all(out.valid)
    route=route_methane_sources(out,jnp.array(c['thickness']),jnp.array([0,2]))
    assert jnp.all(route.valid)


@pytest.mark.parametrize('overrides',[dict(methane=[-1.,0.,0.]),dict(timestep=0.),dict(oxygen_decomposition=[jnp.nan]*3),
    dict(prognostic_aerenchyma=False,fixed_aerenchyma_oxidation=1.1)])
def test_invalid_stock_or_source_cannot_certify_gas_proposal(overrides):
    assert not run(dict(REFERENCE['cases'][0],**overrides)).valid


def test_connected_production_oxidation_patch_exchange_competition_and_surface_sources():
    from test_methane_production import inputs as production_inputs,REFERENCE as PROD
    from test_methane_exchange import aere_inputs,REFERENCE as EXCHANGE
    from gpu_ctsm.biogeochem.methane_production import methane_production
    from gpu_ctsm.biogeochem.methane_oxidation import methane_oxidation_potential,MethaneOxidationParameters
    from gpu_ctsm.biogeochem.methane_exchange import aerenchyma_potential,aerenchyma_column,methane_ebullition
    from gpu_ctsm.biogeochem.methane_surface import SurfaceGasState,SurfaceMethaneSoil,surface_gas_sources
    forcing,params,flags=production_inputs(PROD['cases'][0]);af,ap,aflags=aere_inputs(EXCHANGE['aerenchyma'][0])
    carbon=jnp.full(3,10.);oxygen=jnp.array([.4,.5,.6]);dz=forcing.thickness
    production=methane_production(forcing,params,0,**flags)
    op=MethaneOxidationParameters(1.25e-5,.01,2.,-200000.,.02,.001,1.25e-6)
    oxid=methane_oxidation_potential(carbon,oxygen,forcing.temperature,af.water_volume,af.porosity,
        jnp.array([-10000.,-1000.,0.]),0,op)
    patch=af._replace(methane=carbon,oxygen=oxygen,thickness=dz)
    potentials=jax.vmap(lambda mult:aerenchyma_potential(patch._replace(transpiration=patch.transpiration*mult),ap,0,**aflags))(jnp.array([1.,2.]))
    exchange=aerenchyma_column(carbon,production.methane,potentials,jnp.array([.3,.7]),1800.)
    ebul=methane_ebullition(carbon,forcing.temperature,af.porosity,af.nodes,jnp.array([0.,.1,.3,.6]),0,
        101325.,20.,.2,.9,1800.)
    demands=MethaneDemands(production.methane,oxid.methane,exchange.methane,ebul.rate,
        oxid.oxygen,production.oxygen_demand,exchange.oxygen_import)
    competition=methane_oxygen_competition(carbon,oxygen,demands,1800.)
    routed=route_methane_sources(competition,dz,0)
    surface=surface_gas_sources(SurfaceGasState(jnp.array(.01),jnp.array(.1),jnp.array(.05)),
        SurfaceMethaneSoil(af.porosity[0],jnp.array(100.),jnp.array(4.),af.water_volume[0],jnp.array(-1000.),
            forcing.temperature[0],jnp.array(.05),jnp.array(20.)),op,routed.surface_ebullition,1800.)
    assert production.valid and oxid.valid and exchange.valid and ebul.valid and competition.valid and routed.valid and surface.valid
    assert ebul.rate.sum()>0. and routed.surface_ebullition>0.
    # Both gas journals close across the soil-to-virtual-layer transfer.
    actual=competition.realized
    carbon_receipt=(jnp.sum((routed.soil_source[:,0]+actual.oxidation-actual.production)*dz)
        +surface.source[0]*surface.state.thickness+surface.methane_oxidation*surface.state.thickness
        +routed.atmospheric_aerenchyma+routed.atmospheric_ebullition)
    oxygen_receipt=(jnp.sum((routed.soil_source[:,1]+actual.oxygen_oxidation+actual.oxygen_decomposition-actual.oxygen_aerenchyma)*dz)
        +(surface.source[1]+surface.oxygen_oxidation)*surface.state.thickness)
    assert abs(carbon_receipt)<1e-12 and abs(oxygen_receipt)<1e-12
