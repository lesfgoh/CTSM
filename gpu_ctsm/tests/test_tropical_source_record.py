"""Real snow-free physics, daily FATES, soil C/N and methane in one record.

Synthetic explicit parameters, not reconstructed historical site inputs.
Four physical/gas layers, three decomposition layers and one unit-area patch.
"""
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_source_daily_vegetation import setup as daily_setup
from test_environmental_cohort_phenology import setup as phenology_setup
from test_biogeochemical_record import setup as bio_setup
from test_non_aquifer_drainage import P,PP
import cold_vegetated_land as cold
import source_environmental_record as example
from gpu_ctsm.driver.source_record_runner import SourceRecordCheckpoint
from gpu_ctsm.driver.source_carbon_phase import cold_source_carbon_phase
from gpu_ctsm.driver.clocked_carbon_day import initialize_clocked_carbon_day
from gpu_ctsm.driver.methane_storage import cold_water_coupled_methane_checkpoint
from gpu_ctsm.driver.source_daily_vegetation import SourceLitterParameters
from gpu_ctsm.state.litter import TissueLitterParameters,FragmentationParameters
from gpu_ctsm.biogeochem.fates_patch_boundary import cold_patch_roots


def _setup_parts():
    host=example.host
    site,_,_=daily_setup()
    _,clock,_=cold.initial_conditions(snow=0.,ground_optics=True)
    site=site._replace(clock=clock,soil_litter_flux=jnp.zeros((3,3)),patch_roots=cold_patch_roots(1,4))
    old,_,inputs=bio_setup()
    # Explicit extension to the fourth physical layer. Scalars and species
    # arrays are not extended; only named layer fields cross this boundary.
    extend=lambda x:jnp.concatenate((x,x[-1:]),axis=-1)
    gf=inputs.gas_forcing
    gs=gf.soil._replace(**{name:extend(getattr(gf.soil,name)) for name in
        ('temperature','porosity','suction','exponent','water_volume','liquid','ice','organic_matter','thickness')})
    production=gf.production._replace(**{name:extend(getattr(gf.production,name)) for name in
        ('temperature','thickness','respiration','root_respiration','potential_nitrification','lagged_layer_saturation','oxygen')})
    patches=jax.tree.map(lambda x:x[:1],gf.patches)
    roots=jnp.sum(host.PFT_ROOTS*host.DENSITY[:,None],axis=0)/jnp.sum(host.DENSITY)
    patches=patches._replace(weight=jnp.ones(1),root_fraction=roots[None,:],effective_roots=roots[None,:])
    gf=gf._replace(soil=gs,production=production,patches=patches)
    stores=inputs.water_stores._replace(aquifer_baseline=jnp.atleast_1d(site.land.land.aquifer.water))
    inputs=inputs._replace(gas_forcing=gf,water_stores=stores,bedrock_index=3,nongrass_porosity_ratio=.1)
    bio=old.biogeochemistry._replace(gas=cold_water_coupled_methane_checkpoint(4))
    phase=cold_source_carbon_phase(2,0.,1800.).state
    ledger=initialize_clocked_carbon_day(site.land,clock,host.TEMPLATE).ledger
    initial=SourceRecordCheckpoint(site,phase,bio,ledger)
    # Pin dtypes (including formerly weak Python scalars) so a restored NumPy
    # checkpoint and a freshly initialized checkpoint share one JIT signature.
    initial=jax.tree.map(lambda x:jnp.asarray(x,dtype=jnp.asarray(x).dtype),initial)
    _,_,sp,cp,_=phenology_setup()
    parameters=SimpleNamespace(latitude=10.,site=sp,cohort=cp,max_rooting_index=4)
    tissue=TissueLitterParameters(jnp.ones(2,bool),jnp.full(2,.7),
        jnp.tile(jnp.array([.4,.35,.25]),(2,1)),jnp.tile(jnp.array([.3,.4,.3]),(2,1)),
        jnp.tile(jnp.array([.1,.2,.3,.4]),(2,1)))
    # Root litter from the last soil layer enters the deepest represented
    # decomposition layer; convert using that receiving layer's volume.
    lp=SourceLitterParameters(tissue,FragmentationParameters(jnp.array([.9,.5,.2,.1]),1.7,jnp.array(4)),
        jnp.full(4,.8),jnp.full(4,.7),host.GRID.thickness[:3],jnp.array([0,1,2,2]),.7,.3)
    record=jax.tree.map(lambda x:x[24],host.records())
    def run(state,tod=1800.,invalid=False,vcmax=50.):
        def held(old,daily,prepared,packet):
            return inputs._replace(gas_forcing=inputs.gas_forcing._replace(
                atmosphere=jnp.where(invalid,jnp.full(2,jnp.nan),inputs.gas_forcing.atmosphere)))
        day=200+state.carbon_phase.records//48
        return example.advance_environmental_source_record(state,record,record,True,tod,day,
            parameters,held,lp,source_snow=None,non_aquifer_parameters=P,perched_parameters=PP,
            max_attempts=32,vcmax=vcmax)
    return initial,run,inputs


def setup():
    initial,run,_=_setup_parts()
    return initial,run


def configured_setup(*, treefall=False):
    """One synthetic patch with spare cohort slots and the example's real
    tropical daily producer configuration.

    The two established cohorts are the synthetic host PFTs. Four empty slots
    let the default recruitment branch insert one real recruit per PFT on the
    first gate without overflow. Treefall (seed disturbance fraction zero) and
    the non-treefall disturbances (fire/logging/land use) are explicitly zero:
    this slice exercises recruitment and carry-over, not disturbance.
    """
    from gpu_ctsm.state.environment import SourcePatchTopology
    from gpu_ctsm.state.carbon import DailyCarbonState
    from gpu_ctsm.demography.cohorts import empty_cohort_inventory
    from gpu_ctsm.demography.seeds import DefaultSeedBank
    from gpu_ctsm.demography.patch_litter import PatchLitter
    from gpu_ctsm.demography.patch_fusion import PatchState,fuse_patch_cohorts
    from gpu_ctsm.demography.canopy import CanopyMemory
    from gpu_ctsm.demography.patch_spawn_cleanup import cleanup_spawn_patch
    from gpu_ctsm.biogeochem.mortality import MortalityParameters
    from gpu_ctsm.biogeochem.allometry import AllometricValue,height_allometry
    from gpu_ctsm.biogeochem.growth import growth_targets
    from gpu_ctsm.biogeochem.fates_gas_boundary import cold_respiration_hold
    from gpu_ctsm.biogeochem.litter import cold_fragmenting_litter
    from gpu_ctsm.driver.source_demography import SourceSeedParameters
    from gpu_ctsm.driver.source_disturbance import (
        initialize_source_cohort_memory,fuse_source_cohort_memory,
        copy_treefall_source_memory)
    from gpu_ctsm.demography.patch_treefall_transfer import donate_treefall_patch
    from gpu_ctsm.driver.soil_bgc_flux import soil_litter_boundary
    from gpu_ctsm.driver.phenology import cohort_phenology_from_site
    from gpu_ctsm.driver.source_environment_record import prepare_source_site_phenology
    from test_fusion import analytic_geometry
    from test_treefall_spawning import create_factory
    from gpu_ctsm.biogeochem.fates_npp_boundary import cold_patch_npp
    from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
    from gpu_ctsm.state.hydrology import CanopyWater
    from gpu_ctsm.state.vegetation import PatchVegetationMemory

    host=example.host
    initial,_,inputs=_setup_parts()
    _,_,sp,cp,_=phenology_setup()

    capacity=6
    active_count=host.DENSITY.size
    mask=jnp.arange(capacity)<active_count
    memory=empty_cohort_inventory(capacity,initial.site.plants.carbon.leaf.shape[-1],
        host.GRID.thickness.size,extra=initialize_source_cohort_memory(capacity)).memory
    def pad(x,fill=0.):
        if x.ndim==0:return x
        return jnp.concatenate((x,jnp.full((capacity-x.shape[0],)+x.shape[1:],fill,
            dtype=x.dtype)),axis=0)
    plants=jax.tree.map(pad,initial.site.plants)
    # Source cohort lists run tallest-to-shortest; order the two established
    # cohorts by their actual allometric height and carry all fields with it.
    host_height=height_allometry(initial.site.plants.diameter,host.ALL.height,mode=3,
        active=jnp.ones(active_count,bool)).value
    order=jnp.argsort(-host_height,stable=True)
    plants=jax.tree.map(lambda x:pad(x[order]),initial.site.plants)
    height=height_allometry(plants.diameter,host.ALL.height,mode=3,active=mask).value
    cohorts=empty_cohort_inventory(capacity,initial.site.plants.carbon.leaf.shape[-1],
        host.GRID.thickness.size,extra=initialize_source_cohort_memory(capacity))._replace(
        plants=plants,number=pad(host.DENSITY[order]),age=pad(jnp.full(active_count,30.)),
        height=jnp.where(mask,height,0.),pft=jnp.concatenate((host.PFT_IDS[order],
            jnp.full(capacity-active_count,-1,jnp.int32))),canopy_layer=mask.astype(jnp.int32),
        canopy_trim=jnp.where(mask,.9,0.),crown_damage=mask.astype(jnp.int32),
        leaf_to_root_ratio=mask.astype(host.DENSITY.dtype),active=mask,
        memory=memory._replace(
            respiration=cold_respiration_hold(capacity)._replace(initialized=mask),
            carbon=DailyCarbonState(*(jnp.zeros(capacity) for _ in range(4)))))

    zero_litter=cold_fragmenting_litter(host.GRID.thickness.size)
    def as_patch(x):return x[None,...]
    decomp_thickness=host.GRID.thickness[:3]
    decomp_id=jnp.array([0,1,2,2],jnp.int32)
    max_rooting_index=jnp.array(host.GRID.thickness.size)
    chemistry=jnp.tile(jnp.array([.4,.35,.25]),(host.PFT_IDS.size,1))
    reference=soil_litter_boundary(jax.tree.map(as_patch,zero_litter),jnp.ones(1),
        decomp_thickness,decomp_id,max_rooting_index,.7,.3)
    surface_profile=reference.surface_profile
    empty_seeds=DefaultSeedBank(jnp.zeros(host.PFT_IDS.size),
        jnp.zeros(host.PFT_IDS.size))
    litter=PatchLitter(zero_litter,zero_litter,zero_litter,
        DefaultSeedBank(jnp.array([.03,.04]),jnp.array([.01,.02])),
        jnp.zeros(host.PFT_IDS.size),jnp.zeros(host.PFT_IDS.size),
        empty_seeds,jnp.zeros(host.PFT_IDS.size))
    patch=PatchState(jnp.array(20,jnp.int32),jnp.array(True),jnp.array(1.),jnp.array(30.),
        jnp.array(-1e36),jnp.array(0,jnp.int32),jnp.array(-9999,jnp.int32),
        jnp.array(1,jnp.int32),jnp.array(0.),cohorts,
        CanopyMemory(jnp.where(mask,1.,0.),jnp.where(mask,1.,0.)),litter,None)
    demography=jax.tree.map(lambda x:x[None,...],patch)
    topology=SourcePatchTopology(jnp.array(20,jnp.int32),jnp.ones(1,bool),
        jnp.array([1],jnp.int32),jnp.array(0.),jnp.array(.5))
    phase=cold_source_carbon_phase(capacity,0.,1800.).state
    # The accepted land conductance is cohort-slot shaped, like the patch.
    land=initial.site.land._replace(auxiliary=initial.site.land.auxiliary._replace(
        conductance=jnp.zeros(capacity)))
    site = initial.site
    site_area = 200. if treefall else 1.
    if treefall:
        patch = patch._replace(area=jnp.array(site_area), landuse=jnp.array(1, jnp.int32),
            cohorts=cohorts._replace(number=cohorts.number * site_area,
                canopy_layer=cohorts.canopy_layer.at[1].set(2)),
            layers=jnp.array(2, jnp.int32))
        spare = patch._replace(active=jnp.array(False), area=jnp.array(0.))
        demography = jax.tree.map(lambda a, b: jnp.stack((a, b)), patch, spare)
        topology = topology._replace(next_identifier=jnp.array(21, jnp.int32),
                                     patch_numbers=jnp.array([1, -1], jnp.int32))
        phase = cold_source_carbon_phase((2, capacity), 0., 1800.).state
        template = site.clock.geometry
        template = type(template)(*(jnp.concatenate((x, jnp.zeros_like(x)), axis=0)
                                    for x in template[:4]), *template[4:])
        geometry = jax.tree.map(lambda x: jnp.stack((x, x)), template)
        clock = cold_radiation_clock(geometry, ground=site.clock.ground)
        site = site._replace(clock=clock, patch_npp=cold_patch_npp(2),
                             patch_roots=cold_patch_roots(2, 4))
        memory = land.auxiliary
        land = land._replace(auxiliary=PatchVegetationMemory(jnp.zeros((2, capacity)),
            jnp.zeros(2), jnp.full(2, memory.temperature), memory.temperature_summary,
            jnp.ones((2, host.PFT_IDS.size)), CanopyWater(jnp.zeros(2), jnp.zeros(2))))
    configured=SourceRecordCheckpoint(
        site._replace(land=land,demography=demography,patch_topology=topology),
        phase,initial.biogeochemistry,initial.ledger)
    configured=jax.tree.map(lambda x:jnp.asarray(x,dtype=jnp.asarray(x).dtype),configured)

    tissue=TissueLitterParameters(jnp.ones(capacity,bool),jnp.full(capacity,.7),
        jnp.tile(jnp.array([.4,.35,.25]),(capacity,1)),
        jnp.tile(jnp.array([.3,.4,.3]),(capacity,1)),
        jnp.tile(jnp.array([.1,.2,.3,.4]),(capacity,1)))
    seed_parameters=SourceSeedParameters(jnp.array([2.,3.]),jnp.array([4.,5.]),chemistry,
        jnp.concatenate((jnp.array([.2,.7]),jnp.zeros(capacity-2))),
        jnp.array([.01,.02]),jnp.zeros(host.PFT_IDS.size),jnp.array([.1,.2]),
        jnp.array(.8 if treefall else 0.))
    mortality_parameters=MortalityParameters(1. if treefall else .1,0.,.2,0.,.5,0.,-5.,0.,9.9e32,0.,9.9e32)
    fragmentation=FragmentationParameters(jnp.full(4,.1),.1,jnp.array(4))
    scalar=jnp.ones(host.GRID.thickness.size)

    def patch_options(slot,current,prepared,day):
        def targets(d,el,er,es,active):
            return growth_targets(d,host.ALL._replace(leaf_elongation=el,
                root_elongation=er,stem_elongation=es),height_mode=3,leaf_mode=2,
                wood_mode=3,active=active)
        def controller(c_plants,c_day):
            return cohort_phenology_from_site(c_plants,c_day,current.cohorts.pft,cp,
                targets,active=current.cohorts.active)
        pft=jnp.clip(current.cohorts.pft,0,host.PFT_ROOTS.shape[0]-1)
        root_fraction=jnp.where(current.cohorts.active[:,None],host.PFT_ROOTS[pft],0.)
        population_options=dict(root_fraction=root_fraction,
            tissue_parameters=tissue,seed_parameters=seed_parameters,
            surface_profile=surface_profile,leaf_habit=day.habit,
            cold_status=day.state.cold_status,drought_status=day.state.drought_status,
            fragmentation=fragmentation,temperature_scalar=scalar,
            moisture_scalar=scalar,dispersal=True)
        recruitment_options=dict(min_height=jnp.array([1.,2.]),
            recruit_leaf_to_root=jnp.ones(host.PFT_IDS.size),
            pft_leaf_to_root=jnp.ones(host.PFT_IDS.size),allometry=host.ALL,
            crown_parameters=host.CROWN,spread=.5,leaf_habit=day.habit,
            cold_status=day.state.cold_status,elongation=day.state.elongation,
            root_drop=jnp.zeros(host.PFT_IDS.size),
            stem_drop=jnp.zeros(host.PFT_IDS.size))
        return dict(mortality_parameters=mortality_parameters,
            btran=jnp.ones(capacity),population_options=population_options,
            recruitment_options=recruitment_options,cohort_controller=controller,
            crown_geometry=lambda c:AllometricValue(jnp.where(c.active,20. if treefall else 1.,0.),
                jnp.zeros(c.active.shape),c.active),
            other_disturbance=jnp.zeros(3),landuse_rates=jnp.zeros(1))

    def litter_mapping(c):
        pft=jnp.clip(c.pft,0,host.PFT_ROOTS.shape[0]-1)
        return jnp.where(c.active[:,None],host.PFT_ROOTS[pft],0.),tissue

    def transfer(donor,receiver,area):
        roots,traits=litter_mapping(donor.cohorts)
        n=donor.cohorts.active.shape[0]
        rate = donor.cohorts.memory.extra.mortality.total if treefall else jnp.full(n, .1)
        return donate_treefall_patch(donor,receiver,area,rate,roots,traits,
            jnp.full(n,.4),pft_capacity=host.PFT_IDS.size,disturbance_fraction=.8,
            understory_death=.3,cohort_copy=copy_treefall_source_memory)

    def cleanup(p):
        return cleanup_spawn_patch(p,analytic_geometry,litter_mapping,pft_capacity=host.PFT_IDS.size,
            nclmax=1,size_tolerance=.01,age_tolerance=.4,max_cohorts=capacity,
            max_fusion_passes=1,extra_fusion=fuse_source_cohort_memory)

    def cohort_fusion(p):
        return fuse_patch_cohorts(p,analytic_geometry,pft_capacity=host.PFT_IDS.size,
            size_tolerance=.01,age_tolerance=.4,max_cohorts=capacity,max_passes=1,
            extra_fusion=fuse_source_cohort_memory)

    template=jax.tree.map(lambda x:x[0],demography)
    structure_options=dict(pft_capacity=host.PFT_IDS.size,
        driver_landuse=jnp.full(1, int(treefall), jnp.int32),min_landuse_fraction=.001,
        maxpatches_by_landuse=(2 if treefall else 1,),profile_tolerance=0.,nocomp=False,
        patch_extra=None,max_fusion_passes=1)
    config=SimpleNamespace(
        phenology=lambda site,prepared:prepare_source_site_phenology(site,prepared,10.,
            site.phenology.model_date+prepared.carbon.due.astype(jnp.int32),sp,
            jnp.ones(1),host.GRID,host.HYDRAULICS,host.PFT_ROOTS,4),
        patch_options=patch_options,site_area=site_area,create_patch=create_factory(template),
        transfer=transfer,cleanup=cleanup,cohort_fusion=cohort_fusion,canopy_update=None,
        litter_boundary=dict(decomp_thickness=decomp_thickness,decomp_id=decomp_id,
            max_rooting_index=max_rooting_index,wood_cellulose=.7,wood_lignin=.3,
            seed_leaf_chemistry=chemistry),structure_options=structure_options)

    record=jax.tree.map(lambda x:x[24],host.records())
    def run(state,tod=1800.,invalid=False,vcmax=50.,payload=None):
        def held(old,daily,prepared,packet):
            gas = inputs.gas_forcing
            if treefall:
                inventory = daily.demography
                patches = jax.tree.map(lambda x: jnp.repeat(x, 2, axis=0), gas.patches)
                patches = patches._replace(
                    weight=jnp.where(inventory.active, inventory.area / site_area, 0.),
                    vegetated=inventory.active & jnp.any(inventory.cohorts.active, axis=1))
                gas = gas._replace(patches=patches)
            return inputs._replace(gas_forcing=gas._replace(
                atmosphere=jnp.where(invalid,jnp.full(2,jnp.nan),gas.atmosphere)))
        current, following, doalb, day = record, record, True, 200
        if payload is not None:
            current, following = payload.forcing, payload.next_forcing
            doalb, tod, day = payload.doalb, payload.time_of_day, payload.day_of_year
        return example.advance_environmental_source_record(state,current,following,doalb,tod,day,
            None,held,None,source_snow=None,non_aquifer_parameters=P,perched_parameters=PP,
            max_attempts=32,vcmax=vcmax,daily_demography=config)
    return configured,run


@pytest.fixture(scope='module')
def coupled():
    initial,run=setup()
    advance=jax.jit(run)
    return initial,advance,advance(initial,1800.,False,50.)


@pytest.fixture(scope='module')
def configured_coupled():
    initial,run=configured_setup()
    advance=jax.jit(run)
    return initial,advance,advance(initial,1800.,False,50.)


def test_tropical_source_gate_commits_actual_physics_daily_soil_and_gas(coupled):
    initial,_,out=coupled
    assert out.committed
    assert out.record.interval.accepted_steps>=2
    assert out.record.interval.endpoint.water.source_record.valid
    assert out.checkpoint.site.clock.step==1
    assert out.checkpoint.site.phenology.model_date==200
    assert jnp.all(out.checkpoint.site.respiration_hold.initialized)
    assert jnp.any(out.checkpoint.site.soil_litter_flux>0.)
    np.testing.assert_allclose(out.checkpoint.site.patch_roots.root_fraction[0],
        jnp.mean(example.host.PFT_ROOTS,axis=0),rtol=1e-13)
    np.testing.assert_allclose(out.checkpoint.site.patch_roots.woody_fraction,1.)
    assert out.checkpoint.ledger.elapsed==0.
    assert abs(out.record.interval.water_residual)<1e-7
    assert abs(out.record.interval.energy_residual)<1e-4
    transport=out.record.interval.integrated_rates.plant_water
    assert transport.transpiration>0.
    np.testing.assert_allclose(jnp.sum(transport.root_extraction),transport.transpiration,atol=1e-10)
    assert abs(out.biogeochemistry.carbon_residual)<1e-8
    assert abs(out.biogeochemistry.nitrogen_residual)<1e-8
    assert jnp.any(out.checkpoint.biogeochemistry.soil.pools.carbon!=initial.biogeochemistry.soil.pools.carbon)


def test_configured_daily_demography_recruits_and_carries_through_next_record(configured_coupled,tmp_path):
    initial,advance,first=configured_coupled
    assert first.committed
    assert first.record.interval.endpoint.water.source_record.valid
    assert first.checkpoint.site.clock.step==1
    assert first.checkpoint.site.phenology.model_date==200
    # Real default recruitment inserted one cohort per established PFT into
    # the four spare slots; the two carried cohorts survived mortality.
    cohorts=first.checkpoint.site.demography.cohorts
    assert int(jnp.sum(cohorts.active))==4
    assert int(jnp.sum(cohorts.active&cohorts.isnew))==2
    assert jnp.all(cohorts.number[cohorts.active]>0.)
    assert jnp.sum(cohorts.number[cohorts.active&~cohorts.isnew])<jnp.sum(example.host.DENSITY)
    np.testing.assert_allclose(first.checkpoint.site.demography.cohorts.age[
        cohorts.active&~cohorts.isnew],30.+1./365.,rtol=1e-13)
    assert jnp.sum(first.checkpoint.site.demography.litter.seeds.germinated)<2.
    # No treefall or other disturbance demand was supplied for this slice.
    assert int(first.checkpoint.site.patch_topology.next_identifier)==20
    np.testing.assert_array_equal(first.checkpoint.site.patch_topology.patch_numbers,jnp.array([1]))
    np.testing.assert_allclose(first.checkpoint.site.demography.area,1.)
    assert abs(first.record.interval.water_residual)<1e-7
    assert abs(first.record.interval.energy_residual)<1e-4
    assert abs(first.biogeochemistry.carbon_residual)<1e-8
    assert abs(first.biogeochemistry.nitrogen_residual)<1e-8
    assert jnp.any(first.checkpoint.biogeochemistry.soil.pools.carbon
        !=initial.biogeochemistry.soil.pools.carbon)

    from gpu_ctsm.io.checkpoint import save_checkpoint,load_checkpoint
    path=tmp_path/'configured-daily-demography.npz'
    config={'configuration':'synthetic-configured-tropical-single-patch','record':1,'co2_ppm':400.}
    save_checkpoint(path,first.checkpoint,config)
    restored=load_checkpoint(path,initial,config)
    jax.tree.map(np.testing.assert_array_equal,restored,first.checkpoint)
    second=advance(restored,3600.,False,50.)
    assert second.committed and second.checkpoint.site.clock.step==2
    # Conductance is refreshed from each record's accepted physical land state;
    # every other demographic field (recruits, counts, carried pools) is held.
    later=second.checkpoint.site.demography
    prior=first.checkpoint.site.demography
    jax.tree.map(np.testing.assert_array_equal,
        later._replace(cohorts=later.cohorts._replace(memory=later.cohorts.memory._replace(
            conductance=prior.cohorts.memory.conductance))),prior)
    for name in ('patch_topology','plants','phenology','litter',
                 'soil_litter_flux','respiration_hold','patch_npp','patch_roots'):
        jax.tree.map(np.testing.assert_array_equal,getattr(second.checkpoint.site,name),
            getattr(first.checkpoint.site,name))


def test_positive_treefall_commits_and_restarts(tmp_path):
    from gpu_ctsm.io.checkpoint import save_checkpoint, load_checkpoint

    initial, run = configured_setup(treefall=True)
    advance = jax.jit(run)
    day = advance(initial, 1800., False, 50.)
    assert day.committed, (day.record.committed, day.environment.valid, day.biogeochemistry.committed)
    site = day.checkpoint.site
    assert jnp.all(site.demography.active)
    assert jnp.all(jnp.any(site.demography.cohorts.active, axis=1))
    assert int(site.patch_topology.next_identifier) == 22
    np.testing.assert_allclose(site.demography.area.sum(), 200., atol=1e-12)
    assert jnp.all(jnp.any(site.clock.geometry.nrad > 0, axis=(-2, -1)))

    path = tmp_path / 'treefall.npz'
    config = {'case': 'synthetic-positive-treefall'}
    save_checkpoint(path, day.checkpoint, config)
    restored = load_checkpoint(path, initial, config)
    jax.tree.map(np.testing.assert_array_equal, restored, day.checkpoint)
    resumed = advance(restored, 3600., False, 50.)
    uninterrupted = advance(day.checkpoint, 3600., False, 50.)
    assert resumed.committed and uninterrupted.committed
    assert resumed.checkpoint.site.clock.step == 2
    jax.tree.map(np.testing.assert_array_equal, resumed.checkpoint, uninterrupted.checkpoint)
    for step in (day, resumed):
        assert abs(step.record.interval.water_residual) < 1e-7
        assert abs(step.record.interval.energy_residual) < 1e-4
        assert abs(step.biogeochemistry.carbon_residual) < 1e-8
        assert abs(step.biogeochemistry.nitrogen_residual) < 1e-8
    rejected = advance(restored, 3600., True, 50.)
    assert not rejected.committed
    jax.tree.map(np.testing.assert_array_equal, rejected.checkpoint, restored)


def test_configured_complete_source_window_reaches_next_daily_gate(configured_coupled):
    _,advance,first=configured_coupled
    state=first.checkpoint
    for index in range(1,49):
        out=advance(state,float(((index+1)*1800)%86400),False,50.)
        assert out.committed, f'source record {index+1}'
        assert abs(out.record.interval.water_residual)<1e-7
        assert abs(out.record.interval.energy_residual)<1e-4
        assert abs(out.biogeochemistry.carbon_residual)<1e-8
        assert abs(out.biogeochemistry.nitrogen_residual)<1e-8
        state=out.checkpoint
    # The 49th record is the second daily gate: dynamics run once on the
    # accepted day-1 inventory and the source carbon window is recycled.
    assert state.site.clock.step==49 and state.site.phenology.model_date==201
    assert state.ledger.elapsed==0.
    assert out.window_ledger.records==48 and out.window_ledger.elapsed==86400.
    np.testing.assert_array_equal(state.carbon_phase.buffer.elapsed,0.)
    cohorts=state.site.demography.cohorts
    assert int(jnp.sum(cohorts.active))>=4
    assert jnp.all(cohorts.pft[cohorts.active]>=0)
    assert jnp.all(cohorts.pft[cohorts.active]<example.host.PFT_IDS.size)
    assert int(state.site.patch_topology.next_identifier)>=20


def test_following_record_holds_daily_exports_and_late_gas_failure_rolls_back(coupled,tmp_path):
    initial,advance,first=coupled
    from gpu_ctsm.io.checkpoint import save_checkpoint,load_checkpoint
    path=tmp_path/'warm-source-record.npz'
    config={'configuration':'synthetic-warm-single-patch','record':1,'co2_ppm':400.}
    save_checkpoint(path,first.checkpoint,config)
    restored=load_checkpoint(path,initial,config)
    jax.tree.map(np.testing.assert_array_equal,restored,first.checkpoint)
    second=advance(restored,3600.,False,50.)
    assert second.committed and second.checkpoint.site.clock.step==2
    for name in ('plants','phenology','litter','soil_litter_flux','respiration_hold','patch_npp','patch_roots'):
        jax.tree.map(np.testing.assert_array_equal,getattr(second.checkpoint.site,name),getattr(first.checkpoint.site,name))
    failed=advance(initial,1800.,True,50.)
    assert not failed.committed
    jax.tree.map(np.testing.assert_array_equal,failed.checkpoint,initial)


def test_complete_source_window_reaches_next_daily_gate_with_actual_bgc(coupled):
    _,advance,first=coupled
    state=first.checkpoint
    for index in range(1,49):
        out=advance(state,float(((index+1)*1800)%86400),False,50.)
        assert out.committed, f'source record {index+1}'
        assert abs(out.record.interval.water_residual)<1e-7
        assert abs(out.record.interval.energy_residual)<1e-4
        assert abs(out.biogeochemistry.carbon_residual)<1e-8
        assert abs(out.biogeochemistry.nitrogen_residual)<1e-8
        state=out.checkpoint
    assert state.site.clock.step==49 and state.site.phenology.model_date==201
    assert state.ledger.elapsed==0.
    assert out.window_ledger.records==48 and out.window_ledger.elapsed==86400.
    np.testing.assert_array_equal(state.carbon_phase.buffer.elapsed,0.)


def test_two_record_coupled_trait_directional_gradient_matches_finite_difference():
    initial,run=setup()
    def objective(vcmax):
        def step(state,tod):
            out=run(state,tod,False,vcmax)
            return out.checkpoint,out.committed
        final,valid=jax.lax.scan(step,initial,jnp.array([1800.,3600.]))
        # Current physiology and the accepted daily geometry/respiration
        # publications both feed the next record's physical state.
        value=jnp.sum(final.site.land.land.soil.liquid*jnp.arange(1.,5.))
        return jnp.where(jnp.all(valid),value,jnp.nan)
    _,derivative=jax.jit(lambda x:jax.jvp(objective,(x,),(jnp.ones_like(x),)))(jnp.array(50.))
    evaluate=jax.jit(objective);epsilon=.01
    expected=(evaluate(50.+epsilon)-evaluate(50.-epsilon))/(2.*epsilon)
    assert jnp.isfinite(derivative) and abs(derivative)>0.
    np.testing.assert_allclose(derivative,expected,rtol=3e-4,atol=1e-8)


def test_example_optics_reads_post_dynamics_patch_and_spread(monkeypatch):
    from test_patch_pair import inputs
    from gpu_ctsm.state.environment import SourcePatchTopology

    patch, _ = inputs()
    inventory = jax.tree.map(lambda x: x[None, ...], patch)
    topology = SourcePatchTopology(jnp.array(20), jnp.ones(1, bool),
                                   jnp.ones(1, jnp.int32), jnp.array(0.), jnp.array(.5))
    clock = SimpleNamespace(geometry=SimpleNamespace(nrad=jnp.zeros((2, 3), jnp.int32)))
    old = SimpleNamespace(demography=inventory, patch_topology=topology, land=None, clock=clock)
    changed = inventory._replace(cohorts=inventory.cohorts._replace(
        number=inventory.cohorts.number * .5))
    daily = SimpleNamespace(demography=changed,
        patch_topology=topology._replace(spread=jnp.array(.55)), plants=None)

    def runner(initial, tod, physics, dynamics, optics, *args, **kwargs):
        return optics(old, None, daily)

    def finish(*args, **options):
        return options['patch'], options['spread'], options['strata']

    monkeypatch.setattr(example, 'advance_source_record', runner)
    monkeypatch.setattr(example.host, 'finish_clocked_record', finish)
    updated, spread, strata = example.advance_environmental_source_record(
        SimpleNamespace(site=old), None, None, True, 1800., 1,
        None, None, None, source_snow=None, non_aquifer_parameters=None,
        perched_parameters=None, demographic_producers=(lambda s: s, lambda s, p: s))
    np.testing.assert_array_equal(updated.cohorts.number, patch.cohorts.number * .5)
    assert spread == .55 and strata == 2


def test_post_dynamics_optics_installs_each_patch_response(monkeypatch):
    from gpu_ctsm.driver.evolving_interval import EvolvingIntervalOutput
    from gpu_ctsm.driver.radiation_clock import cold_radiation_clock

    host = example.host
    initial, _ = configured_setup()
    site = initial.site
    donor = jax.tree.map(lambda x: x[0], site.demography)
    donor = donor._replace(area=donor.area * .75,
        cohorts=donor.cohorts._replace(number=donor.cohorts.number * .75))
    recipient = donor._replace(identifier=donor.identifier + 1, area=donor.area / 3.,
        cohorts=donor.cohorts._replace(number=donor.cohorts.number / 6.))
    patches = jax.tree.map(lambda a, b: jnp.stack((a, b)), donor, recipient)
    template = jax.tree.map(lambda x: jnp.stack((x, x)), site.clock.geometry)
    clock = cold_radiation_clock(template, ground=site.clock.ground)
    clock = clock._replace(step=jnp.array(1, jnp.int32), initial_defaults=jnp.array(False))
    record = jax.tree.map(lambda x: x[24], host.records())
    interval = EvolvingIntervalOutput(site.land, *([None] * 9),
        jnp.array(True), None, None, None, jnp.array(True))
    old = site._replace(clock=clock, demography=patches._replace(
        active=jnp.array([True, False])))

    def runner(candidate, tod, physics, dynamics, optics, *args, **kwargs):
        return optics(old, interval, candidate.site)

    monkeypatch.setattr(example, 'advance_source_record', runner)

    def finish(inventory):
        candidate = initial._replace(site=old._replace(demography=inventory))
        return example.advance_environmental_source_record(candidate, record, record,
            False, 1800., 1, None, None, None, source_snow=None,
            non_aquifer_parameters=None, perched_parameters=None,
            demographic_producers=(lambda site: interval, lambda site, prepared: site))

    finish = jax.jit(finish)
    update = finish(patches)
    assert update.committed and update.clock.step == 2 and update.clock.updates == 1
    geometry = update.clock.geometry
    assert jnp.all(jnp.any(geometry.nrad > 0, axis=(-2, -1)))
    # Change one patch's PFT mix to move only its normalized radiative weights.
    changed = patches._replace(cohorts=patches.cohorts._replace(
        number=patches.cohorts.number.at[1, 0].multiply(1.5)))
    revised = finish(changed)
    assert revised.committed
    np.testing.assert_array_equal(revised.clock.geometry.canopy_area[0],
                                  geometry.canopy_area[0])
    assert jnp.any(revised.clock.geometry.canopy_area[1] != geometry.canopy_area[1])


@pytest.mark.parametrize("bare", [False, True])
def test_patch_physics_rates_keep_patch_and_cohort_axes(bare):
    from gpu_ctsm.driver.radiation_clock import cold_radiation_clock
    from gpu_ctsm.state.hydrology import CanopyWater
    from gpu_ctsm.state.vegetation import PatchVegetationMemory

    host = example.host
    initial, _ = configured_setup()
    site = initial.site
    patch = jax.tree.map(lambda x: x[0], site.demography)
    first = patch._replace(area=jnp.array(.6),
        cohorts=patch.cohorts._replace(number=patch.cohorts.number * .6))
    second = patch._replace(area=jnp.array(.4), identifier=patch.identifier + 1,
        cohorts=patch.cohorts._replace(number=patch.cohorts.number * .3))
    if bare:
        second = second._replace(cohorts=second.cohorts._replace(
            active=jnp.zeros_like(second.cohorts.active)))
    patches = jax.tree.map(lambda a, b: jnp.stack((a, b)), first, second)
    geometry = jax.tree.map(lambda x: jnp.stack((x, x)), site.clock.geometry)
    clock = cold_radiation_clock(geometry, ground=site.clock.ground)
    initial_water = CanopyWater(jnp.array([0., .04 if bare else 0.]), jnp.zeros(2))
    column_water = CanopyWater(jnp.dot(jnp.array([.6, .4]), initial_water.liquid), 0.)
    land = site.land._replace(land=site.land.land._replace(canopy=column_water),
        auxiliary=PatchVegetationMemory(
        jnp.zeros_like(patches.cohorts.number), jnp.zeros(2), jnp.full(2, 298.),
        pft_water_stress=jnp.ones((2, host.PFT_IDS.size)),
        canopy_water=initial_water))
    record = jax.tree.map(lambda x: x[24], host.records())
    out = jax.jit(lambda state: host.integrate_patches(state, patches, record, clock,
        site_area=1., record_seconds=900., non_aquifer_parameters=P, perched_parameters=PP))(land)
    assert out.valid and out.completed
    assert out.endpoint.water.source_record.valid
    flux = out.integrated_rates.carbon.gross
    assert flux.shape == patches.cohorts.number.shape
    np.testing.assert_array_equal(flux[:, 2:], 0.)
    assert jnp.all(out.integrated_rates.carbon.maintenance[0, :2] > 0.)
    if bare:
        np.testing.assert_array_equal(out.integrated_rates.carbon.maintenance[1], 0.)
        np.testing.assert_array_equal(out.integrated_rates.plant_water.patches[0][1], 0.)
        assert out.state.auxiliary.canopy_water.liquid[1] == 0.
        assert abs(out.water_residual) < 1e-7 and abs(out.energy_residual) < 1e-4
    else:
        assert jnp.all(out.integrated_rates.carbon.maintenance[1, :2] > 0.)
    np.testing.assert_allclose(out.integrated_rates.plant_water.transpiration,
                               out.integrated_rates.plant_water.root_extraction.sum(), atol=1e-12)


def test_daily_demography_configuration_dispatches_tropical_binding(monkeypatch):
    from test_patch_pair import inputs
    from gpu_ctsm.state.environment import SourcePatchTopology

    patch, _ = inputs()
    inventory = jax.tree.map(lambda x: x[None, ...], patch)
    topology = SourcePatchTopology(jnp.array(20), jnp.ones(1, bool),
                                   jnp.ones(1, jnp.int32), jnp.array(0.), jnp.array(.5))
    clock = SimpleNamespace(geometry=SimpleNamespace(nrad=jnp.zeros((2, 3), jnp.int32)))
    old = SimpleNamespace(demography=inventory, patch_topology=topology, land=None, clock=clock)
    changed = inventory._replace(cohorts=inventory.cohorts._replace(
        number=inventory.cohorts.number * .5))
    seen = {}
    sentinel = object()

    def phenology(site, prepared):
        seen['phenology'] = (site, prepared)
        return 'site-day'

    def patch_options(slot, current, prepared, day):
        seen['patch_options'] = (slot, current, prepared, day)
        return {}

    def advance(site, prepared, day, options, **keywords):
        seen['advance'] = (site, prepared, day, options, keywords)
        return SimpleNamespace(demography=changed,
            patch_topology=topology._replace(spread=jnp.array(.55)),
            plants=None, valid=jnp.array(True))

    monkeypatch.setattr(example, 'advance_tropical_demographic_day', advance)
    monkeypatch.setattr(example.host, 'finish_clocked_record',
        lambda *args, **options: (options['patch'], options['spread'], options['strata']))
    monkeypatch.setattr(example, 'advance_source_record',
        lambda initial, tod, physics, dynamics, optics, *args, **kwargs:
            optics(old, None, dynamics(old, None)))

    config = SimpleNamespace(phenology=phenology, patch_options=patch_options,
        site_area=1., create_patch=sentinel, transfer=sentinel, cleanup=sentinel,
        cohort_fusion=sentinel, canopy_update=sentinel,
        litter_boundary={'grid': sentinel}, structure_options={'mode': sentinel})
    updated, spread, strata = example.advance_environmental_source_record(
        SimpleNamespace(site=old), None, None, True, 1800., 1,
        None, None, None, source_snow=None, non_aquifer_parameters=None,
        perched_parameters=None, daily_demography=config)

    site, prepared, day, options, keywords = seen['advance']
    assert site is old and prepared is None and day == 'site-day' and options is patch_options
    assert seen['phenology'] == (old, None)
    assert keywords == dict(site_area=1., create_patch=sentinel, transfer=sentinel,
        cleanup=sentinel, cohort_fusion=sentinel, canopy_update=sentinel,
        litter_boundary={'grid': sentinel}, structure_options={'mode': sentinel})
    np.testing.assert_array_equal(updated.cohorts.number, patch.cohorts.number * .5)
    assert spread == .55 and strata == 2


def test_archived_panama_forcing_reaches_the_coupled_driver(tmp_path):
    from gpu_ctsm.driver.cheng_config import build_replay_inputs, load_config
    from gpu_ctsm.driver.cheng_records import cheng_record_chunk
    from test_cheng_config import _mapping, _write

    inputs = build_replay_inputs(load_config(_write(tmp_path, _mapping())))
    records = cheng_record_chunk(inputs, inputs.prepare(), 0, 2, coupler="lilac")
    initial, run = configured_setup()
    advance = jax.jit(lambda state, payload: run(state, payload=payload))
    state = initial
    for index in range(2):
        payload = jax.tree.map(lambda x: x[index], records.payload)
        step = advance(state, payload)
        assert step.committed, f'archive record {index + 1}'
        assert abs(step.record.interval.water_residual) < 1e-7
        assert abs(step.record.interval.energy_residual) < 1e-4
        assert abs(step.biogeochemistry.carbon_residual) < 1e-8
        assert abs(step.biogeochemistry.nitrogen_residual) < 1e-8
        state = step.checkpoint
    assert state.site.clock.step == 2
