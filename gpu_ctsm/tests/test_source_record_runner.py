"""Assembly contracts with controlled BGC callbacks; not full model parity."""
from typing import NamedTuple
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from test_environmental_state import initialized, Clock
from test_clocked_carbon_day import Record, packet
from gpu_ctsm.driver import source_record_runner as runner
from gpu_ctsm.driver.source_carbon_phase import cold_source_carbon_phase
from gpu_ctsm.driver.clocked_carbon_day import initialize_clocked_carbon_day, accumulate_clocked_record
from gpu_ctsm.biogeochem.fates_gas_boundary import cold_respiration_hold
from gpu_ctsm.biogeochem.fates_npp_boundary import cold_patch_npp


class Physical(NamedTuple):
    water: object
    state: object


class EndpointInterval(NamedTuple):
    state: object
    elapsed: object
    water_input: object
    water_loss: object
    energy_input: object
    energy_output: object
    accepted_steps: object
    valid: object
    completed: object
    integrated_rates: object
    endpoint: object


class RF(NamedTuple):
    carbon_litter: object


class Inputs(NamedTuple):
    reaction_forcing: object
    root_respiration_boundary: object = None
    patch_npp_boundary: object = None
    patch_root_boundary: object = None


class SoilGas(NamedTuple):
    soil: object


class Bio(NamedTuple):
    checkpoint: object
    biogeochemistry: object
    committed: object


def setup(monkeypatch, *, bio_valid=True, dynamics_valid=True, optics_valid=True,
        initial_site=None,dynamics_callback=None,root_traits=None,events=None,early_soil=False):
    site=initial_site
    if site is None:
        site=initialized().state
        hold=cold_respiration_hold(2)._replace(initialized=jnp.ones(2,bool))
        site=site._replace(respiration_hold=hold,patch_npp=cold_patch_npp(1),soil_litter_flux=jnp.zeros((3,4)))
    ledger=initialize_clocked_carbon_day(site.land,site.clock,packet().interval.integrated_rates.carbon).ledger
    initial=runner.SourceRecordCheckpoint(site,cold_source_carbon_phase(2,0.,1800.).state,jnp.array(0.),ledger)

    if early_soil:
        initial = initial._replace(biogeochemistry=SoilGas(initial.biogeochemistry))

    def physics(site):
        base=packet().interval
        return EndpointInterval(site.land,*base[1:],Physical(SimpleNamespace(pre_drainage=None) if early_soil else jnp.array(0.),site.land.land))

    def dynamics(site,p):
        if events is not None and early_soil:
            events.append("FATES")
        if dynamics_callback is not None:return dynamics_callback(site,p)
        hold=site.respiration_hold._replace(maintenance=site.respiration_hold.maintenance+1.)
        npp=site.patch_npp._replace(aboveground=site.patch_npp.aboveground+1.,
            annual_sum=site.patch_npp.annual_sum+365.*86400.)
        return runner.SourceDynamicsCandidate(site._replace(land=p.interval.state,
            phenology=site.phenology._replace(model_date=site.phenology.model_date+1),
            respiration_hold=hold,patch_npp=npp,soil_litter_flux=site.soil_litter_flux+1.),jnp.asarray(dynamics_valid))

    def optics(old,interval,daily):
        if events is not None:
            events.append("optics")
        return Record(interval,Clock(old.clock.step+1),jnp.asarray(optics_valid))

    def inputs(old,daily,prepared,record):
        # Deliberately supply NEW litter: assembler must replace it with OLD.
        if early_soil and old is daily:
            return SimpleNamespace(
                reaction_forcing=RF(old.soil_litter_flux),
                gas_forcing=SimpleNamespace(soil=SimpleNamespace(temperature=jnp.zeros(4))),
                soil_parameters=None, mixing_parameters=None, active_layer=None,
                previous_active_layer=None, bedrock_index=None, soluble_nitrate_fraction=None)
        return Inputs(RF(daily.soil_litter_flux))

    def geometry(site):
        if root_traits is not None:
            return runner.demographic_root_geometry(site.demography, 2., jnp.zeros(3), root_traits[0])
        return runner.FatesRootGeometry(jnp.ones(2),1.,jnp.zeros(2),jnp.full((2,4),.25),jnp.zeros(2,bool))

    def propose(old, interval, inputs, **kwargs):
        if events is not None:
            events.append("soil and methane")
        litter = kwargs["soil_receipt"].soil if early_soil else jnp.sum(inputs.reaction_forcing.carbon_litter)
        return (litter
                + jnp.sum(inputs.root_respiration_boundary.value)
                + jnp.sum(inputs.patch_npp_boundary.aboveground))

    def controlled_bio(old, record, inputs, receipt, *, carbon_active=True):
        accumulated = accumulate_clocked_record(old.day, record, active=carbon_active)
        bgc = (SoilGas(old.biogeochemistry.soil + receipt) if early_soil
               else old.biogeochemistry + receipt)
        checkpoint = old._replace(day=accumulated.state, biogeochemistry=bgc)
        return Bio(checkpoint, receipt, accumulated.committed & bio_valid)

    monkeypatch.setattr(runner, 'map_physical_biogeochemical_inputs',
                        lambda interval, inputs, *args, **kwargs: (inputs, True))
    monkeypatch.setattr(runner, 'propose_biogeochemical_record', propose)
    monkeypatch.setattr(runner, 'finish_biogeochemical_record', controlled_bio)
    if early_soil:
        def propose_soil(old, forcing, *args, **kwargs):
            events.append("CENTURY")
            return forcing, jnp.sum(forcing.carbon_litter), True

        monkeypatch.setattr(runner, "pre_drainage_reaction_boundary",
                            lambda pre, grid, hydraulics, forcing, layers: (forcing, None, None, True))
        monkeypatch.setattr(runner, "propose_soil_reaction", propose_soil)
        monkeypatch.setattr(runner, "soil_drainage_boundary", lambda *args: None)
        def leach(*args):
            events.append("leaching")
            return args[-1]
        monkeypatch.setattr(runner, "finish_soil_biogeochemistry", leach)

    def run(state,tod):
        return runner.advance_source_record(state,tod,physics,dynamics,optics,inputs,geometry,None,None,
            supplemental_nitrogen=True,demographic_root_traits=root_traits, early_soil=early_soil)
    return initial,run


def test_shifted_windows_old_litter_new_exports_and_jitted_scan(monkeypatch):
    initial,run=setup(monkeypatch)
    def step(state,i):
        out=run(state,jnp.mod((i+1)*1800.,86400.))
        return out.checkpoint,(out.committed,out.window_ledger.elapsed,out.biogeochemistry)
    final,(valid,elapsed,receipts)=jax.jit(lambda:jax.lax.scan(step,initial,jnp.arange(49)))()
    assert jnp.all(valid)
    assert elapsed[0]==1800. and elapsed[-1]==86400.
    assert final.ledger.elapsed==0. and final.carbon_phase.buffer.elapsed[0]==0.
    assert final.site.clock.step==49 and final.site.phenology.model_date==2
    # First record uses zero OLD litter + NEW NPP=1 + NEW MR=1/year.
    np.testing.assert_allclose(receipts[0],1.+2.*1000./365./86400.)
    # Second daily gate sees OLD litter=1 in 12 pools and NEW NPP=2.
    np.testing.assert_allclose(receipts[-1],14.+4.*1000./365./86400.)


def test_failed_or_duplicate_record_restores_every_checkpoint_field(monkeypatch):
    initial,run=setup(monkeypatch)
    first=run(initial,1800.)
    assert first.committed
    for state,tod in [(initial,3600.),(first.checkpoint,1800.)]:
        out=jax.jit(run)(state,tod)
        assert not out.committed
        jax.tree.map(np.testing.assert_array_equal,out.checkpoint,state)


def test_late_bgc_optics_or_daily_failure_rolls_back_new_exports_and_histories(monkeypatch):
    for kwargs in [dict(bio_valid=False),dict(dynamics_valid=False),dict(optics_valid=False)]:
        initial,run=setup(monkeypatch,**kwargs)
        out=jax.jit(run)(initial,1800.)
        assert not out.committed
        jax.tree.map(np.testing.assert_array_equal,out.checkpoint,initial)


def test_soil_and_methane_proposal_precedes_optics_and_rolls_back(monkeypatch):
    events = []
    initial, run = setup(monkeypatch, optics_valid=False, events=events, early_soil=True)
    out = run(initial, 1800.)
    assert events == ["CENTURY", "leaching", "FATES", "soil and methane", "optics"]
    assert not out.committed
    jax.tree.map(np.testing.assert_array_equal, out.checkpoint, initial)


def test_gradient_reaches_accepted_export_but_not_rejected_history(monkeypatch):
    for valid in [True,False]:
        initial,run=setup(monkeypatch,bio_valid=valid)
        def result(mr):
            site=initial.site._replace(respiration_hold=initial.site.respiration_hold._replace(maintenance=jnp.full(2,mr)))
            return run(initial._replace(site=site),1800.).checkpoint.biogeochemistry
        derivative=jax.jit(jax.grad(result))(jnp.array(.5))
        np.testing.assert_allclose(derivative,2.*1000./365./86400. if valid else 0.,atol=1e-15)


def test_litter_chemical_and_depth_axes_match_century_forcing_even_for_square_arrays(monkeypatch):
    for layers in (3,4):
        initial,run=setup(monkeypatch)
        flux=jnp.arange(3*layers,dtype=jnp.float64).reshape(3,layers)*1e-6
        initial=initial._replace(site=initial.site._replace(soil_litter_flux=flux))
        accept=runner.propose_biogeochemical_record
        observed=[]
        def inspect(old,record,inputs,*args,**kwargs):
            observed.append(inputs.reaction_forcing.carbon_litter)
            return accept(old,record,inputs,*args,**kwargs)
        monkeypatch.setattr(runner,'propose_biogeochemical_record',inspect)
        out=run(initial,1800.)
        assert out.committed
        np.testing.assert_array_equal(observed[0],flux)


def test_demographic_root_respiration_uses_inventory_counts_and_masks_bare_and_new_cohorts():
    from test_patch_pair import inputs
    from test_environmental_state import initialized

    patch, bare = inputs()
    patch = patch._replace(cohorts=patch.cohorts._replace(
        isnew=patch.cohorts.isnew.at[0].set(True)))
    bare = bare._replace(nocomp_label=jnp.array(0, bare.nocomp_label.dtype))
    patches = jax.tree.map(lambda a, b: jnp.stack((a, b)), patch, bare)
    site = initialized().state._replace(demography=patches)
    shape = patches.cohorts.number.shape
    roots = jnp.broadcast_to(jnp.array([.25, .75]), shape + (2,))
    geometry = runner.FatesRootGeometry(None, 5., jnp.full(shape, .4), roots, None)
    export = jax.jit(runner.source_root_respiration)
    out = export(site, geometry)
    assert out.valid
    s = patch.cohorts
    hold = s.memory.respiration
    expected = jnp.sum((hold.maintenance[1:3] + hold.growth[1:3]) * s.number[1:3])
    expected = expected * .6 * 1000. / (365. * 86400. * 5.)
    np.testing.assert_allclose(out.value, expected * roots[0, 0], rtol=2e-15)
    changed = patches._replace(cohorts=patches.cohorts._replace(
        number=patches.cohorts.number.at[0].multiply(2.)))
    doubled = export(site._replace(demography=changed), geometry)
    np.testing.assert_allclose(doubled.value, 2. * out.value, rtol=2e-15)


def test_demographic_root_geometry_remaps_pft_traits_and_rejects_missing_active_pft():
    from test_patch_pair import inputs

    patch, _ = inputs()
    patches = jax.tree.map(lambda x: x[None, ...], patch)
    site = initialized().state._replace(demography=patches)
    fractions = jnp.array([.2, .4, .6])
    profiles = jnp.array([[1., 0.], [.5, .5], [0., 1.]])

    def export(site):
        geometry = runner.demographic_root_geometry(site.demography, patch.area,
                                                     fractions, profiles)
        return runner.source_root_respiration(site, geometry)

    run = jax.jit(export)
    first = run(site)
    assert first.valid
    remapped = patches._replace(cohorts=patches.cohorts._replace(
        pft=patches.cohorts.pft.at[0, 0].set(2)))
    second = run(site._replace(demography=remapped))
    assert second.valid and second.value[0] < first.value[0]
    invalid = remapped._replace(cohorts=remapped.cohorts._replace(
        pft=remapped.cohorts.pft.at[0, 0].set(3)))
    assert not run(site._replace(demography=invalid)).valid


def test_daily_record_publishes_inventory_and_derived_patch_roots_together(monkeypatch):
    from test_patch_pair import inputs
    from gpu_ctsm.biogeochem.fates_patch_boundary import cold_patch_roots

    patch, _ = inputs()
    patch = patch._replace(cohorts=jax.tree.map(lambda x: x[:2], patch.cohorts),
                           canopy=jax.tree.map(lambda x: x[:2], patch.canopy))
    from test_patch_history import definitions
    from gpu_ctsm.demography.patch_history import initialize_patch_histories

    original = definitions()
    half_hour = lambda d: d._replace(update_period=d.update_period / 2., count=d.count * 2)
    defs = original._replace(fixed_day=half_hour(original.fixed_day),
        acclimation=half_hour(original.acclimation), longterm=half_hour(original.longterm))
    history = initialize_patch_histories(defs, 3, 0.).state
    patch = patch._replace(extra={'histories': history})
    inventory = jax.tree.map(lambda x: x[None, ...], patch)
    site = initialized().state._replace(demography=inventory,
        patch_roots=cold_patch_roots(1, 4), patch_npp=cold_patch_npp(1),
        soil_litter_flux=jnp.zeros((3, 4)))
    traits = (jnp.full((3, 4), .25), jnp.ones(3, bool))

    def dynamics(site, prepared):
        patches = site.demography
        changed = patches._replace(cohorts=patches.cohorts._replace(
            number=patches.cohorts.number * .5))
        return runner.SourceDynamicsCandidate(site._replace(
            demography=changed, land=prepared.interval.state,
            phenology=site.phenology._replace(model_date=site.phenology.model_date+1)),
            jnp.array(True))

    initial, run = setup(monkeypatch, initial_site=site,
                         dynamics_callback=dynamics, root_traits=traits)
    out = jax.jit(run)(initial, 1800.)
    assert out.committed
    accepted = out.checkpoint.site
    expected = jnp.sum(patch.cohorts.number * patch.cohorts.plants.carbon.fine_root)
    np.testing.assert_allclose(accepted.patch_roots.fine_root_carbon,
                               [500. * expected / patch.area])
    np.testing.assert_array_equal(accepted.demography.cohorts.number,
                                  inventory.cohorts.number * .5)
    from gpu_ctsm.biogeochem.turnover import carbon_total
    expected_npp = jnp.sum(patch.cohorts.number * carbon_total(
        patch.cohorts.memory.net_allocation)) * .5 * 1000. / (patch.area * 86400.)
    np.testing.assert_allclose(accepted.patch_npp.aboveground + accepted.patch_npp.belowground,
                               [expected_npp], rtol=1e-14)
    np.testing.assert_array_equal(accepted.demography.cohorts.memory.conductance[0],
                                  site.land.auxiliary.conductance)
    held = jax.jit(run)(out.checkpoint, 3600.)
    assert held.committed
    assert accepted.demography.extra['histories'].temperature.index[0] == 1
    assert held.checkpoint.site.demography.extra['histories'].temperature.index[0] == 2
    jax.tree.map(np.testing.assert_array_equal, held.checkpoint.site.patch_roots,
                 accepted.patch_roots)
