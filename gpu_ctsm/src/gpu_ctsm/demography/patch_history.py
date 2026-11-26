"""Typed source patch running histories, including optional TRS memories."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from ..biogeochem.running_summary import initialize_fixed_window,fuse_fixed_window,copy_fixed_window
from ..biogeochem.exponential_summary import initialize_exponential,fuse_exponential,copy_exponential


class TRSHistory(NamedTuple):
    seedling_layer_par: object
    mortality_par: object
    transition_par: object
    moisture_deficit: object
    emergence_smp: object


class PatchHistories(NamedTuple):
    temperature: object
    acclimation: object
    longterm: object
    water_stress: object  # explicit PFT axis
    trs: object = None


class TRSHistoryDefinitions(NamedTuple):
    mortality_par: object
    transition_par: object
    moisture_deficit: object
    emergence_smp: object


class PatchHistoryDefinitions(NamedTuple):
    fixed_day: object
    acclimation: object
    longterm: object
    trs: object = None


class PatchHistoryReceipt(NamedTuple):
    state: PatchHistories
    valid: object


def initialize_patch_histories(definitions,pft_capacity,time_of_day):
    """FatesPatchMod Create history defaults; explicit global cadences required.

    Fixed-day temperature 288.15 K and PFT btran=1 account for current time of
    day. EMA temperature histories start index one, without time-of-day offset.
    Optional TRS histories retain the source 5 MJ/m2/day PAR, zero moisture
    deficit and -26652 mm emergence-SMP defaults. This initializes histories,
    not physical soil, cohort or whole-site biological cold conditions.
    """
    if not isinstance(pft_capacity,int) or pft_capacity<1:raise ValueError('positive static PFT capacity required')
    if jnp.ndim(time_of_day)!=0:raise ValueError('pointwise source time of day required')
    receipts=[]
    def init(value,d,ema=False):
        r=(initialize_exponential(value,d.update_period,period=d.period) if ema else
            initialize_fixed_window(value,d.update_period,period=d.period,offset=time_of_day))
        receipts.append(jnp.all(r.valid&(r.state.definition.count==d.count)))
        return r.state
    t=init(288.15,definitions.fixed_day);a=init(288.15,definitions.acclimation,True)
    long=init(288.15,definitions.longterm,True)
    btran=init(jnp.ones(pft_capacity),definitions.fixed_day)
    trs=None
    if definitions.trs is not None:
        d=definitions.trs
        trs=TRSHistory(init(5.,definitions.fixed_day),init(5.,d.mortality_par,True),
            init(5.,d.transition_par,True),init(jnp.zeros(pft_capacity),d.moisture_deficit,True),
            init(jnp.full(pft_capacity,-26652.),d.emergence_smp,True))
    valid=jnp.all(jnp.stack(receipts))&jnp.isfinite(time_of_day)&(time_of_day>=0.)&(time_of_day<86400.)
    return PatchHistoryReceipt(PatchHistories(t,a,long,btran,trs),valid)


def _transfer(recipient,donor,weight=None):
    if jax.tree.structure(recipient)!=jax.tree.structure(donor):raise ValueError('matching complete patch history structure required')
    receipts=[]
    def apply(a,b,ema=False):
        if weight is None:r=copy_exponential(a,b) if ema else copy_fixed_window(a,b)
        else:r=fuse_exponential(a,b,weight) if ema else fuse_fixed_window(a,b,weight)
        receipts.append(jnp.all(r.valid))
        return r.state
    # Source CopyPatchMeansTimers/fuse_2_patches visit these memories explicitly.
    t=apply(recipient.temperature,donor.temperature)
    a=apply(recipient.acclimation,donor.acclimation,True)
    long=apply(recipient.longterm,donor.longterm,True)
    stress=apply(recipient.water_stress,donor.water_stress)
    trs=None
    if recipient.trs is not None:
        x,y=recipient.trs,donor.trs
        trs=TRSHistory(apply(x.seedling_layer_par,y.seedling_layer_par),
            apply(x.mortality_par,y.mortality_par,True),apply(x.transition_par,y.transition_par,True),
            apply(x.moisture_deficit,y.moisture_deficit,True),apply(x.emergence_smp,y.emergence_smp,True))
    valid=jnp.all(jnp.stack(receipts));proposed=PatchHistories(t,a,long,stress,trs)
    selected=jax.tree.map(lambda a,b:jnp.where(valid,a,b),proposed,recipient)
    return PatchHistoryReceipt(selected,valid)


def copy_patch_histories(recipient,donor):
    """CopyPatchMeansTimers; last contributing donor wins during spawning."""
    return _transfer(recipient,donor)


def fuse_patch_histories(recipient,donor,recipient_weight):
    """fuse_2_patches temporal summaries; fixed/EMA rules remain distinct."""
    if jnp.ndim(recipient_weight)!=0:raise ValueError('pointwise patch area weight required')
    return _transfer(recipient,donor,recipient_weight)


def update_patch_temperature_histories(histories, temperature, *, active=True, water_stress=None):
    """Advance the three native vegetation temperature summaries per record."""
    from ..biogeochem.running_summary import update_fixed_window
    from ..biogeochem.exponential_summary import update_exponential

    active = jnp.asarray(active, bool)
    if jnp.shape(temperature) != jnp.shape(histories.temperature.mean):
        raise ValueError('one vegetation temperature per patch history required')
    safe = jnp.where(active, temperature, 288.15)
    day = update_fixed_window(histories.temperature, safe)
    acclimation = update_exponential(histories.acclimation, safe)
    longterm = update_exponential(histories.longterm, safe)
    valid = jnp.where(active, day.valid & acclimation.valid & longterm.valid
                      & jnp.isfinite(temperature) & (temperature > 0.), True)
    water_history = histories.water_stress
    if water_stress is not None:
        expected = water_history.mean.shape
        if jnp.shape(water_stress) != expected:
            raise ValueError('water stress must match patch and PFT history axes')
        mask = jnp.broadcast_to(active, expected[:-1])[..., None]
        stress = update_fixed_window(water_history, jnp.where(mask, water_stress, 1.))
        # A weighted mean of valid fractions can round outside [0, 1].
        # Preserve the input validity checks and keep the mean in range.
        stress = stress._replace(state=stress.state._replace(
            mean=jnp.clip(stress.state.mean, 0., 1.)))
        stress_valid = stress.valid & (water_stress >= 0.) & (water_stress <= 1.)
        valid = valid & jnp.all(jnp.where(mask, stress_valid, True), axis=-1)
        water_history = jax.tree.map(
            lambda new, old: jnp.where(mask & valid[..., None], new, old),
            stress.state, water_history)

    def select(new, old):
        return jax.tree.map(lambda x, y: jnp.where(active & valid, x, y), new, old)

    selected = histories._replace(
        temperature=select(day.state, histories.temperature),
        acclimation=select(acclimation.state, histories.acclimation),
        longterm=select(longterm.state, histories.longterm),
        water_stress=water_history)
    return PatchHistoryReceipt(selected, jnp.all(valid))
