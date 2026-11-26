"""Selected CENTURY potential N demand and ordinary single-mineral-N competition.

Nitrification/denitrification, uptake kinetics and soil transport are separate
required processes. Positive mineral demand means immobilization, not release.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .decomposition import DONOR,RECEIVER
from ..state.soil_nitrogen import SoilNitrogenState


class PotentialNitrogen(NamedTuple):
    cn_ratio: jax.Array  # (..., layer, six pools); zero for unused empty litter
    carbon_loss: jax.Array  # (..., layer, eight transitions), gC/m3/s
    mineral_demand: jax.Array  # gN/m3/s, signed
    immobilization: jax.Array  # (..., layer), sum positive demand
    gross_mineralization: jax.Array  # sum negative demand with sign reversed
    valid: jax.Array


class NitrogenCompetition(NamedTuple):
    fraction: jax.Array  # fraction of potential immobilization, fpi
    immobilization: jax.Array  # actual, gN/m3/s
    plant_uptake: jax.Array
    supplement: jax.Array  # external N import for explicit soil carbon-only mode
    limited: jax.Array  # source nlimit 0/1; equality follows the limited branch
    valid: jax.Array


class NitrogenCompetitionWeights(NamedTuple):
    plant_nh4: jax.Array
    decomposer_nh4: jax.Array
    nitrifier: jax.Array
    plant_no3: jax.Array
    decomposer_no3: jax.Array
    denitrifier: jax.Array


class SplitNitrogenCompetition(NamedTuple):
    fraction_nh4: jax.Array
    fraction_no3: jax.Array
    immobilization_nh4: jax.Array
    immobilization_no3: jax.Array
    plant_nh4: jax.Array
    plant_no3: jax.Array
    nitrification: jax.Array
    denitrification: jax.Array
    n2o_nitrification: jax.Array
    n2o_denitrification: jax.Array
    supplement: jax.Array
    limited_nh4: jax.Array
    limited_no3: jax.Array
    valid: jax.Array

    @property
    def fraction(self):return self.fraction_nh4+self.fraction_no3

    @property
    def immobilization(self):return self.immobilization_nh4+self.immobilization_no3

    @property
    def plant_uptake(self):return self.plant_nh4+self.plant_no3


class NitrogenReactionProposal(NamedTuple):
    state_after_reactions: SoilNitrogenState  # organic pools still need concurrent transport
    organic_source_increment: jax.Array  # gN/m3/timestep, input for transport
    donor_transfer: jax.Array  # gN/m3/s, eight transitions
    gaseous_loss: jax.Array  # (...,layer), nitrification N2O plus total denitrification
    residual: jax.Array  # per-layer full N journal, gN/m3
    valid: jax.Array
    flux_valid: jax.Array  # organic source valid for concurrent transport


def potential_nitrogen_demand(carbon,nitrogen,rates,cascade,som_cn_ratio):
    """SoilBiogeochemPotential selected six-pool FATES CENTURY branch.

    Pools use g/m3 with (...,layer,pool) axes. First three litter C:N ratios
    float with measured stocks when N>0; SOM uses the supplied three fixed
    source ratios, even when instantaneous SOM C:N differs. Empty litter's
    unused C:N payload is zero: source leaves it undefined and never reads it.
    Every selected recipient is SOM, so there are no terminal/CWD/MIMICS
    branches in this function. Fresh input flux is absent from this proposal.
    """
    c,n=jnp.broadcast_arrays(jnp.asarray(carbon),jnp.asarray(nitrogen))
    if c.ndim<2 or c.shape[-1]!=6:raise ValueError('layer and six-pool axes required')
    if rates.value.shape[-2:]!=c.shape[-2:] or cascade.path.shape[-2:]!=(c.shape[-2],8):
        raise ValueError('matching pool/layer/transition capacities required')
    som=jnp.asarray(som_cn_ratio)
    if som.shape[-1:]!=(3,):raise ValueError('three fixed SOM C:N ratios required')
    floating=jnp.where(n[...,:3]>0.,c[...,:3]/jnp.where(n[...,:3]>0.,n[...,:3],1.),0.)
    fixed=jnp.broadcast_to(som[...,None,:],c.shape[:-1]+(3,))
    cn=jnp.concatenate((floating,fixed),axis=-1)
    stock=jnp.take(c,DONOR,axis=-1);k=jnp.take(rates.value,DONOR,axis=-1)
    donor_n=jnp.take(n,DONOR,axis=-1)
    donor_cn=jnp.take(cn,DONOR,axis=-1);receiver_cn=jnp.take(cn,RECEIVER,axis=-1)
    enabled=(stock>0.)&(k>0.)
    loss=jnp.where(enabled,stock*k*cascade.path,0.)
    ratio=jnp.where(enabled&(donor_n>0.),receiver_cn/jnp.where(donor_cn>0.,donor_cn,1.),0.)
    demand=jnp.where(enabled,loss*(1.-cascade.respiration-ratio)/jnp.where(receiver_cn>0.,receiver_cn,1.),0.)
    def totals(i,carry):
        immob,gross=carry;value=demand[...,i]
        return jnp.where(value>0.,immob+value,immob),jnp.where(value>0.,gross,gross-value)
    zero=jnp.zeros(c.shape[:-1],dtype=c.dtype)
    immobilization,gross=jax.lax.fori_loop(0,8,totals,(zero,zero))
    valid=(rates.valid&cascade.valid&jnp.all(jnp.isfinite(c)&(c>=0.)&jnp.isfinite(n)&(n>=0.),axis=(-2,-1))
        &jnp.all(jnp.isfinite(som)&(som>0.),axis=-1)
        &jnp.all(jnp.isfinite(rates.value)&(rates.value>=0.),axis=(-2,-1))
        &jnp.all(jnp.isfinite(cascade.path)&(cascade.path>=0.)&(cascade.path<=1.)
            &jnp.isfinite(cascade.respiration)&(cascade.respiration>=0.)&(cascade.respiration<=1.),axis=(-2,-1))
        &jnp.all(jnp.isfinite(demand),axis=(-2,-1))
        &jnp.all(jnp.isfinite(immobilization)&jnp.isfinite(gross),axis=-1))
    return PotentialNitrogen(cn,loss,demand,immobilization,gross,valid)


def nitrogen_competition(mineral_nitrogen,potential_immobilization,plant_demand,timestep,*,carbon_only=False):
    """Ordinary SoilBiogeochemCompetition, without NH4/NO3 split or FUN.

    Available stock gN/m3; demands and returned fluxes gN/m3/s. carbon_only
    explicitly selects the source supplementary-N branch. This flag is a
    separate configuration input; pinned namelist defaults map FATES C12
    to suplnitro=ALL. In FATES C12 the source sets plant
    demand to zero; N-coupled uptake must supply its actual upstream demand.
    This does not spend this step's gross mineralization before source does.
    """
    mineral,immob,plant=jnp.broadcast_arrays(*(jnp.asarray(x) for x in
        (mineral_nitrogen,potential_immobilization,plant_demand)))
    if mineral.ndim<1:raise ValueError('soil-layer axis required')
    dt=jnp.asarray(timestep);safe_dt=jnp.where(dt>0.,dt,1.)[...,None]
    total=plant+immob
    sufficient=total*dt[...,None]<mineral  # strict source inequality
    available=mineral/safe_dt
    limited_immob=jnp.where(total>0.,available*(immob/jnp.where(total>0.,total,1.)),0.)
    limited_fraction=jnp.where(immob>0.,limited_immob/jnp.where(immob>0.,immob,1.),0.)
    carbon_only=jnp.asarray(carbon_only)[...,None]
    supplement=jnp.where(~sufficient&carbon_only,total-available,0.)
    unlimited=sufficient|carbon_only
    fraction=jnp.where(unlimited,1.,limited_fraction)
    actual=jnp.where(unlimited,immob,limited_immob)
    uptake=jnp.where(unlimited,plant,available-limited_immob)
    limited=jnp.where(sufficient,0,1).astype(jnp.int32)
    valid=(jnp.isfinite(dt)&(dt>0.)&jnp.all(jnp.isfinite(mineral)&(mineral>=0.)
        &jnp.isfinite(immob)&(immob>=0.)&jnp.isfinite(plant)&(plant>=0.)
        &jnp.isfinite(fraction)&(fraction>=0.)&(fraction<=1.+1e-14)
        &jnp.isfinite(actual)&(actual>=0.)&jnp.isfinite(uptake)&(uptake>=-1e-14)
        &jnp.isfinite(supplement)&(supplement>=-1e-14),axis=-1))
    return NitrogenCompetition(fraction,actual,uptake,supplement,limited,valid)


def split_nitrogen_competition(ammonium,nitrate,potential_immobilization,plant_demand,
        potential_nitrification,potential_denitrification,n2_n2o_ratio,weights,timestep,*,
        carbon_only=False,nitrification_n2o_fraction=6e-4):
    """CENTURY non-FUN NH4 then NO3 competition, with source supply accounting.

    Stocks gN/m3, demands/outputs gN/m3/s, trailing decomposition-layer axis.
    Nitrification/denitrification potentials and N2/N2O ratio are upstream
    model inputs, not calculated by this competition kernel. Newly nitrified
    NO3 is not available in this step's competition. Supplemental nitrogen
    enters NH4 only. The source nitrification N2O fraction is 6e-4, not the
    commented-out .02 value. This is not the MIMICS or FUN branch.
    """
    nh4,no3,immob,plant,pnit,pden,ratio=jnp.broadcast_arrays(*(jnp.asarray(x) for x in
        (ammonium,nitrate,potential_immobilization,plant_demand,potential_nitrification,
         potential_denitrification,n2_n2o_ratio)))
    if nh4.ndim<1:raise ValueError('decomposition-layer axis required')
    wp4,wd4,wn,wp3,wd3,wd=(jnp.asarray(x)[...,None] for x in weights)
    dt=jnp.asarray(timestep);duration=jnp.where(dt>0.,dt,1.)[...,None]
    available4=nh4/duration;available3=no3/duration
    total4=plant+immob+pnit
    scaled4=plant*wp4+immob*wd4+pnit*wn
    full4=total4*dt[...,None]<nh4
    den4=jnp.where(scaled4>0.,scaled4,1.)
    i4=jnp.where(full4,immob,jnp.where(total4>0.,jnp.minimum(available4*(immob*wd4/den4),immob),0.))
    nit=jnp.where(full4,pnit,jnp.where(total4>0.,jnp.minimum(available4*(pnit*wn/den4),pnit),0.))
    u4=jnp.where(full4,plant,jnp.where(total4>0.,jnp.minimum(available4*(plant*wp4/den4),plant),0.))
    f4=jnp.where(full4,1.,jnp.where(immob>0.,i4/jnp.where(immob>0.,immob,1.),0.))
    left_plant=plant-u4;left_immob=immob-i4
    total3=left_plant+left_immob+pden
    scaled3=left_plant*wp3+left_immob*wd3+pden*wd
    full3=total3*dt[...,None]<no3
    den3=jnp.where(scaled3>0.,scaled3,1.)
    i3=jnp.where(full3,left_immob,jnp.where(total3>0.,jnp.minimum(available3*(left_immob*wd3/den3),left_immob),0.))
    u3=jnp.where(full3,left_plant,jnp.where(total3>0.,jnp.minimum(available3*(left_plant*wp3/den3),left_plant),0.))
    denit=jnp.where(full3,pden,jnp.where(total3>0.,jnp.minimum(available3*(pden*wd/den3),pden),0.))
    f3=jnp.where(full3,1.-f4,jnp.where(immob>0.,i3/jnp.where(immob>0.,immob,1.),0.))
    loss=jnp.asarray(nitrification_n2o_fraction)
    n2o_nit=nit*loss[...,None]
    n2o_denit=denit/(1.+ratio)
    carbon_only=jnp.asarray(carbon_only)[...,None]
    add_microbes=carbon_only&(f3+f4<1.)
    supplement=jnp.where(add_microbes,(immob-i3)-i4,0.)
    f4=jnp.where(add_microbes,1.-f3,f4);i4=jnp.where(add_microbes,immob-i3,i4)
    add_plants=carbon_only&(u3+u4<plant)
    supplement=jnp.where(add_plants,supplement+(plant-u3)-u4,supplement)
    u4=jnp.where(add_plants,plant-u3,u4)
    valid=jnp.isfinite(dt)&(dt>0.)
    for value in (nh4,no3,immob,plant,pnit,pden,ratio,wp4,wd4,wn,wp3,wd3,wd):
        valid=valid&jnp.all(jnp.isfinite(value)&(value>=0.),axis=-1)
    loss=jnp.asarray(nitrification_n2o_fraction)
    valid=(valid&jnp.isfinite(loss)&(loss>=0.)&(loss<=1.)
        &jnp.all(jnp.where(~full4&(total4>0.),scaled4>0.,True)
            &jnp.where(~full3&(total3>0.),scaled3>0.,True),axis=-1)
        &jnp.all((i4+u4+nit<=available4+supplement+1e-14)
            &(i3+u3+denit<=available3+1e-14)&(f3+f4<=1.+1e-14),axis=-1))
    for value in (i4,i3,u4,u3,nit,denit,n2o_nit,n2o_denit,supplement,f4,f3):
        valid=valid&jnp.all(jnp.isfinite(value)&(value>=-1e-14),axis=-1)
    return SplitNitrogenCompetition(f4,f3,i4,i3,u4,u3,nit,denit,n2o_nit,n2o_denit,
        supplement,(~full4).astype(jnp.int32),(~full3).astype(jnp.int32),valid)


def nitrogen_reaction_proposal(state,organic_input_flux,ammonium_input_flux,nitrate_input_flux,
        potential,carbon_flux,competition,timestep,*,nitrification_n2o_fraction=6e-4):
    """Selected actual N transfers and non-FUN split-mineral source updates.

    Inputs gN/m3/s; stock gN/m3. Organic source increments follow the source's
    two passes (all donor removals, then recipient additions). NH4/NO3 updates
    follow SoilBiogeochemNStateUpdate1 order, with explicit external inputs,
    plant uptake, supplement and gas exports. Denitrification N2O is already
    included in total denitrification and must not be counted twice.
    flux_valid certifies finite conserved source increments, not positivity
    of mineral candidates. valid additionally requires nonnegative minerals.
    The complete host can defer only source-sized roundoff to precision control.
    Organic reaction-only candidates still require concurrent vertical
    transport before a full soil commit; mineral leaching is also separate.
    """
    organic=jnp.asarray(state.organic)
    if organic.ndim<2 or organic.shape[-1]!=6:raise ValueError('layer and six-pool organic N axes required')
    shape=organic.shape[:-1];dt=jnp.asarray(timestep);duration=dt[...,None]
    input_n=jnp.broadcast_to(organic_input_flux,organic.shape)
    input4=jnp.broadcast_to(ammonium_input_flux,shape);input3=jnp.broadcast_to(nitrate_input_flux,shape)
    donor_n=jnp.take(organic,DONOR,axis=-1);cn=jnp.take(potential.cn_ratio,DONOR,axis=-1)
    transfer=jnp.where(donor_n>0.,carbon_flux.actual_loss/jnp.where(cn>0.,cn,1.),0.)
    source=input_n*dt[...,None,None]
    def remove(i,source):return source.at[...,DONOR[i]].add(-transfer[...,i]*duration)
    def add(i,source):return source.at[...,RECEIVER[i]].add((transfer[...,i]+carbon_flux.mineral_nitrogen[...,i])*duration)
    source=jax.lax.fori_loop(0,8,remove,source)
    source=jax.lax.fori_loop(0,8,add,source)
    new_organic=organic+source
    nh4=state.ammonium+input4*duration;no3=state.nitrate+input3*duration
    nh4=nh4+potential.gross_mineralization*duration
    nh4=nh4-competition.immobilization_nh4*duration
    no3=no3-competition.immobilization_no3*duration
    nh4=nh4-competition.plant_nh4*duration;no3=no3-competition.plant_no3*duration
    nh4=nh4-competition.nitrification*duration
    loss=jnp.asarray(nitrification_n2o_fraction)
    no3=no3+competition.nitrification*duration*(1.-loss[...,None])
    no3=no3-competition.denitrification*duration
    nh4=nh4+competition.supplement*duration
    candidate=SoilNitrogenState(new_organic,nh4,no3)
    gas=competition.n2o_nitrification+competition.denitrification
    imports=jnp.sum(input_n,axis=-1)+input4+input3+competition.supplement
    exports=competition.plant_uptake+gas
    residual=(jnp.sum(new_organic-organic,axis=-1)+nh4-state.ammonium+no3-state.nitrate
        +(exports-imports)*duration)
    actual_immob=jnp.sum(jnp.where(carbon_flux.mineral_nitrogen>0.,carbon_flux.mineral_nitrogen,0.),axis=-1)
    source_residual=(jnp.sum(source,axis=-1)+nh4-state.ammonium+no3-state.nitrate
        +(exports-imports)*duration)
    flux_valid=(potential.valid&carbon_flux.flux_valid&competition.valid&jnp.isfinite(dt)&(dt>0.)
        &jnp.all(jnp.isfinite(organic)&(organic>=0.)&jnp.isfinite(input_n)&(input_n>=0.)
            &jnp.isfinite(source),axis=(-2,-1))
        &jnp.all(jnp.isfinite(state.ammonium)&(state.ammonium>=0.)&jnp.isfinite(state.nitrate)&(state.nitrate>=0.)
            &jnp.isfinite(input4)&(input4>=0.)&jnp.isfinite(input3)&(input3>=0.)
            &jnp.isfinite(nh4)&jnp.isfinite(no3),axis=-1)
        &jnp.all(jnp.abs(actual_immob-competition.immobilization)<1e-12,axis=-1)
        &jnp.all(jnp.abs(carbon_flux.potential_loss-potential.carbon_loss)<1e-12,axis=(-2,-1))
        &jnp.isfinite(loss)&(loss>=0.)&(loss<=1.)
        &jnp.all(jnp.abs(competition.n2o_nitrification-competition.nitrification*loss[...,None])<1e-14,axis=-1)
        &jnp.all(jnp.isfinite(source_residual)&(jnp.abs(source_residual)<1e-9),axis=-1))
    valid=(flux_valid&carbon_flux.valid&jnp.all((nh4>=0.)&(no3>=0.),axis=-1)
        &jnp.all(jnp.isfinite(new_organic)&(new_organic>=0.),axis=(-2,-1))
        &jnp.all(jnp.isfinite(residual)&(jnp.abs(residual)<1e-9),axis=-1))
    return NitrogenReactionProposal(candidate,source,transfer,gas,residual,valid,flux_valid)
