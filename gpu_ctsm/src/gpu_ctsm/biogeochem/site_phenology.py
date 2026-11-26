"""Pinned EDPhysiologyMod environmental phenology transitions, 365-day host."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .phenology_memory import _ordered_sum,_ordered_mean


class SitePhenologyParameters(NamedTuple):
    cold_a: jax.Array
    cold_b: jax.Array
    cold_c: jax.Array
    chilling_temperature: jax.Array  # degC
    cold_temperature: jax.Array
    minimum_on_days: jax.Array
    cold_day_limit: jax.Array
    habit: jax.Array  # (...,PFT), source 1..4
    drought_threshold: jax.Array  # >=0 liquid volume; <0 suction mm
    moist_threshold: jax.Array  # semi-deciduous wet threshold, same units
    minimum_off_days: jax.Array
    leaf_lifetime: jax.Array  # (...,PFT,physical age), years


class SitePhenologyTransition(NamedTuple):
    state: object
    gdd_threshold: jax.Array
    cold_days: jax.Array  # source local count; site%ncolddays is NOT assigned here
    leaf_lifespan: jax.Array  # NINT(365*min(1,sum(leaf_long)))
    valid: jax.Array


def _elapsed(day,date):
    return day-date+jnp.where(day<date,365,0)


def transition_site_phenology(state,latitude,day_of_year,parameters):
    """Apply source phenology AFTER the daily memory/date proposal.

    No date increment occurs here. Cold conditions are sequential source IFs,
    and drought branches retain their source priority. Environmental cold
    parameters are explicit file inputs, not inferred Botta defaults. This
    function does not apply cohort pool changes or commit a daily trajectory.
    """
    p=parameters
    integers=(day_of_year,state.model_date,state.chilling_days,state.cold_status,state.cold_on_date,
        state.cold_off_date,state.cold_days_on,state.cold_days_off,state.cold_day_count,
        state.drought_status,state.drought_on_date,state.drought_off_date,
        state.drought_days_on,state.drought_days_off,p.habit)
    if any(not jnp.issubdtype(jnp.asarray(x).dtype,jnp.integer) for x in integers):
        raise ValueError('phenology dates, counters, habits and statuses must be integer')
    n=state.elongation.shape[-1]
    if state.temperature_memory.shape[-1:]!=(10,) or state.liquid_memory.shape[-2:]!=(n,10) or state.suction_memory.shape[-2:]!=(n,10):
        raise ValueError('source phenology requires matching ten-day PFT histories')
    if jnp.ndim(p.leaf_lifetime)<2 or jnp.shape(p.leaf_lifetime)[-2]!=n:
        raise ValueError('leaf lifetimes require PFT/age axes')
    batch=jnp.broadcast_shapes(jnp.shape(state.model_date),state.temperature_memory.shape[:-1],
        state.liquid_memory.shape[:-2],state.suction_memory.shape[:-2],jnp.shape(latitude),jnp.shape(day_of_year),
        *(jnp.shape(x) for x in p[:7]),*(jnp.shape(x)[:-1] for x in p[7:11]),jnp.shape(p.leaf_lifetime)[:-2])
    scalar=lambda x:jnp.broadcast_to(jnp.asarray(x),batch)
    vector=lambda x:jnp.broadcast_to(jnp.asarray(x),batch+(n,))
    day=scalar(state.model_date);doy=scalar(day_of_year);lat=scalar(latitude)
    t=jnp.broadcast_to(state.temperature_memory,batch+(10,));today=t[...,0]
    liquid=jnp.broadcast_to(state.liquid_memory,batch+(n,10));suction=jnp.broadcast_to(state.suction_memory,batch+(n,10))
    a,b,c,chill_temp,cold_temp,min_on,cold_limit=[scalar(x) for x in p[:7]]
    cs=scalar(state.cold_status);on=scalar(state.cold_on_date);off=scalar(state.cold_off_date)
    chilling=jnp.where(doy==jnp.where(lat>0.,270,120),0,scalar(state.chilling_days))+(today<chill_temp).astype(jnp.int32)
    threshold=a+b*jnp.exp(c*chilling)
    cold_days=jnp.sum(t<cold_temp[...,None],axis=-1,dtype=jnp.int32)
    gdd=jnp.where(doy==jnp.where(lat>0.,1,181),0.,scalar(state.growing_degree_days))
    gdd=gdd+jnp.where((today>0.)&(cs==1),today,0.)
    autumn=(day>365)&(day>off)&jnp.where(lat>0.,doy>180,doy<181)
    gdd=jnp.where(autumn,0.,gdd)
    days_off=_elapsed(day,off);days_on=_elapsed(day,on)
    turn_on=((cs==0)|(cs==1))&(gdd>threshold)&(days_off>min_on)&(chilling>=1)
    cs=jnp.where(turn_on,2,cs);on=jnp.where(turn_on,day,on)
    days_on=jnp.where(turn_on,0,days_on);gdd=jnp.where(turn_on,0.,gdd)
    turn_off=(cs==2)&(day>10)&(cold_days>cold_limit)&(days_on>min_on)
    cs=jnp.where(turn_off,1,cs);off=jnp.where(turn_off,day,off)
    days_off=jnp.where(turn_off,0,days_off);gdd=jnp.where(turn_off,0.,gdd)
    # Preserve the actual source days-OFF field, despite the lifespan comment.
    never_cold=(cs==2)&(days_off>400)
    cs=jnp.where(never_cold,0,cs);off=jnp.where(never_cold,day,off)
    days_off=jnp.where(never_cold,0,days_off);gdd=jnp.where(never_cold,0.,gdd)
    ds=vector(state.drought_status);don=vector(state.drought_on_date);doff=vector(state.drought_off_date)
    dday=day[...,None];on_days=_elapsed(dday,don);off_days=_elapsed(dday,doff)
    old=vector(state.elongation);habit=vector(p.habit);hard=habit==3;semi=habit==4;stress=hard|semi
    dry=vector(p.drought_threshold);wet=vector(p.moist_threshold);minimum_off=vector(p.minimum_off_days)
    mean_l=_ordered_mean(liquid);mean_s=_ordered_mean(suction)
    dry_safe=jnp.where(stress,dry,0.)
    below=jnp.where(dry_safe>=0.,mean_l<dry_safe,mean_s<dry_safe)
    lifetime=jnp.broadcast_to(p.leaf_lifetime,batch+jnp.shape(p.leaf_lifetime)[-2:])
    years=_ordered_sum(lifetime)
    life_days=365.*jnp.minimum(1.,jnp.where(jnp.isfinite(years),years,0.))
    whole=jnp.floor(life_days)
    lifespan=(whole+(life_days-whole>=.5).astype(life_days.dtype)).astype(jnp.int32)
    is_on=(ds==2)|(ds==3);is_off=(ds==0)|(ds==1)
    h1=is_off&(off_days>minimum_off)&(on_days>=335)&(on_days<=395)&~below
    h2=(ds==1)&(on_days>395)
    h3=(ds==0)&(off_days>30)
    h4=is_on&(on_days>lifespan)
    h5=is_on&(on_days>100)&below
    branch=jnp.where(h1,1,jnp.where(h2,2,jnp.where(h3,3,jnp.where(h4,4,jnp.where(h5,5,0)))))
    branch=jnp.where((dday>10)&hard,branch,0)
    hflush=(branch>=1)&(branch<=3);hshed=branch>=4
    hard_status=jnp.where(branch==1,2,jnp.where((branch==2)|(branch==3),3,jnp.where(branch==4,0,jnp.where(branch==5,1,ds))))
    hard_el=jnp.where(hflush,1.,jnp.where(hshed,0.,old))
    sdry=jnp.where(semi,dry,0.);swet=jnp.where(semi,wet,1.)
    width=jnp.where(swet!=sdry,swet-sdry,1.)
    moisture=jnp.where(sdry>=0.,mean_l,mean_s)
    guess=jnp.clip(.05+.95*(moisture-sdry)/width,0.,1.)
    recent_flush=(old>=.05)&(on_days<=100)
    recent_off=(old<.05)&(off_days<=30)
    prolonged=(old>=.05)&(guess>=.05)&(on_days>lifespan)
    overdue=(old<.05)&(guess<.05)&(on_days>395)
    sb=jnp.where(dday<=10,1,jnp.where(prolonged,2,jnp.where(overdue,3,
        jnp.where(recent_flush&(guess<old),4,jnp.where(recent_off&(guess>.05),5,jnp.where(guess<.05,6,7))))))
    semi_el=jnp.where(sb==1,old,jnp.where(sb==2,0.,jnp.where(sb==3,.05,
        jnp.where(sb==4,old,jnp.where((sb==5)|(sb==6),0.,guess)))))
    semi_status=jnp.where(sb==2,0,jnp.where((sb==3)|(sb==4),3,jnp.where(sb==5,0,
        jnp.where((sb==6)&(old>=.05),1,jnp.where((sb==7)&(old<.05),2,
        jnp.where((sb==7)&(guess<old),4,ds))))))
    sflush=semi&((sb==3)|((sb==7)&(old<.05)))
    sshed=semi&((sb==2)|((sb==6)&(old>=.05)))
    flush=hflush|sflush;shed=hshed|sshed
    new_ds=jnp.where(hard,hard_status,jnp.where(semi,semi_status,2))
    new_el=jnp.where(hard,hard_el,jnp.where(semi,semi_el,jnp.where(habit==1,1.,jnp.where(cs[...,None]==2,1.,0.))))
    new=state._replace(model_date=day,temperature_memory=t,liquid_memory=liquid,suction_memory=suction,
        chilling_days=chilling,growing_degree_days=gdd,cold_status=cs,cold_on_date=on,cold_off_date=off,
        cold_days_on=days_on,cold_days_off=days_off,cold_day_count=scalar(state.cold_day_count),
        drought_status=new_ds,drought_on_date=jnp.where(flush,dday,don),drought_off_date=jnp.where(shed,dday,doff),
        drought_days_on=jnp.where(flush,0,on_days),drought_days_off=jnp.where(shed,0,off_days),elongation=new_el)
    valid=(day>=1)&(doy>=1)&(doy<=365)&jnp.isfinite(lat)&(lat>=-90.)&(lat<=90.)&\
        (state.cold_status>=0)&(state.cold_status<=2)&(state.chilling_days>=0)&\
        jnp.isfinite(state.growing_degree_days)&(state.growing_degree_days>=0.)&\
        jnp.all(jnp.isfinite(t)&(t> -273.15),axis=-1)&\
        jnp.all(jnp.isfinite(liquid)&(liquid>=0.)&(liquid<=1.),axis=(-2,-1))&\
        jnp.all(jnp.isfinite(suction)&(suction<=0.),axis=(-2,-1))&jnp.isfinite(threshold)&\
        jnp.isfinite(min_on)&(min_on>=0.)&jnp.isfinite(cold_limit)&(cold_limit>=0.)
    for value in (a,b,c,chill_temp,cold_temp):valid=valid&jnp.isfinite(value)
    pv=(habit>=1)&(habit<=4)&(ds>=0)&(ds<=4)&jnp.isfinite(old)&(old>=0.)&(old<=1.)&\
        jnp.all(jnp.isfinite(lifetime)&(lifetime>=0.),axis=-1)&\
        jnp.where(stress,jnp.isfinite(dry)&jnp.isfinite(minimum_off)&(minimum_off>=0.),True)&\
        jnp.where(semi,jnp.isfinite(wet)&(wet>dry)&jnp.where(dry>=0.,(wet<=1.)&(dry<=1.),wet<=0.),True)&\
        jnp.isfinite(new_el)&(new_el>=0.)&(new_el<=1.)&(on_days>=0)&(off_days>=0)
    valid=valid&jnp.all(pv,axis=-1)&(days_on>=0)&(days_off>=0)
    return SitePhenologyTransition(new,threshold,cold_days,lifespan,valid)
