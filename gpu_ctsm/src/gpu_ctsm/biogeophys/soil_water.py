"""Conservative liquid Richards baseline with local Clapp–Hornberger laws.

This solves backward-Euler mixed-form Darcy flow with optional source zq
modified potential, not the original linearized matrix, saturated-zone or
aquifer redistribution algorithm.
Top/bottom fluxes are explicit. The default rejects oversaturation; an opt-in
raw proposal supports conservative redistribution by the column driver.
Dry-invalid proposals fail. No mass is clipped away.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp

from .soil_hydraulics import SoilHydraulics,hydraulics_valid


def matric_suction(liquid,grid,params,*,minimum_suction=-1e8):
    volume=jnp.asarray(liquid)/(1000.*grid.thickness)
    saturation=jnp.clip(volume/params.porosity,.01,1.)
    return jnp.maximum(minimum_suction,-params.saturated_suction*saturation**(-params.exponent))


def water_fluxes(liquid,grid,params,surface_flux,*,bottom='free_drainage',bottom_flux=0.,minimum_suction=-1e8,ice_mass=0.,ice_exponent=0.,water_table_depth=None,equilibrium_water_table=None):
    """Downward Darcy flux at every face, mm/s = kg/m2/s.

    Interior K uses the source upper-layer parameters and neighboring mean
    saturation. Matric head uses mm and inter-node distance is converted from
    metres. Free drainage is a unit gravity gradient at the bottom.
    """
    water=jnp.asarray(liquid)
    theta=water/(1000.*grid.thickness)
    psi=matric_suction(water,grid,params,minimum_suction=minimum_suction)
    s=jnp.clip((theta[...,:-1]+theta[...,1:])/(params.porosity[...,:-1]+params.porosity[...,1:]),0.,1.)
    if bottom=='water_table':
        if equilibrium_water_table is not None:raise ValueError('water_table uses moisture-form heads, not equilibrium_flow')
        node=jnp.clip(theta/params.porosity,.01,1.)
        s=.5*(node[...,:-1]+node[...,1:])
    ice=jnp.broadcast_to(jnp.asarray(ice_mass),water.shape)
    ice_fraction=jnp.clip(ice/(917.*grid.thickness*params.porosity),0.,1.)
    impedance=10.**(-jnp.asarray(ice_exponent)[...,None]*.5*(ice_fraction[...,:-1]+ice_fraction[...,1:]))
    conductivity=impedance*params.saturated_conductivity[...,:-1]*s**(2.*params.exponent[...,:-1]+3.)
    distance=1000.*jnp.diff(grid.centers)
    interior=conductivity*(1.-jnp.diff(psi,axis=-1)/distance)
    equilibrium=None
    if equilibrium_water_table is not None:
        from .groundwater import water_table_equilibrium
        equilibrium=water_table_equilibrium(grid,params,equilibrium_water_table,minimum_suction=minimum_suction)
        # Source num = diff(smp) - diff(zq), qout = -hk*num/den.
        interior=-conductivity*jnp.diff(psi-equilibrium.matric_potential,axis=-1)/distance
    if bottom=='free_drainage':
        saturation=jnp.clip(theta[...,-1]/params.porosity[...,-1],0.,1.)
        drainage=10.**(-ice_exponent*ice_fraction[...,-1])*params.saturated_conductivity[...,-1]*saturation**(2.*params.exponent[...,-1]+3.)
    elif bottom=='impermeable':drainage=jnp.zeros_like(theta[...,-1])
    elif bottom=='flux':drainage=jnp.broadcast_to(bottom_flux,theta.shape[:-1])
    elif bottom=='water_table':
        if water_table_depth is None:raise ValueError('water_table boundary needs water_table_depth')
        node=jnp.clip(theta[...,-1]/params.porosity[...,-1],.01,1.)
        k=10.**(-ice_exponent*ice_fraction[...,-1])*params.saturated_conductivity[...,-1]*node**(2.*params.exponent[...,-1]+3.)
        gap=jnp.maximum(water_table_depth-grid.centers[-1],1e-6)
        drainage=jnp.where(water_table_depth<=grid.interfaces[-1],0.,
            k*(1.+psi[...,-1]/(1000.*gap)))
    elif bottom=='aquifer':
        if water_table_depth is None:raise ValueError('aquifer boundary needs water_table_depth')
        # Darcy gradient to the water-table CH entry head. Gap conductivity
        # follows the same retention/power law at its midpoint; this is an
        # explicit finite-volume closure, not the host zq linearization.
        gap=jnp.maximum(water_table_depth-grid.centers[-1],1e-6)
        entry=params.saturated_suction[...,-1]
        exponent=params.exponent[...,-1]
        ksat=params.saturated_conductivity[...,-1]
        s=jnp.clip(theta[...,-1]/params.porosity[...,-1],0.,1.)
        klayer=10.**(-ice_exponent*ice_fraction[...,-1])*ksat*s**(2.*exponent+3.)
        kgap=ksat*(entry/(entry+500.*gap))**((2.*exponent+3.)/exponent)
        kface=2.*klayer*kgap/jnp.maximum(klayer+kgap,1e-30)
        drainage=kface*(1.-(-entry-psi[...,-1])/(1000.*gap))
        if equilibrium is not None:
            drainage=kface*(psi[...,-1]-equilibrium.matric_potential[...,-1])/(500.*gap)
    else:raise ValueError('bottom must be free_drainage, impermeable, flux, aquifer or water_table')
    return jnp.concatenate((jnp.broadcast_to(surface_flux,theta.shape[:-1])[...,None],interior,drainage[...,None]),axis=-1)


def _linear_solve(linear_map,y):
    eye=jnp.eye(y.shape[-1],dtype=y.dtype)
    columns=[linear_map(jnp.broadcast_to(e,y.shape)) for e in eye]
    return jnp.linalg.solve(jnp.stack(columns,axis=-1),y[...,None])[...,0]


class SoilWaterStep(NamedTuple):
    liquid: jax.Array
    interface_flux: jax.Array
    layer_residual: jax.Array  # mm water per layer
    water_residual: jax.Array  # mm water, whole column
    iterations: jax.Array
    valid: jax.Array


def richards_step(grid,liquid,params: SoilHydraulics,infiltration,evaporation,root_sink,timestep,*,
                   bottom='free_drainage',bottom_flux=0.,max_iterations=40,tolerance=1e-8,minimum_suction=-1e8,
                   ice_mass=0.,ice_exponent=0.,water_table_depth=None,equilibrium_water_table=None,
                   allow_saturation_excess=False, redistribute_deficit=False):
    """Implicit mass-conserving liquid flow with explicit extraction demands.

    Infiltration is already the soil input after interception/runoff (mm/s),
    evaporation is signed soil-surface loss (negative for dew), and root_sink
    is per-layer nonnegative mm/s. The solver differentiates the converged
    nonlinear root implicitly, including soil properties and boundary fluxes.
    Columns are independent; no snow, phase change, groundwater or lateral flow.
    allow_saturation_excess returns a raw oversaturated proposal for conservative
    upward redistribution by the caller. It does not make that proposal a valid
    physical final store. The default continues to reject saturated overflow.
    redistribute_deficit draws a dry layer's unmet demand from deeper liquid
    and includes the upward transfer in the reported interface flux.
    """
    if max_iterations<1 or tolerance<=0. or minimum_suction>=0.:
        raise ValueError('invalid iteration, tolerance or suction limit')
    old,poro,ksat,psi,b,sink=jnp.broadcast_arrays(liquid,*params,root_sink)
    if old.shape[-1]!=grid.centers.shape[0]:raise ValueError('water/grid layer counts disagree')
    shape=jnp.broadcast_shapes(old.shape[:-1],jnp.shape(infiltration),jnp.shape(evaporation),
                                jnp.shape(timestep),jnp.shape(bottom_flux),jnp.shape(ice_mass)[:-1],
                                jnp.shape(ice_exponent),jnp.shape(water_table_depth) if water_table_depth is not None else (),
                                jnp.shape(equilibrium_water_table) if equilibrium_water_table is not None else ())
    arrays=[jnp.broadcast_to(x,shape+(old.shape[-1],)) for x in (old,poro,ksat,psi,b,sink)]
    old,poro,ksat,psi,b,sink=arrays
    old=old.astype(jnp.result_type(old,1.))
    params=SoilHydraulics(poro,ksat,psi,b)
    ice=jnp.broadcast_to(jnp.asarray(ice_mass),old.shape)
    capacity=1000.*grid.thickness*(poro-ice/(917.*grid.thickness))
    surface=infiltration-evaporation
    dt=jnp.asarray(timestep)[...,None]
    def flux(w):return water_fluxes(w,grid,params,surface,bottom=bottom,bottom_flux=bottom_flux,minimum_suction=minimum_suction,ice_mass=ice,ice_exponent=ice_exponent,water_table_depth=water_table_depth,equilibrium_water_table=equilibrium_water_table)
    def residual(w):
        q=flux(w)
        return w-old-dt*(q[...,:-1]-q[...,1:]-sink)
    def solve(f,guess):
        def body(_,carry):
            w,count=carry
            value,linear=jax.linearize(f,w)
            delta=_linear_solve(linear,-value)
            delta=jnp.clip(delta,-.2*capacity,.2*capacity)
            done=jnp.max(jnp.abs(value),axis=-1)<=tolerance
            norm=jnp.sum((value/capacity)**2,axis=-1)
            def line_search(i,trial):
                candidate=w+delta*(.5**i)
                if not redistribute_deficit: candidate=jnp.maximum(candidate,0.)
                if not allow_saturation_excess:candidate=jnp.minimum(candidate,capacity)
                candidate_norm=jnp.sum((f(candidate)/capacity)**2,axis=-1)
                accepted=trial[1]
                better=(candidate_norm<norm)&~accepted
                return jnp.where(better[...,None],candidate,trial[0]),accepted|better
            proposal,_=jax.lax.fori_loop(0,12,line_search,(w,jnp.zeros(w.shape[:-1],dtype=bool)))
            return jnp.where(done[...,None],w,proposal),count+(~done).astype(w.dtype)
        return jax.lax.fori_loop(0,max_iterations,body,(guess,jnp.zeros(guess.shape[:-1],dtype=guess.dtype)))
    new,iterations=jax.lax.custom_root(residual,old,solve,_linear_solve,has_aux=True)
    q=flux(new);layer_residual=residual(new)
    deficit_supplied=True
    if redistribute_deficit:
        # Transfer unmet extraction upward across each face. Check a
        # residual bottom debit against the same water tolerance as the
        # layer equations below, since the Newton root is approximate.
        def transfer_deficit(debit,amount):
            remainder=amount-debit
            outgoing=jnp.maximum(-remainder,0.)
            return outgoing,(jnp.maximum(remainder,0.),outgoing)
        unpaid,(liquid,transfers)=jax.lax.scan(
            transfer_deficit,jnp.zeros_like(new[...,0]),jnp.moveaxis(new,-1,0))
        new=jnp.moveaxis(liquid,0,-1)
        q=q.at[...,1:-1].add(-jnp.moveaxis(transfers[:-1],0,-1)/dt)
        deficit_supplied=unpaid<=tolerance
        layer_residual=new-old-dt*(q[...,:-1]-q[...,1:]-sink)
    budget=jnp.sum(new-old,axis=-1)-timestep*(surface-q[...,-1]-jnp.sum(sink,axis=-1))
    valid=(grid.valid&hydraulics_valid(params)&jnp.all(jnp.isfinite(ice)&(ice>=0.)&(capacity>0.),axis=-1)
           &jnp.isfinite(ice_exponent)&(ice_exponent>=0.)&jnp.isfinite(timestep)&(timestep>0.)
           &jnp.isfinite(infiltration)&(infiltration>=0.)&jnp.isfinite(evaporation)&jnp.isfinite(bottom_flux)
           &jnp.all(jnp.isfinite(old)&(old>=0.)&(old<=capacity+1e-10),axis=-1)
           &jnp.all(jnp.isfinite(new)&(new>=0.)&((new<=capacity+1e-10)|allow_saturation_excess),axis=-1)
           &jnp.all(jnp.isfinite(sink)&(sink>=0.),axis=-1)
           &jnp.all(jnp.isfinite(layer_residual)&(jnp.abs(layer_residual)<=tolerance),axis=-1)
           &deficit_supplied&(jnp.abs(budget)<=tolerance*old.shape[-1]))
    if bottom=='water_table':valid &= jnp.isfinite(water_table_depth)&(water_table_depth>=0.)
    if bottom=='aquifer':valid &= jnp.isfinite(water_table_depth)&(water_table_depth>=grid.interfaces[-1])
    if equilibrium_water_table is not None:
        from .groundwater import water_table_equilibrium
        valid &= water_table_equilibrium(grid,params,equilibrium_water_table,minimum_suction=minimum_suction).valid
        if bottom=='aquifer':valid &= jnp.abs(water_table_depth-equilibrium_water_table)<1e-10
    return SoilWaterStep(new,q,layer_residual,budget,iterations.astype(jnp.int32),valid)
