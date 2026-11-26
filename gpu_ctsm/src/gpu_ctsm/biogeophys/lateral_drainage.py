"""Pinned SubsurfaceLateralFlow: non-hillslope soil/crop water equations."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .aquifer import specific_yield
from .recharge import _table_layer
from .soil_hydraulics import hydraulics_valid
from ..state.soil import SoilState


class LateralDrainage(NamedTuple):
    soil: SoilState
    water_table_depth: jax.Array
    drainage: jax.Array  # native signed qflx_drain, includes precision credit
    requested: jax.Array  # power-law lateral outflow before bedrock capacity limit
    physical_drainage: jax.Array  # actual withdrawal before precision credit
    surface_water: jax.Array  # soil/crop excess liquid, mm; not automatic runoff
    ice_runoff: jax.Array  # mm/s
    precision_import: jax.Array  # unfunded watmin restoration, mm
    layer_removal: jax.Array  # drainage only, before redistribution/precision
    drainage_enthalpy_flux: jax.Array  # W/m2, physical liquid withdrawal only
    surface_enthalpy: jax.Array  # J/m2, excess liquid at held top temperature
    ice_enthalpy_flux: jax.Array  # W/m2, includes latent energy of exported ice
    precision_enthalpy: jax.Array  # J/m2, explicit numerical water import
    source_energy_change: jax.Array  # J/m2, redistribution at source-held temperatures
    water_residual: jax.Array
    valid: jax.Array


def nonhillslope_lateral_drainage(grid,soil,hydraulics,water_table_depth,bedrock_index,
        effective_porosity,slope_degrees,baseflow_scalar,baseflow_exponent,
        minimum_specific_yield,ice_exponent,ponding_depth,minimum_water,timestep):
    """Source nonurban, nonhillslope, no lateral inflow branch, pointwise.

    Native temperatures are held; this water-only proposal does not invent
    an advected-heat rule. A host must account for energy when coupling it.
    Effective porosity is a held source field, not recomputed after drainage.
    Bedrock is one-based. Source bucket, ice export and watmin borrowing are
    retained, including the unusual bottom donor search and signed drain
    credit for unfunded numerical water. No aquifer fallback is introduced.
    """
    liquid=jnp.asarray(soil.liquid);ice=jnp.asarray(soil.ice);n=liquid.size
    if liquid.ndim!=1 or ice.shape!=liquid.shape or grid.thickness.shape!=(n,):
        raise ValueError('pointwise complete hydrologic grid required')
    eff=jnp.asarray(effective_porosity)
    if eff.shape!=(n,):raise ValueError('explicit held effective porosity required')
    dt=jnp.asarray(timestep);z=jnp.asarray(water_table_depth)
    bed=jnp.clip(jnp.asarray(bedrock_index).astype(jnp.int32),1,n)
    jwt=_table_layer(grid,z)
    ice_fraction=jnp.minimum(1.,jnp.minimum(hydraulics.porosity,ice/(917.*grid.thickness))/hydraulics.porosity)
    active=jnp.arange(n)>=jnp.maximum(jwt-1,0)
    mean=jnp.sum(jnp.where(active,ice_fraction*grid.thickness,0.))/jnp.sum(jnp.where(active,grid.thickness,0.))
    height=jnp.maximum(grid.interfaces[bed]-z,0.)
    power_height=jnp.where(height>0.,jnp.where(height>0.,height,1.)**baseflow_exponent,0.)
    requested=jnp.where(z<=grid.interfaces[bed],10.**(-ice_exponent*mean)*baseflow_scalar
        *jnp.tan(jnp.pi/180.*slope_degrees)*power_height,0.)
    def withdraw(j,carry):
        depth,left,water,removed,done=carry
        sy=specific_yield(depth,hydraulics.porosity[j],hydraulics.saturated_suction[j],hydraulics.exponent[j],minimum_specific_yield)
        use=(j>=jwt)&(j<bed)&~done
        amount=jnp.where(use,jnp.minimum(jnp.maximum(left,-sy*(grid.interfaces[j+1]-depth)*1000.),0.),0.)
        remain=left-amount
        depth=jnp.where(use,jnp.where(remain>=0.,depth-amount/sy/1000.,grid.interfaces[j+1]),depth)
        return depth,remain,water.at[j].add(amount),removed.at[j].set(-amount),done|(use&(remain>=0.))
    z,left,liquid,removed,_=jax.lax.fori_loop(0,n,withdraw,(z,-requested*dt,liquid,jnp.zeros_like(liquid),jnp.array(False)))
    physical=requested+left/dt
    z=jnp.clip(z,0.,80.)
    def bucket(k,water):
        j=n-1-k;capacity=eff[j]*grid.thickness[j]*1000.
        excess=jnp.maximum(water[j]-capacity,0.)
        return water.at[j].set(jnp.minimum(capacity,water[j])).at[j-1].add(excess)
    liquid=jax.lax.fori_loop(0,n-1,bucket,liquid)
    top_capacity=ponding_depth+hydraulics.porosity[0]*grid.thickness[0]*1000.
    surface=jnp.maximum(jnp.maximum(liquid[0]-minimum_water,0.)-jnp.maximum(0.,top_capacity-ice[0]-minimum_water),0.)
    liquid=liquid.at[0].add(-surface)
    ice_export=jnp.maximum(jnp.maximum(ice[0],0.)-jnp.maximum(0.,top_capacity-liquid[0]),0.)
    ice=ice.at[0].set(jnp.minimum(jnp.maximum(0.,top_capacity-liquid[0]),ice[0]))
    def borrow(j,carry):
        water,depth,valid=carry
        deficit=jnp.maximum(minimum_water-water[j],0.)
        needs_depth=(j+1==jwt)&(deficit>0.)
        depth=depth+jnp.where(needs_depth,deficit/jnp.where(needs_depth,eff[j],1.)/1000.,0.)
        return water.at[j].add(deficit).at[j+1].add(-deficit),depth,valid&(~needs_depth|(eff[j]>0.))
    liquid,z,borrow_valid=jax.lax.fori_loop(0,n-1,borrow,(liquid,z,jnp.array(True)))
    deficit=jnp.maximum(minimum_water-liquid[-1],0.)
    def bottom_search(k,carry):
        water,left=carry;j=n-2-k
        available=jnp.maximum(water[j]-minimum_water-left,0.)
        amount=jnp.minimum(available,left)
        return water.at[-1].add(amount).at[j].add(-amount),left-amount
    liquid,imported=jax.lax.fori_loop(0,n-1,bottom_search,(liquid,deficit))
    liquid=liquid.at[-1].add(imported)
    drain=physical-imported/dt
    residual=jnp.sum(liquid+ice-soil.liquid-soil.ice)+surface+ice_export+drain*dt
    # Native water moves without updating temperature. Keep its resulting
    # energy change explicit rather than pretending this is conservative
    # donor-enthalpy mixing. Dry matrix heat cancels because T is held.
    t=jnp.asarray(soil.temperature)-273.15
    drainage_heat=jnp.sum(4188.*removed*t)/dt
    surface_heat=4188.*surface*t[0]
    ice_heat=ice_export*(2117.27*t[0]-333700.)/dt
    precision_heat=4188.*imported*t[-1]
    change=jnp.sum(4188.*(liquid-soil.liquid)*t+(ice-soil.ice)*(2117.27*t-333700.))
    source_heat=change+drainage_heat*dt+surface_heat+ice_heat*dt-precision_heat
    valid=(grid.valid&hydraulics_valid(hydraulics)&borrow_valid
        &jnp.isfinite(water_table_depth)&(water_table_depth>=0.)
        &(bedrock_index>=1)&(bedrock_index<=n)&(bedrock_index==jnp.floor(bedrock_index))
        &jnp.all(jnp.isfinite(eff)&(eff>=0.)&(eff<=hydraulics.porosity))
        &jnp.all(jnp.isfinite(soil.liquid)&(soil.liquid>=0.)&jnp.isfinite(soil.ice)&(soil.ice>=0.)&jnp.isfinite(t)&(soil.temperature>0.))
        &jnp.all(jnp.isfinite(liquid)&(liquid>=0.)&jnp.isfinite(ice)&(ice>=0.))
        &jnp.isfinite(slope_degrees)&(slope_degrees>=0.)&(slope_degrees<90.)
        &jnp.isfinite(baseflow_scalar)&(baseflow_scalar>=0.)&jnp.isfinite(baseflow_exponent)&(baseflow_exponent>0.)
        &jnp.isfinite(minimum_specific_yield)&(minimum_specific_yield>0.)
        &jnp.all(minimum_specific_yield<=hydraulics.porosity)
        &jnp.isfinite(ice_exponent)&(ice_exponent>=0.)&jnp.isfinite(ponding_depth)&(ponding_depth>=0.)
        &jnp.isfinite(minimum_water)&(minimum_water>=0.)&jnp.isfinite(dt)&(dt>0.)
        &jnp.isfinite(z)&jnp.isfinite(source_heat)&jnp.isfinite(residual)&(jnp.abs(residual)<1e-9))
    return LateralDrainage(SoilState(soil.temperature,liquid,ice),z,drain,requested,physical,
        surface,ice_export/dt,imported,removed,drainage_heat,surface_heat,ice_heat,precision_heat,source_heat,residual,valid)
