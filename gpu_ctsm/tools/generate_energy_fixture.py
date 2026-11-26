"""Compile extracted CTSM transfer/flux/store expressions at fixed aerodynamics.

Source statements are unchanged. The wrapper selects non-biomass storage,
non-hydraulic physics, equal FATES sun/shade resistance and zero temperature
increment for exact nonlinear flux evaluation. Roots use a wrapper's finite-
difference 2x2 Newton solve, not the original host/stability iteration.
"""
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/CanopyFluxesMod.F90'


def cases():
    base=dict(air_temperature=298.15,air_humidity=.012,ground_temperature=299.15,
              ground_humidity=.018,pressure=101325.,air_density=1.18,
              absorbed_shortwave=300.,incoming_longwave=400.,canopy_emissivity=.85,
              ground_emissivity=.96,exposed_lai=1.5,exposed_sai=.3,wet_fraction=0.,
              btran=.8,liquid_water=0.,snow_water=0.,timestep=1800.,
              soil_evaporation_beta=.6,soil_vapor_resistance=100.)
    out=[]
    variants=[('dry',{}),('wet_limited',dict(wet_fraction=.6,liquid_water=.005)),
              ('dew',dict(air_temperature=280.,air_humidity=.012,ground_temperature=278.,
                 ground_humidity=.008,incoming_longwave=280.,absorbed_shortwave=0.,wet_fraction=.2,liquid_water=.02)),
              ('snow',dict(air_temperature=265.,air_humidity=.001,ground_temperature=267.,
                 ground_humidity=.002,incoming_longwave=250.,absorbed_shortwave=40.,snow_water=.01,wet_fraction=.3)),
              ('drought',dict(btran=0.)),('soil_resistance',{})]
    for name,changes in variants:
        inputs=base|changes
        out.append(dict(name=name,inputs=inputs,trial_temperature=303.15 if name not in ('dew','snow') else (278. if name=='dew' else 265.),
            trial_humidity=.015 if name not in ('dew','snow') else (.01 if name=='dew' else .0015),
            stomatal_resistance=250.,soil_evaporation_model='resistance' if name=='soil_resistance' else 'beta',
            undercanopy_stability=name=='dew'))
    return out


def main():
    source=SOURCE.read_text()
    def block(start,end):
        return source[source.index(start):source.index(end,source.index(start))]
    aero=(block('            ram1(p)  =','            ! Use pft parameter')
          +block('            cf  =','            ! Parameterization for variation')
          +block('            w = exp(-(elai(p)+esai(p)))','            if (use_lch4) then'))
    lw=block('         air(p) =   emv(p)','         ! Saturated vapor pressure')
    heat=block('            wta    = 1._r8/rah','            ! internal longwave fluxes')
    dry=block('            if (fdry(p) > 0._r8) then','            ! Calculate canopy conductance for methane')
    reduction=block('            efpot = forc_rho(c)*((elai(p)+esai(p))/rb(p))*(qsatl(p)-qaf(p))','            ! Update conductances for changes in rpp')
    vapor=block('            wtaq    = frac_veg_nosno(p)/raw','            ! Evaporation flux from foliage')
    limit=block('            if ( use_hydrstress ) then\n               ecidif','           !  Update SH and lw_leaf')
    water=block('         if (t_veg(p) > tfrz ) then ! above freezing','      end do\n\n      ! Remove snocan')
    all_blocks=aero+lw+heat+dry+reduction+vapor+limit+water
    arrays=set(re.findall(r'\b([A-Za-z]\w*)\((?:p|c|g)\)',all_blocks))
    arrays.update(['um','ustar','dleaf_patch','temp1','temp2','forc_lwrad','forc_pbot','thm','qg','forc_q','t_veg','t_grnd','liqcan','snocan','fdry','fwet','btran','elai','esai','htop','z0mg','taf','qaf','forc_rho','soilbeta','soilresis','snow_depth','emv','emg','rssun','rssha','laisun','laisha','sa_leaf','sa_stem','sa_internal','t_stem','qsatl','eflx_sh_veg','qflx_tran_veg','qflx_evap_veg','dt_veg','err','sabv'])
    arrays.discard('frac_veg_nosno')
    declaration='real(r8) :: '+','.join(sorted(name+'(1)' for name in arrays))+'\n'
    scalars='w,cf,csoilb,ri,ricsoilc,csoilcn,wta,wtl,wtstem,wtshi,wtg0,wtaq,wtlq,wtsqi,wtgq0,wtgaq,rppdry,rpp,efpot,h2ocan,rdl,snow_depth_c,fsno_dl,elai_dl,dc1,dc2,efsh,ecidif,erre'
    wrapper='''module energy_reference
use shr_kind_mod, only:r8=>shr_kind_r8
use shr_const_mod, only: sb=>SHR_CONST_STEBOL,cpair=>SHR_CONST_CPDAIR,hvap=>SHR_CONST_LATVAP, &
vkc=>SHR_CONST_KARMAN,grav=>SHR_CONST_G,tfrz=>SHR_CONST_TKFRZ
use QSatMod
implicit none
integer,parameter :: p=1,c=1,g=1,above_canopy=1,below_canopy=2
real(r8),parameter :: nu_param=1.5e-5_r8,ria=.5_r8,btran0=1e-10_r8
logical :: use_biomass_heat_storage=.false.,use_hydrstress=.false.,use_undercanopy_stability=.false.,beta_model=.true.
type params_type
real(r8) :: cv=.01_r8,a_coef=13._r8,a_exp=.45_r8,csoilc=.004_r8,lai_dl=.2_r8,z_dl=.05_r8
end type
type(params_type) :: params_inst
integer :: frac_veg_nosno(1)=1
real(r8) :: rah(1,2),raw(1,2),dtime,initial_liquid,initial_snow
'''+declaration+'real(r8) :: '+scalars+'''
contains
logical function do_soilevap_beta()
do_soilevap_beta=beta_model
end function
logical function do_soil_resistance_sl14()
do_soil_resistance_sl14=.not.beta_model
end function
subroutine transfer()
'''+aero+'''
end subroutine
subroutine evaluate(t,q,values)
real(r8),intent(in)::t,q
real(r8),intent(out)::values(14)
real(r8)::mixq,mixt,netlw
liqcan=initial_liquid
snocan=initial_snow
t_veg=t
qaf=q
delq=qg-qaf
call QSat(t,forc_pbot(1),qsatl(1))
sa_leaf=elai+esai
sa_stem=0._r8
sa_internal=0._r8
t_stem=t
fdry=(1._r8-fwet)*elai/(elai+esai)
laisun=.4_r8*elai
laisha=.6_r8*elai
'''+lw+heat+dry+reduction+vapor+'''
mixt=wtg0*t_grnd(1)+wta0(1)*thm(1)+wtl0(1)*t
mixq=wtlq0(1)*qsatl(1)+wtgq0*qg(1)+forc_q(1)*wtaq0(1)
efpot=forc_rho(1)*((elai(1)+esai(1))/rb(1))*(wtgaq*qsatl(1)-wtgq0*qg(1)-wtaq0(1)*forc_q(1))
qflx_evap_veg=rpp*efpot
dt_veg=0._r8
err=0._r8
erre=0._r8
'''+limit+'''
netlw=air(1)+bir(1)*t**4+cir(1)*t_grnd(1)**4
'''+water+'''
values=[netlw,eflx_sh_veg(1),hvap*qflx_evap_veg(1),qflx_evap_veg(1),qflx_tran_veg(1), &
qflx_evap_veg(1)-qflx_tran_veg(1),mixt,mixq,q-mixq,sabv(1)+netlw-eflx_sh_veg(1)-hvap*qflx_evap_veg(1), &
hvap*ecidif,liqcan(1),snocan(1),rdl]
end subroutine
end module
'''
    program='''program fixtures
use energy_reference
implicit none
real(r8)::v(14),vp(14),vm(14),t,q,a,b,cc,d,det,dt,dq,eps=1e-4_r8
integer::k
'''
    mapping=dict(air_temperature='thm',air_humidity='forc_q',ground_temperature='t_grnd',ground_humidity='qg',pressure='forc_pbot',air_density='forc_rho',absorbed_shortwave='sabv',incoming_longwave='forc_lwrad',canopy_emissivity='emv',ground_emissivity='emg',exposed_lai='elai',exposed_sai='esai',wet_fraction='fwet',btran='btran',liquid_water='initial_liquid',snow_water='initial_snow',timestep='dtime',soil_evaporation_beta='soilbeta',soil_vapor_resistance='soilresis')
    for case in cases():
        for name,var in mapping.items():
            program+=f'{var}={case["inputs"][name]:.17e}_r8\n'
        program+='''um=3._r8
ustar=.3_r8
temp1=.1_r8
temp2=.12_r8
dleaf_patch=.04_r8
htop=20._r8
z0mg=.01_r8
taf=298.15_r8
snow_depth=0._r8
'''
        program+=f'use_undercanopy_stability={".true." if case["undercanopy_stability"] else ".false."}\n'
        program+=f'beta_model={".true." if case["soil_evaporation_model"]=="beta" else ".false."}\n'
        program+='call transfer()\n'
        program+="write(*,'(7(ES26.17E3,1X))') rb,rah(1,1),raw(1,1),rah(1,2),raw(1,2),uaf,0._r8\n"
        program+='rssun=250._r8\nrssha=250._r8\n'
        program+=f'call evaluate({case["trial_temperature"]:.17e}_r8,{case["trial_humidity"]:.17e}_r8,v)\n'
        program+="write(*,'(14(ES26.17E3,1X))') v\n"
        program+='t=thm(1)\nq=.5_r8*(forc_q(1)+qg(1))\n'
        program+='''do k=1,100
call evaluate(t,q,v)
if(abs(v(10))<1e-8_r8.and.abs(v(9))<1e-12_r8)exit
call evaluate(t+eps,q,vp)
call evaluate(t-eps,q,vm)
a=(vp(10)-vm(10))/(2*eps)
cc=(vp(9)-vm(9))/(2*eps)
call evaluate(t,q+eps/1000._r8,vp)
call evaluate(t,q-eps/1000._r8,vm)
b=(vp(10)-vm(10))/(2*eps/1000._r8)
d=(vp(9)-vm(9))/(2*eps/1000._r8)
det=a*d-b*cc
dt=(-v(10)*d+b*v(9))/det
dq=(-a*v(9)+cc*v(10))/det
t=t+max(-2._r8,min(2._r8,dt))
q=q+max(-.002_r8,min(.002_r8,dq))
enddo
call evaluate(t,q,v)
write(*,'(16(ES26.17E3,1X))') t,q,v
'''
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-energy-') as directory:
        build=Path(directory)
        files=[ROOT/'tools/mksurfdata_esmf/src/shr_kind_mod.F90',ROOT/'tools/mksurfdata_esmf/src/shr_const_mod.F90',ROOT/'src/biogeophys/QSatMod.F90']
        for path in files:
            (build/path.name).write_text(path.read_text())
        (build/'fixture.F90').write_text(wrapper+program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',*[p.name for p in files],'fixture.F90','-o','fixture'],cwd=build,check=True)
        lines=iter(subprocess.check_output([str(build/'fixture')],text=True).splitlines())
    payload=[]
    names=['net_longwave','sensible_heat','latent_heat','evaporation','transpiration','wet_evaporation','mixed_air_temperature','mixed_air_humidity','humidity_residual','energy_residual','sensible_limit_correction','liquid','snow','litter_resistance']
    for case in cases():
        transfer=[float(x) for x in next(lines).split()]
        trial=[float(x) for x in next(lines).split()]
        root=[float(x) for x in next(lines).split()]
        payload.append(case|dict(transfer=transfer[:6],expected=dict(zip(names,trial)),root=dict(temperature=root[0],humidity=root[1],expected=dict(zip(names,root[2:])))))
    path=ROOT/'gpu_ctsm/fixtures/energy_reference.json'
    path.write_text(json.dumps(dict(metadata=dict(ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),source_sha256=hashlib.sha256(source.encode()).hexdigest(),compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],scope='extracted nonlinear flux expressions, fixed transfer, wrapper finite-difference roots'),cases=payload),indent=2)+'\n')
    print(path)


if __name__=='__main__':
    main()
