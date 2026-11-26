"""Compile extracted local interception, infiltration, density and aquifer laws.

Minimal ordinary-land wrappers provide arrays/types. Source scientific
statements are unchanged. Phase and snow/pond routing use separate numerical
conservation tests; this fixture does not claim full model-step parity.
"""
import hashlib
import json
import re
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
PATHS={name:ROOT/'src/biogeophys'/file for name,file in dict(canopy='CanopyHydrologyMod.F90',
    infiltration='InfiltrationExcessRunoffMod.F90',snow='SnowHydrologyMod.F90',soil='SoilHydrologyMod.F90',phase='SoilTemperatureMod.F90').items()}


def main():
    sources={name:path.read_text() for name,path in PATHS.items()}
    def block(name,start,end):
        s=sources[name];i=s.index(start);return s[i:s.index(end,i)]
    fraction=block('canopy','           if (use_clm5_fpi) then','           ! Direct throughfall')
    intercept=block('canopy','           qflx_through_snow(p) = forc_snow(p)','        else\n           ! Note that special landunits')
    excess=block('canopy','        qflx_liqcanfall(p) = 0._r8','     end do\n\n   end subroutine BulkFlux_CanopyExcess')
    unload=block('canopy','        if (frac_veg_nosno(p) == 1 .and. snocan(p) > 0._r8) then','     end do\n\n   end subroutine BulkFlux_SnowUnloading')
    wet=block('canopy','        if (frac_veg_nosno(p) == 1) then\n           h2ocan','     end do\n\n   end subroutine BulkDiag_FracWet')
    cap=block('infiltration','       qinmax_on_unsaturated_area(c) = minval','    end do\n\n    end associate\n\n  end subroutine ComputeQinmaxHksat')
    density=block('snow','       if (forc_t(c) > tfrz + 2._r8) then','    end do\n\n    end associate\n\n  end subroutine NewSnowBulkDensity')
    recharge=block('soil','          rous = watsat(c,nlevsoi) &','             ! try to raise water table').rsplit('          else',1)[0]
    # Keep the below-column body while the wrapper supplies the condition.
    recharge=recharge.replace('          if(jwt(c) == nlevsoi) then','          if(.true.) then')+'          endif\n'
    phase=sources['phase']
    supercool=re.search(r'                     smp = hfus\*\(tfrz-t_soisno\(c,j\)\).*?supercool\(c,j\) = supercool\(c,j\)\*dz\(c,j\)\*1000._r8[^\n]*',phase,re.S).group()
    compaction=block('snow','    compaction_rate = -(burden+wx/2._r8)','\n\n  end function OverburdenCompactionAnderson1976')
    wrapper='''module hydrology_ref
use shr_kind_mod,only:r8=>shr_kind_r8
use shr_const_mod,only:tfrz=>SHR_CONST_TKFRZ
implicit none
type params_type
real(r8)::liq_canopy_storage_scalar=.1_r8,snow_canopy_storage_scalar=1._r8,interception_fraction=.25_r8
real(r8)::snowcan_unload_temp_fact=43200._r8,snowcan_unload_wind_fact=1._r8
real(r8)::maximum_leaf_wetted_fraction=1._r8,e_ice=6._r8,wind_snowcompact_fact=2._r8,aq_sp_yield_min=.05_r8
real(r8)::eta0_anderson=9.e5_r8
end type
type patch_type
integer::column(1)=1,gridcell(1)=1
end type
type(params_type)::params_inst
type(patch_type)::patch
contains
subroutine canopy_reference(model,rain,snow,temp,wind,stored_liquid,stored_snow)
integer,intent(in)::model
real(r8),intent(in)::rain,snow,temp,wind,stored_liquid,stored_snow
integer,parameter::p=1
integer::c,g,frac_veg_nosno(1)=1
logical::use_clm5_fpi,check_point_for_interception_and_excess(1)
real(r8)::elai(1)=1.5_r8,esai(1)=.3_r8,forc_snow(1),qflx_liq_above_canopy(1),forc_t(1),forc_wind(1)
real(r8)::qflx_through_snow(1),qflx_through_liq(1),qflx_intercepted_snow(1),qflx_intercepted_liq(1)
real(r8)::liqcan(1),snocan(1),qflx_liqcanfall(1),qflx_snocanfall(1),liqcanmx,snocanmx
real(r8)::qflx_snotempunload(1),qflx_snowindunload(1),qflx_snow_unload(1)
real(r8)::fwet(1),fdry(1),fcansno(1),fpiliq,fpisnow,h2ocan,vegt,dtime=1800._r8
use_clm5_fpi=model==5
forc_snow=snow
qflx_liq_above_canopy=rain
forc_t=temp
forc_wind=wind
check_point_for_interception_and_excess=(rain+snow)>0._r8
if(check_point_for_interception_and_excess(1))then
'''+fraction+intercept+'''
else
qflx_through_snow=snow
qflx_through_liq=rain
qflx_intercepted_snow=0._r8
qflx_intercepted_liq=0._r8
endif
liqcan=stored_liquid+dtime*qflx_intercepted_liq
snocan=stored_snow+dtime*qflx_intercepted_snow
'''+excess+'''
liqcan=liqcan-dtime*qflx_liqcanfall
snocan=snocan-dtime*qflx_snocanfall
'''+unload+'''
snocan=snocan-dtime*qflx_snow_unload
'''+wet+'''
write(*,'(12(ES26.17E3,1X))')liqcan,snocan,qflx_through_liq+qflx_liqcanfall, &
qflx_through_snow+qflx_snocanfall+qflx_snow_unload,qflx_intercepted_liq,qflx_intercepted_snow, &
qflx_liqcanfall,qflx_snocanfall+qflx_snow_unload,fwet,fdry,fcansno,0._r8
end subroutine
subroutine capacity_reference()
integer,parameter::c=1
real(r8)::icefrac(1,3),hksat(1,3),qinmax_on_unsaturated_area(1)
icefrac(1,:)=[.1_r8,.3_r8,.05_r8]
hksat(1,:)=[.002_r8,.001_r8,.003_r8]
'''+cap+'''
write(*,'(ES26.17E3)')qinmax_on_unsaturated_area(1)
end subroutine
subroutine density_reference()
integer,parameter::c=1,g=1,LoTmpDnsTruncatedAnderson1976=1,LoTmpDnsSlater2017=2
integer::i,new_snow_density
logical::wind_dependent_snow_density
real(r8)::forc_t(1),forc_wind(1)=3._r8,bifall(1),t_for_bifall_degC
real(r8)::temps(4)=[280._r8,270._r8,250._r8,210._r8]
do new_snow_density=1,2
do i=1,4
forc_t=temps(i)
wind_dependent_snow_density=.false.
'''+density+'''
write(*,'(ES26.17E3)')bifall(1)
enddo
enddo
end subroutine
subroutine aquifer_reference()
integer,parameter::c=1,nlevsoi=1
real(r8)::watsat(1,1)=.45_r8,sucsat(1,1)=120._r8,bsw(1,1)=4._r8,zwt(1)=5._r8,wa(1)=500._r8
real(r8)::qcharge(1)=.0001_r8,dtime=1800._r8,rous,rsub,fff=.5_r8,rmax=.001_r8
'''+recharge+'''
rsub=rmax*exp(-fff*zwt(1))
rous=max(watsat(1,1)*(1._r8-(1._r8+1.e3_r8*zwt(1)/sucsat(1,1))**(-1._r8/bsw(1,1))),params_inst%aq_sp_yield_min)
wa=wa-rsub*dtime
zwt=zwt+rsub*dtime/1000._r8/rous
write(*,'(3(ES26.17E3,1X))')wa,zwt,rsub
end subroutine
subroutine supercool_reference()
use shr_const_mod,only:hfus=>SHR_CONST_LATICE,grav=>SHR_CONST_G
integer,parameter::c=1
integer::j
real(r8)::t_soisno(1,3),watsat(1,3)=.45_r8,sucsat(1,3)=120._r8,bsw(1,3)=4._r8,dz(1,3)=.1_r8
real(r8)::smp,supercool(1,3)
t_soisno(1,:)=[272._r8,268._r8,250._r8]
do j=1,3
'''+supercool+'''
enddo
write(*,'(3(ES26.17E3,1X))')min(10._r8,supercool(1,:))
end subroutine
subroutine compaction_reference()
real(r8)::burden,wx,td,bi,compaction_rate,overburden_compress_Tfactor=.08_r8
real(r8),parameter::c2=.023_r8
integer::i
do i=1,3
burden=5._r8*(i-1)
wx=5._r8*i
td=2._r8*i
bi=100._r8*i
'''+compaction+'''
write(*,'(ES26.17E3)')compaction_rate
enddo
end subroutine
end module
program fixture
use hydrology_ref
implicit none
call canopy_reference(5,.01_r8,0._r8,285._r8,3._r8,0._r8,0._r8)
call canopy_reference(4,.001_r8,.002_r8,268._r8,3._r8,.1_r8,.2_r8)
call canopy_reference(5,0._r8,0._r8,275._r8,5._r8,1._r8,1._r8)
call capacity_reference()
call density_reference()
call aquifer_reference()
call supercool_reference()
call compaction_reference()
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-hydrology-') as directory:
        build=Path(directory)
        files=[ROOT/'tools/mksurfdata_esmf/src/shr_kind_mod.F90',ROOT/'tools/mksurfdata_esmf/src/shr_const_mod.F90']
        for file in files:(build/file.name).write_text(file.read_text())
        (build/'fixture.F90').write_text(wrapper)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',*[p.name for p in files],'fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    payload=dict(metadata=dict(source_sha256={name:hashlib.sha256(s.encode()).hexdigest() for name,s in sources.items()},
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),
        interception=rows[:3],infiltration=rows[3][0],fresh_density=[r[0] for r in rows[4:12]],aquifer=rows[12],supercooled_liquid=rows[13],anderson_compaction=[r[0] for r in rows[14:17]])
    path=ROOT/'gpu_ctsm/fixtures/hydrology_reference.json';path.write_text(json.dumps(payload,indent=2)+'\n');print(path)


if __name__=='__main__':main()
