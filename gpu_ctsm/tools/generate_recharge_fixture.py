"""Compile the pinned CH compute_qcharge and WaterTable QCHARGE branches."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
PATHS={k:ROOT/'src/biogeophys'/v for k,v in dict(
    movement='SoilWaterMovementMod.F90',hydrology='SoilHydrologyMod.F90',
    retention='SoilWaterRetentionCurveClappHornberg1978Mod.F90').items()}


def main():
    source={k:p.read_text() for k,p in PATHS.items()}
    s=source['movement'];a=s.index('      ! compute flux of water to aquifer',s.index('   subroutine compute_qcharge('))
    flux=s[a:s.index('    end associate',a)]
    hk=re.search(r'^    hk=([^\n]+)',source['retention'],re.M).group(1)
    for old,new in [('imped','imped(c,jwt+1)'),('hksat','hksat(c,jwt+1)'),('bsw','bsw(c,jwt+1)'),('s','s1')]:
        hk=re.sub(r'\b'+old+r'\b',new,hk)
    flux=re.sub(r'call soil_water_retention_curve%soil_hk\(c, jwt\+1, s1, &\s*imped\(c,jwt\+1\), soilstate_inst, ka\)',
                'ka='+hk,flux)
    s=source['hydrology'];a=s.index('       ! The layer index of the first unsaturated layer',s.index('   subroutine WaterTable('))
    table=s[a:s.index('       !==  BASEFLOW',a)]
    table=table.replace('params_inst%aq_sp_yield_min','yield_min')
    declarations="""integer,parameter::r8=kind(1.d0),nlevsoi=4,num_hydrologyc=1
real(r8),parameter::m_to_mm=1000._r8
integer::filter_hydrologyc(1)=[1],c,fc,j
real(r8)::zi(1,0:4),z(1,4),watsat(1,4),hksat(1,4),sucsat(1,4),bsw(1,4)
real(r8)::zwt(1),qcharge(1),wa(1),dtime
"""
    initialization="""zi(1,:)=[0._r8,.05_r8,.2_r8,.5_r8,1._r8]
z(1,:)=.5_r8*(zi(1,0:3)+zi(1,1:4))
watsat(1,:)=[.45_r8,.4_r8,.35_r8,.5_r8]
hksat(1,:)=[.002_r8,.003_r8,.001_r8,.004_r8]
sucsat(1,:)=[120._r8,100._r8,200._r8,90._r8]
bsw(1,:)=[4._r8,5._r8,3._r8,4._r8]
dtime=1800._r8
zwt=depth
"""
    program="""module fixture_mod
implicit none
contains
subroutine flux_reference(depth,psi_scale)
"""+declarations+"""
integer::jwt
real(r8),intent(in)::depth,psi_scale
real(r8)::ka,wh_zwt,wh,smp1,s1,smpmin(1),vwc_liq(1,4),smp(1,4),imped(1,4)
"""+initialization+"""
vwc_liq(1,:)=[.3_r8,.35_r8,.3_r8,.45_r8]
smp(1,:)=psi_scale*[-300._r8,-200._r8,-250._r8,-150._r8]
imped(1,:)=[1._r8,.8_r8,.5_r8,1._r8]
smpmin=-1.e8_r8
qcharge=.0007_r8
"""+flux+"""
write(*,'(ES26.17E3)')qcharge
end subroutine
subroutine table_reference(depth,amount)
"""+declarations+"""
integer::jwt(1)
real(r8),intent(in)::depth,amount
real(r8)::rous,s_y,qcharge_tot,qcharge_layer,yield_min
"""+initialization+"""
yield_min=.02_r8
wa=500._r8
qcharge=amount/dtime
"""+table+"""
write(*,'(2(ES26.17E3,1X))')zwt,wa
end subroutine
end module
program fixture
use fixture_mod
implicit none
integer::i
real(kind(1.d0))::depths(6)=[0.d0,.025d0,.2d0,.75d0,1.d0,3.d0]
do i=1,6
call flux_reference(depths(i),1.d0)
enddo
call flux_reference(.025d0,1.d5)
call flux_reference(.025d0,-1.d5)
call table_reference(.4d0,1.d0)
call table_reference(.4d0,-1.d0)
call table_reference(.4d0,30.d0)
call table_reference(.4d0,-80.d0)
call table_reference(3.d0,5.d0)
call table_reference(3.d0,-5.d0)
call table_reference(.025d0,20.d0)
call table_reference(.9d0,-100.d0)
call table_reference(1.001d0,5.d0)
end program
"""
    with tempfile.TemporaryDirectory(prefix='ctsm-recharge-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in source.items()},
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),
        recharge=rows[:8],table=rows[8:])
    path=ROOT/'gpu_ctsm/fixtures/recharge_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
