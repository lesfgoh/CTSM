"""Compile local vol_eq/zq, perched-water and bedrock constants in isolation."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
PATHS={name:ROOT/path for name,path in dict(movement='src/biogeophys/SoilWaterMovementMod.F90',
    hydrology='src/biogeophys/SoilHydrologyMod.F90',constants='src/main/clm_varcon.F90').items()}


def main():
    source={name:p.read_text() for name,p in PATHS.items()}
    s=source['movement'];a=s.index('      ! calculate the equilibrium water content based on the water table depth')
    b=s.index('      ! Hydraulic conductivity and soil matric potential and their derivatives',a)
    equilibrium=s[a:b]
    s=source['hydrology'];a=s.index('       ! calculate perched water table location',s.index('   subroutine PerchedWaterTable('))
    perched=s[a:s.index('     end associate',a)]
    constants=[]
    for name in ('thk_bedrock','csol_bedrock'):
        constants.append(re.search(r'real\(r8\), public :: '+name+r' = ([^!\n]+)',source['constants']).group(1).strip())
    program='''module fixture_mod
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=4,num_hydrologyc=1
integer::filter_hydrologyc(1)=[1]
real(r8),parameter::tfrz=273.15_r8,denh2o=1000._r8,denice=917._r8
contains
subroutine equilibrium_reference(water_table)
real(r8),intent(in)::water_table
integer::j,c,fc,jwt(1)
real(r8)::zwtmm(1),zimm(1,0:4),watsat(1,4),sucsat(1,4),bsw(1,4),vol_eq(1,5),zq(1,5),smpmin(1)
real(r8)::tempi,temp0,voleq1
zimm(1,:)=[0._r8,50._r8,200._r8,500._r8,1000._r8]
watsat(1,:)=[.45_r8,.4_r8,.35_r8,.5_r8]
sucsat(1,:)=[120._r8,100._r8,200._r8,90._r8]
bsw(1,:)=[4._r8,5._r8,3._r8,4._r8]
zwtmm=1000._r8*water_table
jwt=4
smpmin=-1.e8_r8
vol_eq=-999._r8
zq=-999._r8
do j=1,4
if(water_table*1000._r8<=zimm(1,j))then
jwt=j-1
exit
endif
enddo
'''+equilibrium+'''
write(*,'(10(ES26.17E3,1X))')vol_eq(1,1:4),zq(1,1:4),vol_eq(1,5),zq(1,5)
end subroutine
subroutine perched_reference(icase)
integer,intent(in)::icase
integer::c,k,fc,k_frz,k_perch
real(r8)::zi(1,0:4),z(1,4),dz(1,4),t_soisno(1,4),watsat(1,4),h2osoi_vol(1,4)
real(r8)::h2osoi_liq(1,4),h2osoi_ice(1,4),zwt(1),zwt_perched(1),frost_table(1),s1,s2,m,b
real(r8),parameter::sat_lev=.9
real(r8)::sat(4)
zi(1,:)=[0._r8,.05_r8,.2_r8,.5_r8,1._r8]
z(1,:)=.5_r8*(zi(1,0:3)+zi(1,1:4))
dz(1,:)=zi(1,1:4)-zi(1,0:3)
watsat=.45_r8
sat=[.3_r8,.88_r8,1._r8,1._r8]
zwt=3._r8
select case(icase)
case(1)
t_soisno=280._r8
case(2,3)
t_soisno(1,:)=[280._r8,280._r8,268._r8,268._r8]
if(icase==3)zwt=.1_r8
case(4)
t_soisno(1,:)=[268._r8,268._r8,280._r8,280._r8]
end select
h2osoi_liq(1,:)=merge(sat*watsat(1,:)*dz(1,:)*1000._r8,0._r8,t_soisno(1,:)>tfrz)
h2osoi_ice(1,:)=merge(sat*watsat(1,:)*dz(1,:)*917._r8,0._r8,t_soisno(1,:)<=tfrz)
'''+perched+'''
write(*,'(2(ES26.17E3,1X))')frost_table,zwt_perched
end subroutine
end module
program fixture
use fixture_mod
implicit none
integer::i
real(r8)::tables(6)=[0._r8,.025_r8,.2_r8,.75_r8,1._r8,3._r8]
do i=1,6
call equilibrium_reference(tables(i))
enddo
do i=1,4
call perched_reference(i)
enddo
write(*,'(2(ES26.17E3,1X))')'''+','.join(constants)+'''
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-subsurface-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in l.split()] for l in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in source.items()},
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),
        equilibrium=rows[:6],perched=rows[6:10],bedrock=rows[10])
    path=ROOT/'gpu_ctsm/fixtures/subsurface_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
