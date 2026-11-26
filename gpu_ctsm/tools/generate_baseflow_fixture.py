"""Compile extracted non-VIC Drainage storage updates from the pinned host."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SoilHydrologyMod.F90'


def main():
    source=SOURCE.read_text()
    section=source[source.index('   subroutine Drainage('):source.index('   end subroutine Drainage')]
    a=section.index('             ! use analytical expression for aquifer specific yield')
    b=section.index('             !--  water table is below',a)
    yield_code=section[a:b].replace('params_inst%aq_sp_yield_min','yield_min')
    a=section.index('             if(jwt(c) == nlevsoi)',b)
    b=section.index('             else',a)
    deep=section[a:b]
    a=section.index('                      do j = jwt(c)+1, nlevsoi',b)
    b=section.index('                      enddo',a)+len('                      enddo')
    soil=section[a:b].replace('params_inst%aq_sp_yield_min','yield_min')
    a=section.index('                   !--  remove residual rsub_top',b)
    b=section.index('                endif',a)
    residual=section[a:b]
    a=section.index('             zwt(c) = max(0.0_r8')
    clamp=section[a:section.index('\n\n',a)]
    program="""program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=4
integer::c,j,i,jwt(1)
real(r8)::zi(1,0:4),watsat(1,4),sucsat(1,4),bsw(1,4),h2osoi_liq(1,4)
real(r8)::wa(1),zwt(1),rsub_top(1),dtime,rous,s_y,yield_min
real(r8)::aquifer_water_baseline,rsub_top_tot,rsub_top_layer
c=1
zi(1,:)=[0._r8,.05_r8,.2_r8,.5_r8,1._r8]
watsat(1,:)=[.45_r8,.4_r8,.35_r8,.5_r8]
sucsat(1,:)=[120._r8,100._r8,200._r8,90._r8]
bsw(1,:)=[4._r8,5._r8,3._r8,4._r8]
dtime=1800._r8
yield_min=.02_r8
aquifer_water_baseline=500._r8
do i=1,6
h2osoi_liq(1,:)=[20._r8,55._r8,100._r8,240._r8]
wa=500._r8
zwt=.4_r8
rsub_top=.001_r8
select case(i)
case(2)
rsub_top=.1_r8
case(3)
zwt=3._r8
case(4)
zwt=3._r8
wa=550._r8
case(5)
zwt=1._r8
case(6)
rsub_top=0._r8
end select
jwt=nlevsoi
do j=1,nlevsoi
if(zwt(c)<=zi(c,j))then
jwt(c)=j-1
exit
endif
enddo
"""+yield_code+deep+"""
else
rsub_top_tot=-rsub_top(c)*dtime
"""+soil+residual+"""
endif
"""+clamp+"""
write(*,'(6(ES26.17E3,1X))')h2osoi_liq(1,:),wa,zwt
enddo
end program
"""
    with tempfile.TemporaryDirectory(prefix='ctsm-baseflow-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',
                        'fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),cases=rows)
    path=ROOT/'gpu_ctsm/fixtures/baseflow_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
