"""Compile extracted PhaseChangeH2osfc pond-only expressions before snow mixing."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SoilTemperatureMod.F90'

def main():
    s=SOURCE.read_text();section=s[s.index('  subroutine PhaseChangeH2osfc'):s.index('  end subroutine PhaseChangeH2osfc')]
    a=section.index('            tinc =');b=section.index('            z_avg=',a)
    adjust=section[a:b]
    a=section.index('               ! remove ice from h2osfc');b=section.index('               ! update snow depth',a)
    partial=section[a:b]
    a=section.index('               qflx_h2osfc_to_ice(c) = h2osfc(c)/dtime')
    b=section.index('               ! next, determine equilibrium',a)
    complete=section[a:b]
    program="""program fixture
implicit none
integer,parameter::r8=kind(1.d0)
real(r8),parameter::tfrz=273.15_r8,hfus=333700._r8
integer::c,i
real(r8)::h2osfc(1),t_h2osfc(1),frac_h2osfc(1),c_h2osfc(1),dhsdT(1)
real(r8)::hm(1),xm(1),xmf_h2osfc(1),qflx_h2osfc_to_ice(1),tinc,temp1,dtime
c=1
dtime=1800._r8
do i=1,5
h2osfc=2._r8
t_h2osfc=270._r8
frac_h2osfc=1._r8
c_h2osfc=8376._r8
dhsdT=0._r8
if(i==2)t_h2osfc=180._r8
if(i==3)t_h2osfc=280._r8
if(i==4)then
frac_h2osfc=.3_r8
dhsdT=-20._r8
endif
if(i==5)frac_h2osfc=0._r8
xmf_h2osfc=0._r8
qflx_h2osfc_to_ice=0._r8
if(frac_h2osfc(c)>0._r8.and.t_h2osfc(c)<=tfrz)then
"""+adjust+"""
if(temp1>=0._r8)then
"""+partial+"""
else
"""+complete+"""
h2osfc=0._r8
endif
endif
write(*,'(4(ES26.17E3,1X))')h2osfc,qflx_h2osfc_to_ice*dtime,t_h2osfc,xmf_h2osfc
enddo
end program
"""
    with tempfile.TemporaryDirectory(prefix='ctsm-pond-') as d:
        p=Path(d);(p/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=p,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(p/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(s.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()),cases=rows)
    path=ROOT/'gpu_ctsm/fixtures/pond_freezing_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)
if __name__=='__main__':main()
