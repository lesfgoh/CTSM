"""Compile original FATES patch NPP expressions with explicit organ receipts."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/FatesSoilBGCFluxMod.F90'


def main():
    source=SOURCE.read_text()
    a=source.index('                agnpp = agnpp +');b=source.index('                if(hlm_use_ch4',a)
    expr=source[a:b].replace('ccohort%n/cpatch%area','number(i)/area(p)').replace('prt_params%allom_agb_frac(pft)','agb(i)')
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0)
integer::i,p,icase,patch(3)=[1,1,2]
real(r8),parameter::days_per_sec=1._r8/86400._r8,g_per_kg=1000._r8,days_per_year=365._r8,sec_per_day=86400._r8
real(r8)::number(3)=[10._r8,20._r8,5._r8],area(2)=[100._r8,50._r8],agb(3)=[.7_r8,.2_r8,.5_r8]
real(r8)::agnpp,bgnpp,result(2,3),leaf_net_alloc,fnrt_net_alloc,sapw_net_alloc,store_net_alloc,struct_net_alloc,repro_net_alloc
logical::isnew(3),bare(2)
do icase=1,4
isnew=.false.
bare=.false.
if(icase==2)isnew(2)=.true.
if(icase==3)bare(2)=.true.
result=0._r8
do p=1,2
agnpp=0._r8
bgnpp=0._r8
if(.not.bare(p))then
do i=1,3
if(patch(i)==p.and..not.isnew(i))then
leaf_net_alloc=.001_r8*i*days_per_sec
fnrt_net_alloc=.002_r8*i*days_per_sec
sapw_net_alloc=.003_r8*i*days_per_sec
store_net_alloc=.004_r8*i*days_per_sec
struct_net_alloc=.005_r8*i*days_per_sec
repro_net_alloc=.006_r8*i*days_per_sec
if(icase==4)leaf_net_alloc=-.02_r8*i*days_per_sec
'''+expr+'''
endif
enddo
result(p,1)=agnpp
result(p,2)=bgnpp
result(p,3)=(bgnpp+agnpp)*days_per_year*sec_per_day
endif
enddo
write(*,'(6(ES26.17E3,1X))')result
enddo
end program
'''
    with tempfile.TemporaryDirectory(prefix='fates-npp-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),cases=rows)
    path=ROOT/'gpu_ctsm/fixtures/fates_npp_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
