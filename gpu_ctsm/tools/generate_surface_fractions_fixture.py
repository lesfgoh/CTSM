"""Compile BulkDiag_FracH2oSfc area/overlap expressions from the pinned host."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SurfaceWaterMod.F90'

def main():
    source=SOURCE.read_text()
    start=source.index('    ! arbitrary lower limit on h2osfc')
    block=source[start:source.index('  end subroutine BulkDiag_FracH2oSfc',start)]
    program="""program fixture
implicit none
integer,parameter::r8=kind(1.d0),num_soilc=1
real(r8),parameter::shr_const_pi=acos(-1._r8)
integer::f,c,l,i,filter_soilc(1)=[1]
real(r8)::h2osfc(1),micro_sigma(1),h2osno_total(1),frac_sno_albedo(1),frac_sno_fluxes(1)
real(r8)::frac_h2osfc(1),frac_h2osfc_nosnow(1),qflx_too_small_h2osfc_to_soil(1)
real(r8)::min_h2osfc,d,sigma,fd,dfdd,f_overlap,dtime
dtime=1800._r8
do i=1,7
micro_sigma=.05_r8
h2osfc=2._r8
h2osno_total=0._r8
frac_sno_albedo=0._r8
frac_sno_fluxes=0._r8
select case(i)
case(2)
h2osfc=0._r8
case(3)
h2osfc=1.e-9_r8
case(4)
h2osfc=100._r8
h2osno_total=20._r8
frac_sno_albedo=.8_r8
frac_sno_fluxes=.8_r8
case(5)
h2osfc=.01_r8
h2osno_total=20._r8
frac_sno_albedo=1._r8
frac_sno_fluxes=1._r8
case(6)
h2osfc=20._r8
h2osno_total=20._r8
frac_sno_albedo=.2_r8
frac_sno_fluxes=.2_r8
case(7)
h2osfc=1.e-7_r8
end select
"""+block+"""
write(*,'(5(ES26.17E3,1X))')frac_h2osfc,frac_h2osfc_nosnow,frac_sno_albedo,frac_sno_fluxes,qflx_too_small_h2osfc_to_soil
enddo
end program
"""
    with tempfile.TemporaryDirectory(prefix='ctsm-fractions-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(erf_backend='gfortran intrinsic erf; host shr_spfn_erf wrapper not linked',source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),cases=rows)
    path=ROOT/'gpu_ctsm/fixtures/surface_fractions_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)
if __name__=='__main__':main()
