"""Compile ordinary-soil SwensonLawrence2012 cover/history expressions."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SnowCoverFractionSwensonLawrence2012Mod.F90'

def main():
    source=SOURCE.read_text()
    a=source.index('    do fc = 1, num_c')
    first=source[a:source.index('    call this%CalcFracSnoFluxes',a)]
    first=re.sub(r'this%FracSnowDuringMelt\( &.*?int_snow\(c\)\)', 'fraction_melt(h2osno_total(c),int_snow(c))',first,flags=re.S)
    a=source.index('    do fc = 1, num_c',source.index('    ! Update snow_depth'))
    depth=source[a:source.index('    end associate',a)]
    a=source.index('    do fc = 1, num_c',source.index('  subroutine AddNewsnowToIntsnow'))
    history=source[a:source.index('  end subroutine AddNewsnowToIntsnow',a)]
    a=source.index('    int_snow_limited =')
    melt=source[a:source.index('  end function FracSnowDuringMelt',a)]
    def params(s):
        return s.replace('this%accum_factor','accum_factor').replace('this%n_melt','n_melt').replace('this%int_snow_max','int_snow_max')
    program="""module reference
implicit none
integer,parameter::r8=kind(1.d0),num_c=1
real(r8),parameter::rpi=acos(-1._r8),accum_factor=.1_r8,n_melt(1)=[2._r8],int_snow_max=100._r8
contains
function fraction_melt(h2osno_total,int_snow) result(frac_sno)
real(r8),intent(in)::h2osno_total,int_snow
real(r8)::frac_sno,int_snow_limited,smr
integer::c=1
"""+params(melt)+"""
end function
subroutine run(i)
integer,intent(in)::i
integer::fc,c,filter_c(1)=[1]
real(r8)::h2osno_total(1),snowmelt(1),int_snow(1),newsnow(1),bifall(1),snow_depth(1)
real(r8)::frac_sno_albedo(1),frac_sno_fluxes(1),z_avg,temp_intsnow
h2osno_total=20._r8
snowmelt=0._r8
int_snow=50._r8
newsnow=0._r8
bifall=100._r8
snow_depth=.2_r8
frac_sno_albedo=.6_r8
frac_sno_fluxes=.6_r8
select case(i)
case(1)
h2osno_total=0._r8
newsnow=5._r8
int_snow=0._r8
case(2)
newsnow=3._r8
case(3)
snowmelt=1._r8
case(4)
snowmelt=1._r8
newsnow=3._r8
case(5)
h2osno_total=0._r8
case(6)
snowmelt=1._r8
int_snow=10._r8
end select
"""+params(first)+"""
frac_sno_fluxes=frac_sno_albedo
"""+params(depth)+params(history)+"""
write(*,'(4(ES26.17E3,1X))')frac_sno_albedo,frac_sno_fluxes,snow_depth,int_snow
end subroutine
end module
program fixture
use reference
implicit none
integer::i
do i=1,6
call run(i)
enddo
end program
"""
    with tempfile.TemporaryDirectory(prefix='ctsm-snow-cover-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),cases=rows)
    path=ROOT/'gpu_ctsm/fixtures/snow_cover_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)
if __name__=='__main__':main()
