"""Compile the source bottom-up over-saturation loop in isolation."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SoilWaterMovementMod.F90'


def main():
    source=SOURCE.read_text()
    start=source.index('         ! check for over-saturated layers and move excess upward')
    block=source[start:source.index('         ! check for negative moisture values',start)]
    program="""program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlayers=4
real(r8),parameter::m_to_mm=1000._r8
integer::c,j,i
real(r8)::h2osoi_liq(1,4),eff_porosity(1,4),dz(1,4),over_saturation
c=1
dz(1,:)=[.05_r8,.15_r8,.3_r8,.5_r8]
eff_porosity(1,:)=[.45_r8,.4_r8,.35_r8,.3_r8]
do i=1,4
select case(i)
case(1)
h2osoi_liq(1,:)=[10._r8,20._r8,30._r8,40._r8]
case(2)
h2osoi_liq(1,:)=[10._r8,20._r8,100._r8,200._r8]
case(3)
h2osoi_liq(1,:)=[30._r8,70._r8,130._r8,180._r8]
case(4)
h2osoi_liq(1,:)=[22.5_r8,60._r8,105._r8,150._r8]
end select
"""+block+"""
write(*,'(4(ES26.17E3,1X))')h2osoi_liq(1,:)
enddo
end program
"""
    with tempfile.TemporaryDirectory(prefix='ctsm-saturation-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',
                        'fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in
              subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),
        liquid_before_surface_export=rows)
    path=ROOT/'gpu_ctsm/fixtures/saturation_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
