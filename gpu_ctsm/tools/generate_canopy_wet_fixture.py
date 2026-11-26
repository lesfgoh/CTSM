"""Compile the source BulkDiag_FracWet branch with explicit prior diagnostics."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/CanopyHydrologyMod.F90'


def main():
    source=SOURCE.read_text()
    start=source.index('        if (frac_veg_nosno(p) == 1) then\n           h2ocan')
    stop=source.index('     end do\n\n   end subroutine BulkDiag_FracWet',start)
    block=source[start:stop]
    cases=[dict(liquid=0.,snow=0.,lai=1.5,sai=.3,exposed=True,previous=.4),
           dict(liquid=.1,snow=.2,lai=1.5,sai=.3,exposed=True,previous=.1),
           dict(liquid=0.,snow=4.,lai=.4,sai=.2,exposed=True,previous=.2),
           dict(liquid=.2,snow=.3,lai=1.,sai=.2,exposed=False,previous=.6),
           dict(liquid=0.,snow=0.,lai=0.,sai=0.,exposed=False,previous=.9)]
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),p=1
type params_type
real(r8)::liq_canopy_storage_scalar=.1_r8,snow_canopy_storage_scalar=1._r8
real(r8)::maximum_leaf_wetted_fraction=1._r8
end type
type(params_type)::params_inst
integer::frac_veg_nosno(1)
real(r8)::liqcan(1),snocan(1),elai(1),esai(1),fwet(1),fdry(1),fcansno(1),h2ocan,vegt
'''
    for case in cases:
        program+=f"frac_veg_nosno={int(case['exposed'])}\n"
        for key,var in [('liquid','liqcan'),('snow','snocan'),('lai','elai'),('sai','esai'),('previous','fcansno')]:
            program+=f"{var}={case[key]:.17e}_r8\n"
        program+='fwet=-9._r8;fdry=-9._r8\n'+block+"\nwrite(*,'(3(ES26.17E3,1X))') fwet,fdry,fcansno\n"
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-canopy-wet-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        output=subprocess.check_output([str(build/'fixture')],text=True)
    for case,line in zip(cases,output.splitlines()):case['expected']=[float(x) for x in line.split()]
    assert len(output.splitlines())==len(cases)
    payload=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary='Extracted BulkDiag_FracWet branch; supplied prior snow-cover diagnostic and ordinary-land parameters.'),cases=cases)
    path=ROOT/'gpu_ctsm/fixtures/canopy_wet_reference.json'
    path.write_text(json.dumps(payload,indent=2)+'\n');print(path)


if __name__=='__main__':main()
