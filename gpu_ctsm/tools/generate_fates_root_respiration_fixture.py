"""Compile original FATES root_resp export with original constants."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/FatesSoilBGCFluxMod.F90'
CONSTANTS=ROOT/'src/fates/main/FatesConstantsMod.F90'


def main():
    text=SOURCE.read_text();constants=CONSTANTS.read_text()
    start=text.index('                   bc_out%root_resp(1:bc_in%nlevsoil) =')
    statement=text[start:text.index('\n\n',start)]
    for a,b in {'bc_out%root_resp(1:bc_in%nlevsoil)':'root_resp(:)',
        'ccohort%resp_m_acc_hold':'mr(i)','ccohort%resp_g_acc_hold':'gr(i)',
        'ccohort%n':'number(i)','prt_params%allom_agb_frac(pft)':'agb(i)',
        'csite%rootfrac_scr(1:bc_in%nlevsoil)':'root_fraction(i,:)'}.items():statement=statement.replace(a,b)
    declarations='\n'.join('real(r8),parameter::'+name+'='+re.search(r'\b'+name+r'\s*=\s*([^!\n]+)',constants).group(1).strip()
        for name in ['years_per_day','days_per_sec','g_per_kg'])
    program='''program fixture
implicit none
integer,parameter::fates_r8=kind(1.d0),r8=fates_r8
integer::i,icase
real(r8)::mr(2),gr(2),number(2),agb(2),root_fraction(2,3),root_resp(3),area_inv
logical::isnew(2)
'''+declarations+'''
mr=[3.65_r8,7.3_r8]
gr=[1.825_r8,.365_r8]
number=[10._r8,20._r8]
agb=[.7_r8,.2_r8]
root_fraction(1,:)=[.5_r8,.3_r8,.2_r8]
root_fraction(2,:)=[.1_r8,.2_r8,.7_r8]
do icase=1,4
root_resp=0._r8
area_inv=.01_r8
isnew=.false.
if(icase==2)isnew(2)=.true.
if(icase==3)isnew=.true.
if(icase==4)area_inv=.005_r8
do i=1,2
if(.not.isnew(i))then
'''+statement+'''
endif
enddo
write(*,'(3(ES26.17E3,1X))')root_resp
enddo
end program
'''
    with tempfile.TemporaryDirectory(prefix='fates-root-resp-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(text.encode()).hexdigest(),
        constants_sha256=hashlib.sha256(constants.encode()).hexdigest(),
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),cases=rows)
    path=ROOT/'gpu_ctsm/fixtures/fates_root_respiration_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
