"""Compile native patch root/woody publication expressions with explicit inputs."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/FatesSoilBGCFluxMod.F90'


def main():
    source=SOURCE.read_text()
    def block(start,stop):
        a=source.index(start);return source[a:source.index(stop,a)]
    expr=block('                   bc_out%rootfr_pa(ifp,1:bc_in%nlevsoil) =',
        '                   ! (gC/m2/s) root respiration')
    expr+=block('                if( prt_params%woody(pft)==itrue ) then','             end if\n             \n             ccohort =>')
    normalize=block('             if( sum(bc_out%rootfr_pa(ifp,1:bc_in%nlevsoil)) > nearzero) then',
        '             ! RGK: These averages')
    normalize+=block('             if(plant_area>nearzero) then','    \n          end if\n       end if if_notbare')
    replace={'bc_out%rootfr_pa(ifp,1:bc_in%nlevsoil)':'rootfr(:,p)',
        'csite%rootfrac_scr(1:bc_in%nlevsoil)':'roots(:,i)','bc_out%frootc_pa(ifp)':'froot(p)',
        'fnrt_c':'carbon(i)','ccohort%n':'number(i)','cpatch%area':'area(p)',
        'prt_params%woody(pft)':'woody(i)','ccohort%c_area':'crown(i)',
        'bc_out%woody_frac_aere_pa(ifp)':'wfrac(p)'}
    for old,new in replace.items():expr=expr.replace(old,new);normalize=normalize.replace(old,new)
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),itrue=1
real(r8),parameter::nearzero=1.e-30_r8,g_per_kg=1000._r8
real(r8)::roots(4,3),carbon(3),number(3),crown(3),area(2),rootfr(4,2),froot(2),wfrac(2),woody_area,plant_area
integer::i,p,c,woody(3),patch(3)
logical::isnew(3),bare(2)
roots(:,1)=[.1_r8,.2_r8,.3_r8,.4_r8]
roots(:,2)=[.4_r8,.3_r8,.2_r8,.1_r8]
roots(:,3)=[.25_r8,.25_r8,.25_r8,.25_r8]
carbon=[.2_r8,.5_r8,.1_r8];number=[10._r8,2._r8,0._r8]
crown=[5._r8,15._r8,0._r8];area=[100._r8,50._r8]
woody=[1,0,1];patch=[1,1,2]
do c=1,4
isnew=.false.;bare=.false.
if(c==2)isnew(2)=.true.
if(c==3)bare(1)=.true.
if(c==4)isnew=.true.
rootfr=0._r8;froot=0._r8;wfrac=0._r8
do p=1,2
woody_area=0._r8;plant_area=0._r8
if(.not.bare(p))then
do i=1,3
if(patch(i)==p.and..not.isnew(i))then
'''+expr+'''
endif
enddo
'''+normalize+'''
endif
enddo
write(*,'(12(ES26.17E3,1X))')rootfr,froot,wfrac
enddo
end program
'''
    with tempfile.TemporaryDirectory(prefix='fates-patch-roots-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    path=ROOT/'gpu_ctsm/fixtures/fates_patch_roots_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,cases=rows),indent=2)+'\n')
    print(path)


if __name__=='__main__':main()
