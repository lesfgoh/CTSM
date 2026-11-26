"""Compile native full canopy_spread with held forward crown allometry."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDCanopyStructureMod.F90'


def main():
    source=SOURCE.read_text();a=source.index('  subroutine canopy_spread(')
    b=source.index('  end subroutine canopy_spread',a)+len('  end subroutine canopy_spread')
    routine=source[a:b]
    program='''module EDTypesMod
integer,parameter::r8=kind(1.d0)
real(r8),parameter::AREA=10._r8
end module
module EDParamsMod
use EDTypesMod
real(r8)::ED_val_canopy_closure_thresh
end module
module native
use EDTypesMod
use EDParamsMod
implicit none
integer,parameter::itrue=1
type params
integer::woody(2)=[1,0]
end type
type(params)::prt_params
type fates_cohort_type
real(r8)::dbh,n,c_area
integer::pft,crowndamage=1,canopy_layer
type(fates_cohort_type),pointer::shorter=>null()
end type
type fates_patch_type
type(fates_cohort_type),pointer::tallest=>null()
type(fates_patch_type),pointer::younger=>null()
end type
type ed_site_type
real(r8)::spread
type(fates_patch_type),pointer::oldest_patch=>null()
end type
contains
subroutine carea_allom(d,n,spread,pft,damage,area)
real(r8)::d,n,spread,area
integer::pft,damage
! Explicit old-spread geometry boundary.
area=d*(.5_r8+.5_r8*spread)*n
end subroutine
'''+routine+'''
end module
program fixture
use native
implicit none
type(ed_site_type)::site
type(fates_patch_type),pointer::patch,previous
type(fates_cohort_type),pointer::cohort,last
integer::c,p,k
real(r8)::initial(6)=[.5_r8,.5_r8,.98_r8,.02_r8,0._r8,1._r8]
real(r8)::threshold(6)=[.375_r8,.374_r8,2._r8,0._r8,2._r8,0._r8]
real(r8)::receipt(6)
do c=1,6
site%spread=initial(c);ED_val_canopy_closure_thresh=threshold(c)
nullify(previous)
do p=1,2
allocate(patch)
if(associated(previous))then
previous%younger=>patch
else
site%oldest_patch=>patch
endif
previous=>patch
nullify(last)
do k=1,3
allocate(cohort)
cohort%dbh=real(p+k,r8);cohort%n=1._r8
cohort%pft=1;if(k==2)cohort%pft=2
cohort%canopy_layer=1;if(k==3)cohort%canopy_layer=2
if(associated(last))then
last%shorter=>cohort
else
patch%tallest=>cohort
endif
last=>cohort
enddo
enddo
call canopy_spread(site)
k=0;patch=>site%oldest_patch
do while(associated(patch))
cohort=>patch%tallest
do while(associated(cohort))
k=k+1;receipt(k)=cohort%c_area
cohort=>cohort%shorter
enddo
patch=>patch%younger
enddo
write(*,'(9(ES26.17E3,1X))')initial(c),threshold(c),site%spread,receipt
enddo
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-canopy-spread-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in l.split()] for l in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==6 and all(len(row)==9 for row in rows)
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        geometry_boundary='c_area=dbh*(0.5+0.5*old_spread)*n; AREA=10; two patches of three cohorts')
    path=ROOT/'gpu_ctsm/fixtures/canopy_spread_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,cases=rows),indent=2)+'\n');print(path)


if __name__=='__main__':main()
