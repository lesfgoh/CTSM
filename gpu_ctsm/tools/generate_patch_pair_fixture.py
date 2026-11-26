"""Native fuse_2_patches scalar means and complete donor insertion block.

Litter/history producers have independent original-procedure fixtures. This
reference isolates original InsertCohort/pointer moves and patch scalar means.
"""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDPatchDynamicsMod.F90'
PATCH=ROOT/'src/fates/biogeochem/FatesPatchMod.F90'


def statement(source,field):
    lines=source.splitlines();a=next(i for i,l in enumerate(lines) if l.strip().startswith('rp%'+field+' '));b=a
    while lines[b].rstrip().endswith('&'):b+=1
    return '\n'.join(lines[a:b+1])


def main():
    source=SOURCE.read_text();patch=PATCH.read_text();region=source[source.index('  subroutine fuse_2_patches('):source.index('  end subroutine fuse_2_patches')]
    a=patch.index('    subroutine InsertCohort(');b=patch.index('    end subroutine InsertCohort',a)+len('    end subroutine InsertCohort')
    insert=patch[a:b]
    a=region.index('    if(associated(dp%shortest))then');b=region.index('    endif !are there any cohorts?',a)+len('    endif !are there any cohorts?')
    move=region[a:b]
    means='\n'.join(statement(region,f) for f in ('age','age_since_anthro_disturbance','zstar','area'))
    program='''module native
implicit none
integer,parameter::r8=kind(1.d0)
character(*),parameter::sourcefile='patch_pair'
type fates_cohort_type
real(r8)::height,n,c_area,yesterday
integer::identity
type(fates_cohort_type),pointer::shorter=>null(),taller=>null()
end type
type fates_patch_type
real(r8)::area,age,age_since_anthro_disturbance,zstar
type(fates_cohort_type),pointer::tallest=>null(),shortest=>null()
contains
procedure::InsertCohort
procedure::ValidateCohorts=>validate
end type
contains
function errMsg(file,line)result(msg)
character(*)::file
integer::line
character(80)::msg
msg=file
end function
integer function fates_log()
fates_log=6
end function
subroutine endrun(msg,additional_msg)
character(*)::msg
character(*),optional::additional_msg
error stop 'native list failure'
end subroutine
subroutine validate(this)
class(fates_patch_type)::this
end subroutine
'''+insert+'''
subroutine pair(rp,dp)
type(fates_patch_type)::rp,dp
type(fates_cohort_type),pointer::currentCohort,nextc
real(r8)::inv_sum_area
inv_sum_area=1._r8/(dp%area+rp%area)
'''+means+'\n'+move+'''
end subroutine
end module
program fixture
use native
implicit none
type(fates_patch_type)::recipient,donor
type(fates_cohort_type),pointer::node
integer::c,i
real(r8)::rh(3),dh(3)
do c=1,5
nullify(recipient%tallest,recipient%shortest,donor%tallest,donor%shortest)
recipient%area=2._r8;donor%area=3._r8
recipient%age=40._r8;donor%age=10._r8
recipient%age_since_anthro_disturbance=-1.e36_r8;donor%age_since_anthro_disturbance=-1.e36_r8
recipient%zstar=3._r8;donor%zstar=1._r8
rh=[10._r8,5._r8,5._r8];dh=[12._r8,5._r8,5._r8]
if(c==2)then
rh=5._r8;dh=5._r8
endif
if(c/=3.and.c/=5)then
do i=1,3
call add(recipient,i,rh(i),1._r8,real(i,r8))
enddo
endif
if(c/=4.and.c/=5)then
do i=1,3
call add(donor,i+3,dh(i),2._r8,real(i,r8))
enddo
endif
call pair(recipient,donor)
write(*,'(5(ES26.17E3,1X))')real(c,r8),recipient%area,recipient%age,recipient%age_since_anthro_disturbance,recipient%zstar
node=>recipient%tallest
do while(associated(node))
write(*,'(5(ES26.17E3,1X))')real(node%identity,r8),node%n,node%height,node%c_area,node%yesterday
node=>node%shorter
enddo
write(*,*)'END'
enddo
contains
subroutine add(p,id,h,y,n)
type(fates_patch_type)::p
integer::id
real(r8)::h,y,n
type(fates_cohort_type),pointer::cohort
allocate(cohort)
cohort%identity=id;cohort%height=h;cohort%n=n;cohort%yesterday=y;cohort%c_area=real(id,r8)*.1_r8*n
call p%InsertCohort(cohort)
end subroutine
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-patch-pair-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        output=subprocess.check_output([str(build/'fixture')],text=True)
    cases=[]
    for group in output.split('END'):
        if not group.strip():continue
        rows=[[float(x) for x in row.split()] for row in group.strip().splitlines()]
        cases.append(dict(summary=rows[0],cohorts=rows[1:]))
    assert len(cases)==5
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,PATCH)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    path=ROOT/'gpu_ctsm/fixtures/patch_pair_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
