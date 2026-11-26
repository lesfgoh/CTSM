"""Compile original InsertCohort plus selected native creation defaults."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PATCH=ROOT/'src/fates/biogeochem/FatesPatchMod.F90'
COHORT=ROOT/'src/fates/biogeochem/FatesCohortMod.F90'


def main():
    source=PATCH.read_text();cohort=COHORT.read_text()
    a=source.index('    subroutine InsertCohort(')
    b=source.index('    end subroutine InsertCohort',a)+len('    end subroutine InsertCohort')
    insert=source[a:b]
    a=source.index('    subroutine SortCohorts(')
    b=source.index('    end subroutine SortCohorts',a)+len('    end subroutine SortCohorts')
    sort=source[a:b]
    assignments=[]
    regions=[('subroutine ZeroValues(',['g_sb_laweight','year_net_uptake(:)']),
        ('subroutine Init(',['isnew']),('subroutine Create(',['coage','canopy_trim','canopy_layer','crowndamage'])]
    for start,names in regions:
        region=cohort[cohort.index(start):]
        region=region[:region.index('end subroutine')]
        for name in names:
            lines=[line for line in region.splitlines() if line.strip().startswith('this%'+name+' ')
                and '=' in line and not line.strip().startswith('!')]
            assert len(lines)==1,(name,lines)
            assignments.append(lines[0].replace('this%','node%'))
    program='''module native
implicit none
integer,parameter::r8=kind(1.d0)
character(*),parameter::sourcefile='native_insert'
type fates_cohort_type
real(r8)::height,coage,canopy_trim,g_sb_laweight,year_net_uptake(2)
integer::identity,canopy_layer,crowndamage
logical::isnew
type(fates_cohort_type),pointer::taller=>null(),shorter=>null()
end type
type fates_patch_type
type(fates_cohort_type),pointer::shortest=>null(),tallest=>null()
contains
procedure::InsertCohort
procedure::SortCohorts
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
error stop 'native list invariant failed'
end subroutine
'''+insert+'\n'+sort+'''
end module
program fixture
use native
implicit none
type(fates_patch_type)::patch
type(fates_cohort_type),pointer::node,cursor
integer::c,i,old_count,total,old_ids(6),ids(6)
real(r8)::new_height(3),coage,ctrim
integer::clayer,crowndamage
coage=0._r8;ctrim=.8_r8;clayer=2;crowndamage=1
do c=1,6
nullify(patch%shortest,patch%tallest)
if(c/=2)then
call add(10._r8,1)
call add(5._r8,2)
call add(5._r8,3)
endif
if(c==6)then
cursor=>patch%tallest;cursor%height=8._r8
cursor=>cursor%shorter;cursor%height=11._r8
cursor=>cursor%shorter;cursor%height=12._r8
endif
call inventory(old_ids,old_count)
new_height=[5._r8,5._r8,12._r8]
if(c==2)new_height=[2._r8,1._r8,2._r8]
if(c==3)new_height=[1._r8,2._r8,3._r8]
if(c==6)new_height=[11._r8,5._r8,12._r8]
if(c/=5)then
do i=1,3
if(c==4.and.i==2)cycle
call add(new_height(i),3+i)
enddo
endif
call patch%SortCohorts()
call inventory(ids,total)
write(*,'(22(ES26.17E3,1X))')real(old_count,r8),real(total,r8),real(old_ids,r8),real(ids,r8), &
real(merge(1,0,node%isnew),r8),node%g_sb_laweight,node%year_net_uptake,node%coage,node%canopy_trim, &
real(node%canopy_layer,r8),real(node%crowndamage,r8)
enddo
contains
subroutine add(h,id)
real(r8)::h
integer::id
allocate(node)
node%height=h;node%identity=id
'''+ '\n'.join(assignments)+'''
call patch%InsertCohort(node)
end subroutine
subroutine inventory(values,count)
integer::values(6),count
values=-1;count=0
cursor=>patch%tallest
do while(associated(cursor))
count=count+1
if(count>6)error stop 'fixture capacity'
values(count)=cursor%identity
cursor=>cursor%shorter
enddo
end subroutine
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-cohort-insert-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==6 and all(len(row)==22 for row in rows)
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (PATCH,COHORT)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    path=ROOT/'gpu_ctsm/fixtures/cohort_insertion_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=rows),indent=2)+'\n');print(path)


if __name__=='__main__':main()
