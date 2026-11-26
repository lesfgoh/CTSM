"""Compile complete native patch profile plus original patch-difference block."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDPatchDynamicsMod.F90'


def main():
    source=SOURCE.read_text();a=source.index('  subroutine patch_pft_size_profile(')
    b=source.index('  end subroutine patch_pft_size_profile',a)+len('  end subroutine patch_pft_size_profile')
    profile=source[a:b]
    a=source.index('                         maxage_if: if (',source.index('  subroutine fuse_patches('))
    b=source.index('                         endif maxage_if',a)+len('                         endif maxage_if')
    decision=source[a:b]
    module='''module native
implicit none
integer,parameter::r8=kind(1.d0),numpft=3,N_DBH_BINS=6,struct_organ=1,carbon12_element=1
real(r8),parameter::patchfusion_dbhbin_loweredges(6)=[0._r8,5._r8,20._r8,50._r8,100._r8,150._r8]
real(r8),parameter::force_patchfuse_min_biomass=.005_r8,max_age_of_second_oldest_patch=200._r8
type prt_type
real(r8)::mass
contains
procedure::GetState
end type
type fates_cohort_type
real(r8)::dbh,n
integer::pft
type(prt_type)::prt
type(fates_cohort_type),pointer::taller=>null()
end type
type fates_patch_type
real(r8)::area,age,pft_agb_profile(3,6)
type(fates_cohort_type),pointer::shortest=>null()
end type
contains
real(r8) function GetState(this,organ,element)
class(prt_type)::this
integer::organ,element
GetState=this%mass
end function
'''+profile+'''
subroutine compare(currentPatch,tpp,profiletol,fuse_flag)
type(fates_patch_type)::currentPatch,tpp
real(r8)::profiletol,norm
integer::fuse_flag,ft,z
fuse_flag=1
'''+decision+'''
end subroutine
end module
program fixture
use native
implicit none
type(fates_patch_type)::patch,other
type(fates_cohort_type),pointer::node,previous
integer::i,c,flag
real(r8)::d(8)=[100000001._r8,1.e8_r8,150._r8,100._r8,50._r8,20._r8,5._r8,.01_r8]
real(r8)::areas(2)=[.5_r8,10000._r8],p1(3,6),p2(3,6),a1,a2,tol
! List arrays represent tallest-to-shortest; source traverses reverse order.
do c=1,2
nullify(previous)
do i=1,8
allocate(node);node%dbh=d(i);node%n=real(i,r8);node%prt%mass=.25_r8*real(i,r8)
node%pft=modulo(i-1,3)+1;node%taller=>previous
previous=>node
enddo
patch%shortest=>node;patch%area=areas(c)
call patch_pft_size_profile(patch)
write(*,'(18(ES26.17E3,1X))')reshape(transpose(patch%pft_agb_profile),[18])
enddo
do c=1,8
p1=0._r8;p2=0._r8;p1(1,1)=1._r8;p2(1,1)=0._r8
a1=10._r8;a2=20._r8;tol=.1_r8
select case(c)
case(2)
a1=201._r8;a2=201._r8
case(3)
a1=200._r8;a2=201._r8
case(4)
p1(1,1)=.005_r8
case(5)
p1(1,1)=.005000001_r8
case(6)
tol=2._r8
case(7)
p2=p1
case(8)
p1=0._r8;p2=0._r8
end select
patch%pft_agb_profile=p1;other%pft_agb_profile=p2;patch%age=a1;other%age=a2
call compare(patch,other,tol,flag)
write(*,'(40(ES26.17E3,1X))')a1,a2,tol,real(flag,r8),reshape(transpose(p1),[18]),reshape(transpose(p2),[18])
enddo
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-patch-profile-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(module)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in row.split()] for row in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==10 and all(len(r)==18 for r in rows[:2]) and all(len(r)==40 for r in rows[2:])
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        scope='complete patch_pft_size_profile; original age/minimum biomass/profile difference block; class/identity selection outside block')
    path=ROOT/'gpu_ctsm/fixtures/patch_profile_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,diameter=[100000001.,1e8,150.,100.,50.,20.,5.,.01],areas=[.5,10000.],profiles=rows[:2],decisions=rows[2:]),indent=2)+'\n');print(path)


if __name__=='__main__':main()
