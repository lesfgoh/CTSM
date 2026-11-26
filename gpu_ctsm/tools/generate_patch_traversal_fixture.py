"""Compile original complete fuse_patches with explicit held producer boundaries.

Patch profile refresh uses represented structural densities; pair fusion uses
area means and real pointer unlinking. Cohort producer is either held or moves
all structure to the last bin to expose native profile-cache timing.
"""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDPatchDynamicsMod.F90'


def build_native_module():
    source=SOURCE.read_text();a=source.index('  subroutine fuse_patches(')
    b=source.index('  end subroutine fuse_patches',a)+len('  end subroutine fuse_patches')
    routine=source[a:b]
    routine=routine.replace('       iterate_eq_1_loop: do while(iterate == 1)','       iterate_eq_1_loop: do while(iterate == 1)\ncurrentSite%passes(i_lulabel)=currentSite%passes(i_lulabel)+1')
    routine=routine.replace('    currentSite%primary_land_patchfusion_error =','    currentSite%final_tolerance=profiletol\n    currentSite%primary_land_patchfusion_error =')
    module='''module EDParamsMod
integer,parameter::r8=kind(1.d0)
real(r8)::ED_val_patch_fusion_tol
end module
module EDTypesMod
integer,parameter::r8=kind(1.d0)
real(r8),parameter::patch_fusion_tolerance_relaxation_increment=1.1_r8,max_age_of_second_oldest_patch=200._r8
end module
module native
implicit none
integer,parameter::r8=kind(1.d0),itrue=1,ifalse=0,numpft=3,n_dbh_bins=6,n_landuse_cats=2,primaryland=1,nocomp_bareground_land=0
real(r8),parameter::AREA_INV=.1_r8,force_patchfuse_min_biomass=.005_r8
integer::hlm_use_nocomp,maxpatches_by_landuse(2),shift_bins
character(*),parameter::sourcefile='patch_traversal'
type fates_patch_type
integer::patchno,land_use_label,nocomp_pft_label
real(r8)::age,area,pft_agb_profile(3,6),actual_profile(3,6)
type(fates_patch_type),pointer::older=>null(),younger=>null()
contains
procedure::SortCohorts=>empty
procedure::ValidateCohorts=>empty
end type
type ed_site_type
type(fates_patch_type),pointer::youngest_patch=>null(),oldest_patch=>null()
real(r8)::area_bareground=0.,area_pft(3,2)=0.,primary_land_patchfusion_error=0.,final_tolerance
integer::passes(2)=0,nf=0,trace(2,16)=-1
end type
type bc_in_type
integer::unused=0
end type
contains
subroutine empty(this)
class(fates_patch_type)::this
end subroutine
function errMsg(file,line)result(msg)
character(*)::file
integer::line
character(80)::msg
msg=file
end function
integer function fates_log()
fates_log=6
end function
subroutine endrun(msg)
character(*)::msg
error stop 'native patch traversal failure'
end subroutine
subroutine dump_site(site)
type(ed_site_type)::site
end subroutine
subroutine patch_pft_size_profile(p)
type(fates_patch_type)::p
p%pft_agb_profile=p%actual_profile
end subroutine
subroutine fuse_cohorts(site,p,bc_in)
type(ed_site_type)::site
type(fates_patch_type)::p
type(bc_in_type)::bc_in
integer::ft
! Explicit source-producer boundary to reveal pre-cohort-fusion cache timing.
if(shift_bins==1)then
do ft=1,3
p%actual_profile(ft,6)=sum(p%actual_profile(ft,:))
p%actual_profile(ft,1:5)=0._r8
enddo
endif
end subroutine
subroutine fuse_2_patches(site,dp,rp)
type(ed_site_type)::site
type(fates_patch_type),pointer::dp
type(fates_patch_type)::rp
type(fates_patch_type),pointer::younger,older
real(r8)::total
site%nf=site%nf+1;site%trace(:,site%nf)=[dp%patchno,rp%patchno]
total=dp%area+rp%area
rp%age=(dp%age*dp%area+rp%age*rp%area)/total
rp%actual_profile=(dp%actual_profile*dp%area+rp%actual_profile*rp%area)/total
rp%area=total
call patch_pft_size_profile(rp)
younger=>dp%younger;older=>dp%older
if(associated(younger))then
younger%older=>older
else
site%youngest_patch=>older
endif
if(associated(older))then
older%younger=>younger
else
site%oldest_patch=>younger
endif
deallocate(dp)
end subroutine
'''+routine+'\nend module\n'
    return module


def main():
    source=SOURCE.read_text();module=build_native_module()
    cases=[]
    def add(name,densities,*,ages=None,landuse=None,labels=None,limits=(8,8),tol=.1,nocomp=False,shift=False,valid=True):
        n=len(densities)
        cases.append(dict(name=name,density=densities,age=ages or list(range(1,n+1)),landuse=landuse or [1]*n,
            labels=labels or [0]*n,limits=list(limits),tolerance=tol,nocomp=nocomp,shift=shift,valid=valid))
    add('saved older pointer chain',[1.,1.,1.,1.])
    add('nonadjacent matches',[1.,3.,1.,5.])
    add('relax and reset',[1.,3.,10.],limits=(1,8))
    add('separate land uses',[1.,1.,1.,1.],landuse=[1,2,1,2],limits=(1,1))
    add('force old',[1.,100.],ages=[201.,300.])
    add('age equality keeps distinct',[1.,100.],ages=[200.,300.])
    add('minimum biomass forcing',[.005,0.])
    add('nocomp groups',[1.,1.,1.,1.],labels=[1,2,1,2],limits=(2,8),nocomp=True)
    add('categorical failure',[1.,1.],labels=[1,2],limits=(1,8),nocomp=True,valid=False)
    add('bareground retained',[0.,1.,1.],landuse=[0,1,1])
    add('multiple bareground failure',[0.,0.],landuse=[0,0],valid=False)
    add('cached profile before cohort fusion',[1.,1.,1.],landuse=[2,2,2],shift=True)
    add('empty site',[])
    with tempfile.TemporaryDirectory(prefix='ctsm-patch-traversal-') as directory:
        build=Path(directory);(build/'native.F90').write_text(module)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','-c','native.F90'],cwd=build,check=True)
        for case in cases:
            code='''program fixture
use native
use EDParamsMod,only:ED_val_patch_fusion_tol
implicit none
type(ed_site_type)::site
type(bc_in_type)::bc_in
type(fates_patch_type),pointer::node,previous
nullify(previous)
'''
            for i,density in enumerate(case['density']):
                code+=f'''allocate(node)
node%patchno={i+1};node%age={float(case['age'][i])}_r8;node%area=1._r8
node%land_use_label={case['landuse'][i]};node%nocomp_pft_label={case['labels'][i]}
node%actual_profile=0._r8;node%actual_profile(1,1)={float(density)}_r8
node%younger=>previous
if(associated(previous))then
previous%older=>node
else
site%youngest_patch=>node
endif
previous=>node;site%oldest_patch=>node
'''
            code+=f'''ED_val_patch_fusion_tol={case['tolerance']}_r8
maxpatches_by_landuse=[{case['limits'][0]},{case['limits'][1]}]
hlm_use_nocomp={int(case['nocomp'])};shift_bins={int(case['shift'])}
call fuse_patches(site,bc_in)
write(*,'(5(ES26.17E3,1X))')real(site%passes,r8),real(site%nf,r8),site%final_tolerance,site%primary_land_patchfusion_error
'''
            code+='''write(*,'(32(I6,1X))')site%trace
node=>site%youngest_patch
do while(associated(node))
write(*,'(22(ES26.17E3,1X))')real(node%patchno,r8),node%area,node%age,real(node%land_use_label,r8),reshape(transpose(node%pft_agb_profile),[18])
node=>node%older
enddo
end program
'''
            (build/'test.F90').write_text(code)
            subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','test.F90','native.o','-o','test'],cwd=build,check=True)
            result=subprocess.run([str(build/'test')],text=True,capture_output=True)
            assert (result.returncode==0)==case['valid'],(case['name'],result.stdout,result.stderr)
            if case['valid']:
                rows=[[float(x) for x in line.split()] for line in result.stdout.splitlines()]
                case['summary']=rows[0];case['trace']=[rows[1][i:i+2] for i in range(0,int(rows[0][2])*2,2)];case['expected']=rows[2:]
            else:
                case['failure']='multiple bareground' if 'more than one bare ground' in result.stdout else 'tolerance >100'
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundaries='represented structural profiles; area-mean/pointer-unlink pair producer; held or bin-remapping cohort producer')
    path=ROOT/'gpu_ctsm/fixtures/patch_traversal_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
