"""Compile original complete PromoteOrDemote with held geometry/copy boundaries."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDCanopyStructureMod.F90'


def build_native_module():
    source=SOURCE.read_text();a=source.index('  subroutine PromoteOrDemote(')
    b=source.index('  end subroutine PromoteOrDemote',a)+len('  end subroutine PromoteOrDemote')
    routine=source[a:b]
    module='''module native
implicit none
integer,parameter::r8=kind(1.d0),itrue=1,hlm_use_planthydro=0,demotion_phase=1,promotion_phase=2
integer,parameter::leaf_organ=1,store_organ=2,fnrt_organ=3,sapw_organ=4,struct_organ=5,carbon12_element=1
real(r8),parameter::nearzero=1.d-30,co_area_target_precision=1.d-9,similar_height_tol=1.d-3
real(r8)::comp_excln_exp
character(*),parameter::sourcefile='native_canopy_transfer'
type prt_type
real(r8)::mass(5)
contains
procedure::GetState
end type
type fates_cohort_type
real(r8)::dbh,n,height,c_area,memory(3)
integer::identity,pft,crowndamage,canopy_layer,size_class
logical::is_copy=.false.
type(prt_type),pointer::prt=>null()
type(fates_cohort_type),pointer::taller=>null(),shorter=>null()
contains
procedure::Copy=>copy_cohort
procedure::InitPRTBoundaryConditions=>empty_boundary
end type
type scratch
real(r8)::pd_area=0.
type(fates_cohort_type),pointer::p=>null()
end type
type fates_patch_type
type(fates_cohort_type),pointer::tallest=>null(),shortest=>null()
type(scratch)::co_scr(64)
end type
type ed_site_type
real(r8)::spread=0.,demotion_rate(1)=0.,promotion_rate(1)=0.,demotion_carbonflux=0.,promotion_carbonflux=0.
end type
contains
real(r8) function GetState(this,organ,element)
class(prt_type)::this
integer::organ,element
GetState=this%mass(organ)
end function
subroutine copy_cohort(this,copyc)
class(fates_cohort_type)::this
type(fates_cohort_type),pointer::copyc
! Explicit held value-copy boundary; original full cohort Copy is not compiled.
copyc%dbh=this%dbh;copyc%n=this%n;copyc%height=this%height;copyc%c_area=this%c_area
copyc%identity=this%identity;copyc%pft=this%pft;copyc%crowndamage=this%crowndamage
copyc%canopy_layer=this%canopy_layer;copyc%size_class=this%size_class
copyc%memory=this%memory;copyc%prt%mass=this%prt%mass;copyc%is_copy=.true.
end subroutine
subroutine empty_boundary(this)
class(fates_cohort_type)::this
end subroutine
subroutine InitPRTObject(prt)
type(prt_type),pointer::prt
allocate(prt)
end subroutine
subroutine InitHydrCohort(site,cohort)
type(ed_site_type)::site
type(fates_cohort_type),pointer::cohort
end subroutine
subroutine carea_allom(d,n,spread,pft,damage,area)
real(r8)::d,n,spread,area
integer::pft,damage
! Held forward per-individual crown area equals d.
area=d*n
end subroutine
integer function fates_log()
fates_log=6
end function
function errMsg(file,line)result(msg)
character(*)::file
integer::line
character(80)::msg
msg=file
end function
subroutine endrun(msg)
character(*)::msg
error stop 'native canopy transfer failure'
end subroutine
'''+routine+'''\nend module
'''
    return module


def main():
    module=build_native_module();source=SOURCE.read_text()
    cases=[]
    def add(name,*,heights=(12.,8.,4.),area=(2.,1.,1.),number=(1.,2.,3.),layers=(1,1,1),target=2.,layer=1,phase=1,exponent=2.):
        cases.append(dict(name=name,height=list(heights),individual_area=list(area),number=list(number),layers=list(layers),
            target=target,target_layer=layer,phase=phase,exponent=exponent))
    add('weighted demotion')
    add('weighted promotion',layers=(2,2,2),layer=2,phase=2)
    add('saturation redistribution',target=5.)
    add('all cohorts transfer',target=20.)
    add('equal weighting',exponent=0.)
    add('rank demotion',exponent=-1.,target=4.)
    add('rank promotion',exponent=-1.,layers=(2,2,2),layer=2,phase=2,target=4.)
    add('rank height group is not transitive',exponent=-1.,heights=(10.,9.9994,9.9988),layers=(2,2,2),layer=2,phase=2,target=1.)
    add('rank tiny residual stops',exponent=-1.,target=3.+.5e-9)
    add('nonselected layers',layers=(1,2,1),target=2.)
    add('empty layer',layer=3)
    add('zero target',target=0.)
    add('nearzero target',target=1e-31)
    add('rounded zero moved counts',target=1e-30)
    add('whole cohort tolerance',target=7.-.5e-9)
    with tempfile.TemporaryDirectory(prefix='ctsm-canopy-transfer-') as directory:
        build=Path(directory);(build/'native.F90').write_text(module)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','-c','native.F90'],cwd=build,check=True)
        for case in cases:
            rows=[]
            for i,h in enumerate(case['height']):
                f=lambda x:str(float(x))+'_r8'
                rows.append(f'''allocate(node);allocate(node%prt)
node%identity={i};node%dbh={f(case['individual_area'][i])};node%height={f(h)};node%n={f(case['number'][i])}
node%canopy_layer={case['layers'][i]};node%pft=1;node%crowndamage=1;node%size_class=1
node%memory=[{f(i+1)},{f(i+2)},{f(i+3)}];node%prt%mass=[.1_r8,.2_r8,.3_r8,.4_r8,.5_r8]*{f(i+1)}
node%taller=>patch%shortest
if(associated(patch%shortest))then
patch%shortest%shorter=>node
else
patch%tallest=>node
endif
patch%shortest=>node''')
            program='''program test
use native
implicit none
type(ed_site_type)::site
type(fates_patch_type)::patch
type(fates_cohort_type),pointer::node
integer::i
'''+ '\n'.join(rows)+f'''
comp_excln_exp={float(case['exponent'])}_r8
call PromoteOrDemote(site,patch,{case['target_layer']},{case['phase']},{float(case['target'])}_r8)
write(*,'(4(ES26.17E3,1X))')site%demotion_rate,site%promotion_rate,site%demotion_carbonflux,site%promotion_carbonflux
node=>patch%tallest
do while(associated(node))
write(*,'(8(ES26.17E3,1X))')real(node%identity,r8),real(merge(1,0,node%is_copy),r8),node%n,real(node%canopy_layer,r8), &
node%dbh*node%n,node%memory
node=>node%shorter
enddo
end program
'''
            (build/'test.F90').write_text(program)
            subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','test.F90','native.o','-o','test'],cwd=build,check=True)
            result=subprocess.run([str(build/'test')],text=True,capture_output=True)
            assert result.returncode==0,(case['name'],result.stderr)
            rows=[[float(x) for x in l.split()] for l in result.stdout.splitlines()]
            case['diagnostics']=rows[0];case['expected']=rows[1:]
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundaries='forward crown area = dbh*n; selected value-copy/PRT masses; hydraulics disabled')
    path=ROOT/'gpu_ctsm/fixtures/canopy_transfer_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
