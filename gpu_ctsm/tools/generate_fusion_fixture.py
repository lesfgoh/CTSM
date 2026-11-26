"""Native fusion traversal/weighting fixture with an explicit analytic geometry boundary.

Original loop predicates, pointer deletion, tolerance relaxation and final
InsertCohort/SortCohorts are compiled. Geometry is held to uncapped crown d^2,
height=d; full allometry has its separate compiled-original fixture.
"""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDCohortDynamicsMod.F90'
PATCH=ROOT/'src/fates/biogeochem/FatesPatchMod.F90'


def statement(text,field):
    lines=text.splitlines();start=next(i for i,l in enumerate(lines) if l.strip().startswith('currentCohort%'+field+' '))
    end=start
    while lines[end].rstrip().endswith('&'):end+=1
    return '\n'.join(lines[start:end+1])


def main():
    source=SOURCE.read_text();patch=PATCH.read_text()
    region=source[source.index('  subroutine fuse_cohorts('):source.index('  end subroutine fuse_cohorts')]
    prefix=region[region.index('     !set initial fusion tolerance'):region.index('                                   if ( fuse_debug')]
    suffix=region[region.index('                                   currentCohort%n = newn'):]
    suffix=re.sub(r'\s*if \(hlm_use_planthydro.eq.itrue\) then.*?endif','',suffix,flags=re.S)
    suffix=suffix.replace('                                   call nextc%FreeMemory()','')
    suffix=suffix.replace('        call currentPatch%ValidateCohorts()','')
    prefix=prefix.replace('do while(iterate == 1)','do while(iterate == 1)\npasses=passes+1')
    prefix=prefix.replace('fusion_took_place = 1','fusion_took_place = 1\nfusions=fusions+1')
    # Keep native age and mature-memory assignments verbatim.
    age=statement(region,'coage')
    trim=statement(region,'canopy_trim')
    memory='\n'.join(statement(region,f) for f in ('gpp_acc','resp_m_acc','gpp_acc_hold','resp_m_acc_hold','resp_g_acc_hold','npp_acc_hold'))
    uptake=region[region.rindex('                                      do i=1, nlevleaf'):region.index('                                   end if !(currentCohort%isnew)')]
    prt=(ROOT/'src/fates/parteh/PRTGenericMod.F90').read_text()
    prt=prt[prt.index('  subroutine WeightedFusePRTVartypes('):]
    line=re.search(r'          this%variables\(i_var\)%val\(pos_id\)  =.*?donor_prt_obj%variables\(i_var\)%val\(pos_id\)',prt,re.S).group(0)
    weights=line.replace('this%variables(i_var)%val(pos_id)','currentCohort%mass').replace('donor_prt_obj%variables(i_var)%val(pos_id)','nextc%mass')
    allocation=weights.replace('%mass','%allocation')
    geometry='''currentCohort%dbh=sqrt((currentCohort%n*currentCohort%dbh**2+nextc%n*nextc%dbh**2)/newn)
currentCohort%height=currentCohort%dbh'''
    body=prefix+'\n'+age+'\nrecipient_fuse_weight=currentCohort%n/newn\n'+weights+'\n'+allocation+'\n'+trim+'\n'+geometry+'\nif(.not.currentCohort%isnew)then\n'+memory+'\n'+uptake+'\nendif\n'+suffix
    methods=[]
    for name in ('InsertCohort','SortCohorts'):
        a=patch.index('    subroutine '+name+'(');b=patch.index('    end subroutine '+name,a)+len('    end subroutine '+name)
        methods.append(patch[a:b])
    module='''module native
implicit none
integer,parameter::r8=kind(1.d0),itrue=1,nlevleaf=2
real(r8),parameter::nearzero=1.d-30
character(*),parameter::sourcefile='native_fusion'
type fates_cohort_type
real(r8)::height,dbh,coage,n,canopy_trim,mass,allocation,g_sb_laweight
real(r8)::gpp_acc,resp_m_acc,gpp_acc_hold,resp_m_acc_hold,resp_g_acc_hold,npp_acc_hold,year_net_uptake(2)
integer::identity,pft,crowndamage,canopy_layer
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
error stop 'native fusion failure'
end subroutine
'''+ '\n'.join(methods)+'''
subroutine fusion(currentPatch,ED_val_cohort_size_fusion_tol,ED_val_cohort_age_fusion_tol, &
max_cohort_per_patch,hlm_use_cohort_age_tracking,fusions,passes,dynamic_size_fusion_tolerance,dynamic_age_fusion_tolerance)
type(fates_patch_type),pointer::currentPatch
type(fates_cohort_type),pointer::currentCohort,nextc,nextnextc,shorterCohort,tallerCohort
real(r8)::ED_val_cohort_size_fusion_tol,ED_val_cohort_age_fusion_tol,dynamic_size_fusion_tolerance,dynamic_age_fusion_tolerance
real(r8)::diff,coage_diff,newn,recipient_fuse_weight
integer::max_cohort_per_patch,hlm_use_cohort_age_tracking,fusions,passes,iterate,fusion_took_place,nocohorts,i,istat
character(255)::smsg
fusions=0;passes=0
'''+body+'''\nend subroutine
end module
'''
    cases=[]
    def add(name,d,*,age=None,pft=None,layer=None,damage=None,new=None,size=.3,age_tol=.4,target=8,tracking=True,uptake=None):
        n=len(d)
        cases.append(dict(name=name,diameter=d,age=age or [10.]*n,pft=pft or [0]*n,layer=layer or [1]*n,
            damage=damage or [1]*n,isnew=new or [False]*n,size=size,age_tolerance=age_tol,target=target,
            tracking=tracking,uptake=uptake or [[-float(i+1),float(i+1)] for i in range(n)]))
    add('full donor traversal',[12.,10.,9.,5.])
    add('later recipient absorbs earlier donor',[12.,11.,10.,5.],age=[8.,12.,10.,50.],size=.3,age_tol=.3)
    add('relax size',[12.,10.,7.,5.],size=.01,target=1)
    add('relax age',[12.,11.,10.],age=[5.,8.,12.],size=.5,age_tol=.01,target=1)
    add('class boundaries',[12.,11.,10.,9.,8.,7.],pft=[0,0,1,0,0,0],layer=[1,2,1,1,1,1],damage=[1,1,1,2,1,1],new=[False,False,False,False,True,False],size=1.)
    add('new defaults',[12.,11.,10.],new=[True]*3)
    add('uptake sentinel',[12.,11.,10.],uptake=[[999.,3.],[-5.,999.],[999.,-2.]])
    add('strict size boundary',[12.,8.],size=.4)
    add('inclusive age boundary',[12.,11.],age=[12.,8.],size=.5,age_tol=.4)
    add('no age tracking',[12.,10.,8.],age=[0.,0.,0.],size=.01,target=1,tracking=False)
    add('incompatible target failure',[12.,11.],pft=[0,1],size=.1,target=1)
    add('single cohort',[12.])
    add('empty patch',[])
    with tempfile.TemporaryDirectory(prefix='ctsm-fusion-') as directory:
        build=Path(directory)
        (build/'native.F90').write_text(module)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','-c','native.F90'],cwd=build,check=True)
        for case in cases:
            rows=[]
            for i,d in enumerate(case['diameter']):
                f=lambda x:str(float(x))+'_r8'
                rows.append(f'''allocate(node)
node%identity={i};node%dbh={f(d)};node%height=node%dbh;node%coage={f(case['age'][i])}
node%n={f(i+1)};node%mass={f((i+1)*.7)};node%allocation={f(-(i+1)*.2)}
node%canopy_trim={f(.9-i*.05)};node%pft={case['pft'][i]};node%canopy_layer={case['layer'][i]};node%crowndamage={case['damage'][i]}
node%isnew={'.true.' if case['isnew'][i] else '.false.'}
node%g_sb_laweight={f(100+i)};node%gpp_acc={f(i+.1)};node%resp_m_acc={f(i+.2)}
node%gpp_acc_hold={f(i+1.)};node%resp_m_acc_hold={f(i+.3)};node%resp_g_acc_hold={f(i+.4)};node%npp_acc_hold={f(i+.5)}
node%year_net_uptake=[{f(case['uptake'][i][0])},{f(case['uptake'][i][1])}]
call patch%InsertCohort(node)''')
            program='''program test
use native
implicit none
type(fates_patch_type),pointer::patch
type(fates_cohort_type),pointer::node
integer::nf,np
real(r8)::st,at
allocate(patch)
'''+ '\n'.join(rows)+f'''
call fusion(patch,{float(case['size'])}_r8,{float(case['age_tolerance'])}_r8,{case['target']},{int(case['tracking'])},nf,np,st,at)
write(*,*)nf,np,st,at
node=>patch%tallest
do while(associated(node))
write(*,'(16(ES26.17E3,1X))')real(node%identity,r8),node%n,node%dbh,node%coage,node%mass,node%allocation,node%canopy_trim, &
node%gpp_acc_hold,node%resp_m_acc_hold,node%resp_g_acc_hold,node%npp_acc_hold,node%gpp_acc,node%resp_m_acc,node%g_sb_laweight,node%year_net_uptake
node=>node%shorter
enddo
end program
'''
            (build/'test.F90').write_text(program)
            subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','test.F90','native.o','-o','test'],cwd=build,check=True)
            result=subprocess.run([str(build/'test')],capture_output=True,text=True)
            case['valid']=result.returncode==0
            assert case['valid']==(case['name']!='incompatible target failure'),(case['name'],result.stdout,result.stderr)
            if case['valid']:
                output=[[float(x) for x in l.split()] for l in result.stdout.splitlines()]
                case['summary']=output[0];case['expected']=output[1:]
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (SOURCE,PATCH,ROOT/'src/fates/parteh/PRTGenericMod.F90')},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        geometry_boundary='uncapped crown area d^2; height=d; no ForceDBH')
    path=ROOT/'gpu_ctsm/fixtures/fusion_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
