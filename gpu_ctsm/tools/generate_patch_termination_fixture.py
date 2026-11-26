"""Compile complete native terminate_patches, area check and numbering.

Held producers are pair area/stock means and pointer unlinking, PatchMassStock
seed/litter densities and the explicit LUH driver vector. Original neighbor,
retry, fallback, area correction, numbering and state-vector code is compiled.
"""
import hashlib,json,subprocess,tempfile
from pathlib import Path
from generate_patch_traversal_fixture import build_native_module,ROOT,SOURCE
TYPES=ROOT/'src/fates/main/EDTypesMod.F90'


def procedure(source,name,kind='subroutine'):
    start=source.lower().index('  '+kind+' '+name.lower()+'(')
    end=source.lower().index('end '+kind+' '+name.lower(),start)+len('end '+kind+' '+name)
    return source[start:end]


def main():
    source=SOURCE.read_text();types=TYPES.read_text();module=build_native_module()
    module=module.replace('integer::patchno,land_use_label,nocomp_pft_label',
        'integer::patchno,identity,land_use_label,nocomp_pft_label\nreal(r8)::age_since_anthro_disturbance,seed_density,litter_density')
    module=module.replace('type ed_site_type\n','''type mass_balance_type
real(r8)::patch_resize_err=0.
end type
type ed_site_type
logical::landuse_vector_gt_min(2)=.true.
real(r8)::min_allowed_landuse_fraction,landuse_transition_matrix(2,2)=0.
integer::steps=0,fallbacks=0
type(mass_balance_type)::mass_balance(1)
''')
    module=module.replace('end type\ntype bc_in_type','contains\nprocedure::get_current_landuse_statevector\nend type\ntype bc_in_type')
    module=module.replace('integer::unused=0','integer::unused=0\nreal(r8)::state(2)')
    module=module.replace("character(*),parameter::sourcefile=",'''integer,parameter::nocomp_bareground=0,num_elements=1
real(r8),parameter::min_patch_area=.01_r8,min_patch_area_forced=.0001_r8,AREA=10._r8,area_site=10._r8,nearzero=1.d-30
logical,parameter::debug=.false.
integer::warning_count=0
character(*),parameter::sourcefile=''')
    module=module.replace('[dp%patchno,rp%patchno]','[dp%identity,rp%identity]')
    module=module.replace('rp%age=(dp%age*dp%area+rp%age*rp%area)/total','''rp%age=(dp%age*dp%area+rp%age*rp%area)*(1._r8/total)
rp%age_since_anthro_disturbance=(dp%age_since_anthro_disturbance*dp%area+rp%age_since_anthro_disturbance*rp%area)*(1._r8/total)
rp%seed_density=rp%seed_density*(rp%area/total)+dp%seed_density*(1._r8-rp%area/total)
rp%litter_density=rp%litter_density*(rp%area/total)+dp%litter_density*(1._r8-rp%area/total)''')
    routine=procedure(source,'terminate_patches')
    routine=routine.replace('    do while(associated(currentPatch))','    do while(associated(currentPatch))\ncurrentSite%steps=currentSite%steps+1',1)
    routine=routine.replace('             land_use_type_to_remove = currentPatch%land_use_label',
        '             land_use_type_to_remove = currentPatch%land_use_label\ncurrentSite%fallbacks=currentSite%fallbacks+1')
    additions='''
function I2S(value)result(text)
integer::value
character(32)::text
write(text,'(I0)')value
end function
function N2S(value)result(text)
real(r8)::value
character(32)::text
write(text,'(ES24.16)')value
end function
subroutine FatesWarn(msg,index)
character(*)::msg
integer::index
warning_count=warning_count+1
end subroutine
subroutine GetLUHStatedata(bc_in,vector)
type(bc_in_type)::bc_in
real(r8)::vector(2)
vector=bc_in%state
end subroutine
subroutine PatchMassStock(p,el,live,seed,litter)
type(fates_patch_type),pointer::p
integer::el
real(r8)::live,seed,litter
live=sum(p%actual_profile)*p%area
seed=p%seed_density*p%area;litter=p%litter_density*p%area
end subroutine
'''+procedure(types,'get_current_landuse_statevector','function')+'\n'+procedure(types,'set_patchno')+'\n'+procedure(source,'check_patch_area')+'\n'+routine
    module=module[:module.rindex('end module')]+additions+'\nend module\n'
    cases=[]
    def add(name,areas,*,landuse=None,labels=None,nocomp=False,driver=(.5,.5),minimum=.001,valid=True):
        n=len(areas)
        cases.append(dict(name=name,area=areas,age=list(range(1,n+1)),landuse=landuse or [1]*n,
            labels=labels or ([1]*n if nocomp else [-999]*n),nocomp=nocomp,driver=list(driver),minimum=minimum,valid=valid))
    add('youngest protected',[.005,9.995])
    add('youngest forced equality',[.0001,9.9999])
    add('middle prefers older',[4.,.005,5.995])
    add('oldest absorbs younger',[9.995,.005])
    add('younger same label before adoption',[4.,.005,5.995],landuse=[1,1,2])
    add('ordinary small keeps mismatched labels',[4.,.005,5.995],landuse=[2,1,2])
    add('oldest forced adopts younger',[9.99995,5e-5],landuse=[2,1])
    add('forced retry adopts older label',[5e-5,9.99995],landuse=[1,2])
    add('minimum area equality',[5.,.01,4.99])
    add('above minimum is retained',[5.,.010000001,4.989999999])
    add('nocomp first match is youngest',[3.,.005,6.995],nocomp=True)
    add('nocomp matching older label',[3.,.005,6.995],nocomp=True,labels=[2,1,1])
    add('nocomp orphan warning',[.005,9.995],nocomp=True,labels=[1,2])
    add('rare class removes all labels',[3e-5,4e-5,9.99993],landuse=[1,1,2],nocomp=True,labels=[1,3,2],driver=(0.,1.))
    add('orphan cycle failure',[5e-5,9.99995],nocomp=True,labels=[1,2],driver=(1.,0.),valid=False)
    add('driver-only rare class',[5e-5,9.99995],landuse=[1,2],nocomp=True,labels=[1,2],driver=(0.,1.),minimum=1e-6)
    add('internal-only rare class',[5e-5,9.99995],landuse=[1,2],nocomp=True,labels=[1,2])
    add('positive area roundoff',[4.,6.-5e-7])
    add('negative area roundoff',[4.,6.+5e-7])
    add('area tolerance failure',[4.,6.+2e-6],valid=False)
    add('largest tie uses oldest',[5.-5e-8,5.-5e-8])
    add('fallback initially largest bareground',[9.99995,5e-5],landuse=[0,1],nocomp=True,labels=[0,1])
    add('tiny merge stays until sufficient',[4e-5,3e-5,9.99993],landuse=[1,1,2],nocomp=True,labels=[1,1,2],driver=(0.,1.))
    with tempfile.TemporaryDirectory(prefix='ctsm-patch-termination-') as directory:
        build=Path(directory);(build/'native.F90').write_text(module)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','-c','native.F90'],cwd=build,check=True)
        for case in cases:
            program='''program fixture
use native
implicit none
type(ed_site_type)::site
type(bc_in_type)::bc_in
type(fates_patch_type),pointer::node,previous
nullify(previous)
'''
            for i,area in enumerate(case['area']):
                land=case['landuse'][i];anthro=case['age'][i] if land==2 else -1e36
                seed=.1*(i+1) if land else 0.;litter=.2*(i+1) if land else 0.
                program+=f'''allocate(node)
node%patchno={i+1};node%identity={i+1};node%area={area}_r8;node%age={float(case['age'][i])}_r8
node%age_since_anthro_disturbance={float(anthro)}_r8
node%land_use_label={land};node%nocomp_pft_label={case['labels'][i]}
node%seed_density={seed}_r8;node%litter_density={litter}_r8
node%actual_profile=0._r8;node%actual_profile(1,1)={1. if land else 0.}_r8
node%younger=>previous
if(associated(previous))then
previous%older=>node
else
site%youngest_patch=>node
endif
previous=>node;site%oldest_patch=>node
'''
                if land==0:program+=f'site%area_bareground={area/10.}_r8\n'
            program+=f'''hlm_use_nocomp={int(case['nocomp'])}
site%min_allowed_landuse_fraction={case['minimum']}_r8
bc_in%state=[{case['driver'][0]}_r8,{case['driver'][1]}_r8]
call terminate_patches(site,bc_in)
write(*,*)'RESULT'
write(*,'(7(ES26.17E3,1X))')real(site%steps,r8),real(site%nf,r8),real(warning_count,r8),real(site%fallbacks,r8), &
real(merge(1,0,site%landuse_vector_gt_min),r8),site%mass_balance(1)%patch_resize_err
write(*,'(32(I6,1X))')site%trace
node=>site%youngest_patch
do while(associated(node))
write(*,'(9(ES26.17E3,1X))')real(node%identity,r8),real(node%patchno,r8),node%area,node%age,node%age_since_anthro_disturbance, &
real(node%land_use_label,r8),real(node%nocomp_pft_label,r8),node%seed_density,node%litter_density
node=>node%older
enddo
end program
'''
            (build/'test.F90').write_text(program)
            subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','test.F90','native.o','-o','test'],cwd=build,check=True)
            result=subprocess.run([str(build/'test')],capture_output=True,text=True,timeout=10)
            assert (result.returncode==0)==case['valid'],(case['name'],result.stdout,result.stderr)
            if case['valid']:
                output=result.stdout.split('RESULT')[1]
                rows=[[float(x) for x in line.split()] for line in output.strip().splitlines()]
                case['summary']=rows[0];case['trace']=[rows[1][i:i+2] for i in range(0,int(rows[0][1])*2,2)];case['expected']=rows[2:]
            else:case['failure']='area' if 'Patch areas do not sum' in result.stdout else 'cycles'
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,TYPES)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundaries='pair area/stock means/pointer unlink; explicit LUH vector; scalar seed/litter PatchMassStock; AREA=10')
    path=ROOT/'gpu_ctsm/fixtures/patch_termination_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
