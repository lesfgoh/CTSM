"""Compile complete native canopy_structure and PromoteOrDemote control.

Explicit held boundaries: forward area=dbh*n, selected value-copy, no-op
fusion on separated PFT/layer cases, scalar total litter from native decisions.
Full fusion and litter partitions have independent compiled reference fixtures.
"""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
from generate_canopy_transfer_fixture import build_native_module,ROOT,SOURCE
PATCH=ROOT/'src/fates/biogeochem/FatesPatchMod.F90'
COHORT=ROOT/'src/fates/biogeochem/EDCohortDynamicsMod.F90'


def procedure(source,name,kind='subroutine'):
    match=re.search(r'(?im)^\s*(?:integer\s+)?'+kind+r'\s+'+name+r'\(',source)
    assert match,name
    end=re.search(r'(?im)^\s*end '+kind+r' '+name,source[match.start():])
    return source[match.start():match.start()+end.end()]


def main():
    source=SOURCE.read_text();patch=PATCH.read_text();cohort=COHORT.read_text()
    module=build_native_module()
    module=module.replace('module native','module EDTypesMod\nreal(kind(1.d0)),parameter::min_patch_area=.01d0\nend module\nmodule native',1)
    module=module.replace('integer,parameter::leaf_organ=', 'integer,parameter::repro_organ=6,nclmax=2,ifalse=0\nlogical,parameter::debug=.false.\nreal(r8),parameter::imperfect_fraction=0.,area_check_precision=1.d-7\ninteger,parameter::i_term_mort_type_cstarv=1,i_term_mort_type_canlev=2,i_term_mort_type_numdens=3\nreal(r8),parameter::min_n_safemath=1.d-12,min_npm2=1.d-7,min_nppatch=1.d-9\ninteger,parameter::leaf_organ=',1)
    module=module.replace('mass(5)','mass(6)').replace('height,c_area,memory(3)','height,c_area,memory(3),canopy_layer_yesterday=0.')
    module=module.replace('logical::is_copy=.false.','logical::is_copy=.false.,isnew=.false.')
    module=module.replace('type(scratch)::co_scr(64)\nend type','''type(scratch)::co_scr(64)
real(r8)::area,zstar=0.
integer::NCL_p=1
contains
procedure::InsertCohort
procedure::SortCohorts
end type''')
    module=module.replace('type ed_site_type\n','type bc_in_type\ninteger::unused=0\nend type\ntype ed_site_type\ntype(fates_patch_type),pointer::oldest_patch=>null()\nreal(r8)::lat=0.,lon=0.,litter_total=0.,terminated(3)=0.\ninteger::iterations=0,fusion_calls=0\n')
    module=module.replace('type fates_patch_type\n','type fates_patch_type\ntype(fates_patch_type),pointer::younger=>null()\n')
    module=module.replace('copyc%canopy_layer=this%canopy_layer;','copyc%canopy_layer_yesterday=this%canopy_layer_yesterday\ncopyc%isnew=this%isnew\ncopyc%canopy_layer=this%canopy_layer;')
    module=module.replace('subroutine endrun(msg)\ncharacter(*)::msg','subroutine endrun(msg,additional_msg)\ncharacter(*)::msg\ncharacter(*),optional::additional_msg')
    main=procedure(source,'canopy_structure')
    main=main.replace('       patch_area_counter = patch_area_counter + 1','       patch_area_counter = patch_area_counter + 1\ncurrentSite%iterations=patch_area_counter')
    main=main.replace("             write(fates_log(),*) 'PATCH AREA CHECK NOT CLOSING'","             write(*,*) 'COUNTER',patch_area_counter\n             write(fates_log(),*) 'PATCH AREA CHECK NOT CLOSING'")
    decision=cohort[cohort.index('       ! Check if number density is so low'):cohort.index('      if (terminate == itrue)',cohort.index('       ! Check if number density is so low'))]
    decision=decision.replace('currentSite','site').replace('currentPatch','patch')
    # Keep original cohort references and source predicates; local pool values
    # below come from the held PRT state. Routing is a scalar total boundary.
    terminate='''subroutine terminate_cohorts(site,patch,level,call_index,bc_in)
type(ed_site_type)::site
type(fates_patch_type)::patch
type(bc_in_type)::bc_in
integer::level,call_index,terminate,termination_type
type(fates_cohort_type),pointer::currentCohort,taller,shorter
real(r8)::leaf_c,store_c,fnrt_c,sapw_c,struct_c,repro_c
currentCohort=>patch%shortest
do while(associated(currentCohort))
terminate=ifalse;termination_type=0
leaf_c=currentCohort%prt%mass(1);store_c=currentCohort%prt%mass(2);fnrt_c=currentCohort%prt%mass(3)
sapw_c=currentCohort%prt%mass(4);struct_c=currentCohort%prt%mass(5);repro_c=currentCohort%prt%mass(6)
'''+decision+'''
taller=>currentCohort%taller
if(terminate==itrue)then
site%terminated(termination_type)=site%terminated(termination_type)+currentCohort%n
site%litter_total=site%litter_total+sum(currentCohort%prt%mass)*currentCohort%n/patch%area
shorter=>currentCohort%shorter
if(associated(taller))then
taller%shorter=>shorter
else
patch%tallest=>shorter
endif
if(associated(shorter))then
shorter%taller=>taller
else
patch%shortest=>taller
endif
deallocate(currentCohort%prt);deallocate(currentCohort)
endif
currentCohort=>taller
enddo
end subroutine
subroutine fuse_cohorts(site,patch,bc_in)
type(ed_site_type)::site
type(fates_patch_type)::patch
type(bc_in_type)::bc_in
! Explicit no-op producer boundary: fixtures separate PFTs within each layer.
site%fusion_calls=site%fusion_calls+1
end subroutine
'''
    additions='\n'.join([procedure(patch,'InsertCohort'),procedure(patch,'SortCohorts'),
        procedure(source,'CanopyLayerArea'),procedure(source,'NumCanopyLayers',kind='function'),terminate,main])
    module=module[:module.rindex('end module')]+additions+'\nend module\n'
    cases=[]
    def add(name,*,area=5.,layers=(1,1,1),exponent=2.,height=(12.,8.,4.),individual=(2.,1.,1.),number=(1.,2.,3.),mass_scale=(1.,2.,3.),new=(False,False,False),valid=True):
        cases.append(dict(name=name,patch_area=area,layers=list(layers),exponent=exponent,height=list(height),individual_area=list(individual),number=list(number),mass_scale=list(mass_scale),isnew=list(new),valid=valid))
    add('weighted demotion')
    add('rank demotion',exponent=-1.)
    add('promotion from understory',layers=(2,2,2))
    add('rank promotion',layers=(2,2,2),exponent=-1.)
    add('third layer litter',area=2.)
    add('rank third layer',area=2.,exponent=-1.)
    add('unclosed canopy',area=20.)
    add('empty middle layer',layers=(1,3,3))
    add('remove depleted before balancing',mass_scale=(1.,0.,3.))
    add('new cohort depletion exempt',mass_scale=(1.,0.,3.),new=(False,True,False))
    add('remove sparse before balancing',number=(1.,.5e-12,3.))
    add('empty patch',number=(0.,0.,0.))
    add('native area counter failure',area=20.,layers=(13,13,13),valid=False)
    with tempfile.TemporaryDirectory(prefix='ctsm-canopy-') as directory:
        build=Path(directory);(build/'native.F90').write_text(module)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','-c','native.F90'],cwd=build,check=True)
        for case in cases:
            rows=[];f=lambda x:str(float(x))+'_r8'
            for i,h in enumerate(case['height']):
                rows.append(f'''allocate(node);allocate(node%prt)
node%identity={i};node%dbh={f(case['individual_area'][i])};node%height={f(h)};node%n={f(case['number'][i])}
node%canopy_layer={case['layers'][i]};node%pft={i+1};node%crowndamage=1;node%size_class=1
node%isnew={'.true.' if case['isnew'][i] else '.false.'}
node%memory=[{f(i+1)},{f(i+2)},{f(i+3)}]
node%prt%mass=[.1_r8,.2_r8,.3_r8,.4_r8,.5_r8,.7_r8]*{f(case['mass_scale'][i])}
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
type(fates_patch_type),pointer::patch
type(fates_cohort_type),pointer::node
type(bc_in_type)::bc_in
allocate(patch);site%oldest_patch=>patch
'''+f'patch%area={f(case["patch_area"])}\n'+ '\n'.join(rows)+f'''
comp_excln_exp={f(case['exponent'])}
call canopy_structure(site,bc_in)
write(*,'(12(ES26.17E3,1X))')real(site%iterations,r8),real(patch%NCL_p,r8),patch%zstar,site%demotion_rate,site%promotion_rate, &
site%demotion_carbonflux,site%promotion_carbonflux,site%terminated,site%litter_total,real(site%fusion_calls,r8)
node=>patch%tallest
do while(associated(node))
write(*,'(9(ES26.17E3,1X))')real(node%identity,r8),node%n,real(node%canopy_layer,r8),node%c_area,node%canopy_layer_yesterday, &
node%memory,sum(node%prt%mass)
node=>node%shorter
enddo
end program
'''
            (build/'test.F90').write_text(program)
            subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','test.F90','native.o','-o','test'],cwd=build,check=True)
            result=subprocess.run([str(build/'test')],capture_output=True,text=True)
            assert (result.returncode==0)==case['valid'],(case['name'],result.stdout,result.stderr)
            if not case['valid']:
                assert 'PATCH AREA CHECK NOT CLOSING' in result.stdout
                case['failure_counter']=int(re.search(r'COUNTER\s+(\d+)',result.stdout).group(1))
                continue
            values=[[float(v) for v in row.split()] for row in result.stdout.splitlines()]
            case['summary']=values[0];case['expected']=values[1:]
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,PATCH,COHORT)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundaries='area=dbh*n; selected value-copy/PRT; no-op fusion on separated PFT/layer cases; total litter from native termination predicates')
    path=ROOT/'gpu_ctsm/fixtures/canopy_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
