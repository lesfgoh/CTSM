"""Compile source phase-three block, growth derivative, Euler and allometry checks."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
from generate_vegetation_fixture import ROOT,FILES
from generate_woody_fixture import make_woody_program,routine


def main():
    src={k:p.read_text() for k,p in FILES.items()}
    integrator=ROOT/'src/fates/main/FatesIntegratorsMod.F90'
    src['integrator']=integrator.read_text()
    code=make_woody_program(src)
    code=code.replace('module FatesConstantsMod\nimplicit none',
        'module FatesConstantsMod\nimplicit none\ninteger,parameter::fates_r8=kind(1.d0)')
    code=code.replace('program fixture\n\nimplicit none','program fixture\nuse FatesConstantsMod,only:calloc_abs_error\nimplicit none')
    code=code.replace('type params_type\n','''type params_type
real(r8)::allom_l2fr(1),seed_alloc(1),seed_alloc_mature(1),dbh_repro_threshold(1),repro_alloc_a(1),repro_alloc_b(1)
''',1)
    declarations='''integer,parameter::leaf_c_id=1,fnrt_c_id=2,sapw_c_id=3,store_c_id=4,repro_c_id=5,struct_c_id=6,dbh_id=7
integer,parameter::ac_bc_in_id_pft=1,ac_bc_in_id_ctrim=2,ac_bc_in_id_lstat=3,ac_bc_in_id_cdamage=4
integer,parameter::ac_bc_in_id_efleaf=5,ac_bc_in_id_effnrt=6,ac_bc_in_id_efstem=7
integer,parameter::leaves_on=2,leaves_off=1,leaves_shedding=3
integer,parameter::default_regeneration=1,TRS_regeneration=2,TRS_no_seedling_dyn=3
integer,parameter::max_substeps=300,ODESolve=2,max_states=7
real(r8),parameter::mm_per_cm=10._r8,min_max_dbh_for_trees=15._r8,max_trunc_error=1._r8
character(len=*),parameter::fmti='(a,i12)',fmt0='(a,es16.8)',fmth='(a)',fmtg='(a,l1,3es16.8)'
real(r8)::dbh,repro_c,intgr_params(7),c_pool(7),c_pool_out(7),totalC,deltaC,ode_opt_step
real(r8)::leaf_c0(3),fnrt_c0,sapw_c0,store_c0,struct_c0,repro_c0,repro_c_flux,flux_adj,eroot
real(r8)::target_agw_c,target_bgw_c,sapw_area
integer::ierr,nsteps,leaf_status,hlm_regeneration_model
logical::c_mask(7),grow_leaf,grow_fnrt,grow_sapw,grow_store,grow_struct,step_pass
logical,parameter::verbose_logging=.false.
'''
    code=code.replace('prt_params%allom_dbh_maxheight=30._r8\n',declarations+'\nprt_params%allom_dbh_maxheight=30._r8\n',1)
    alloc=src['allocation'];start=alloc.index('      case (3)',alloc.index('select_phase:'))+len('      case (3)')
    end=alloc.index('         end if if_carbon_increment',start)+len('         end if if_carbon_increment')
    block=alloc[start:end].replace('this%ode_opt_step','ode_opt_step')
    fields={'ctrim':'canopy_trim','pft':'ipft','cdamage':'damage','lstat':'leaf_status',
        'efleaf':'eleaf','effnrt':'eroot','efstem':'elong'}
    for key,value in fields.items():
        for kind in ('rval','ival'):
            block=block.replace('this%bc_in(ac_bc_in_id_'+key+')%'+kind,value)
    for old,new in [('elongf_leaf','eleaf'),('elongf_fnrt','eroot'),('elongf_stem','elong'),('crowndamage','damage')]:
        block=block.replace(old,new)
    body='''
do k=1,18
 prt_params%allom_hmode=3;prt_params%allom_lmode=2;prt_params%allom_fmode=1;prt_params%allom_stmode=1
 prt_params%allom_amode=3;prt_params%allom_smode=1;prt_params%allom_cmode=1
 prt_params%allom_agb2=.98_r8;prt_params%allom_dbh_maxheight=30._r8
 prt_params%allom_l2fr=1.2_r8;prt_params%seed_alloc=.1_r8;prt_params%seed_alloc_mature=.2_r8
 prt_params%dbh_repro_threshold=10._r8;prt_params%repro_alloc_a=.02_r8;prt_params%repro_alloc_b=-2._r8
 prt_params%allom_la_per_sa_int=10._r8;prt_params%allom_la_per_sa_slp=.1_r8
 dbh=10._r8;damage=1;eleaf=1._r8;eroot=1._r8;elong=1._r8;leaf_status=leaves_on
 canopy_trim=.6_r8;l2fr=1.2_r8;carbon_balance=.1_r8;is_hydecid_dormant=.false.;hlm_regeneration_model=1
 if(k==2)carbon_balance=10._r8
 if(k==4)then
 prt_params%allom_smode=2;elong=.5_r8;eleaf=.8_r8;eroot=.4_r8
 endif
 if(k==5)hlm_regeneration_model=2
 if(k==6)dbh=9._r8
 if(k==7)dbh=12._r8
 if(k==8)then
 prt_params%allom_amode=5;prt_params%allom_smode=2
 endif
 if(k==14)prt_params%allom_amode=1
 if(k==15)prt_params%allom_amode=2
 if(k==16)prt_params%allom_amode=4
 if(k==17)then
 prt_params%allom_fmode=2;prt_params%allom_stmode=2;damage=2
 eleaf=.8_r8;eroot=.4_r8;elong=.5_r8
 endif
 if(k==18)then
 hlm_regeneration_model=3;prt_params%allom_dbh_maxheight=14._r8
 endif
 if(k==9)then
 leaf_status=leaves_off;is_hydecid_dormant=.true.
 endif
 if(k==10)leaf_status=leaves_shedding
 if(k==11)carbon_balance=1.e-10_r8
 if(k==12)then
 dbh=40._r8;prt_params%allom_lmode=3;prt_params%allom_amode=2;prt_params%allom_smode=2
 prt_params%allom_agb2=0._r8
 endif
 call bleaf(dbh,ipft,damage,canopy_trim,eleaf,target_leaf_c)
 call bfineroot(dbh,ipft,canopy_trim,l2fr,eroot,target_fnrt_c)
 call bsap_allom(dbh,ipft,damage,canopy_trim,elong,sapw_area,target_sapw_c)
 call bagw_allom(dbh,ipft,damage,elong,target_agw_c)
 call bbgw_allom(dbh,ipft,elong,target_bgw_c)
 call bdead_allom(target_agw_c,target_bgw_c,target_sapw_c,ipft,target_struct_c)
 call bstore_allom(dbh,ipft,damage,canopy_trim,target_store_c)
 leaf_c=target_leaf_c*[.3_r8,.4_r8,.3_r8];fnrt_c=target_fnrt_c;sapw_c=target_sapw_c
 store_c=target_store_c;struct_c=target_struct_c;repro_c=.02_r8
 if(k==3)then
 leaf_c=leaf_c+1._r8/3._r8;fnrt_c=fnrt_c+1._r8
 endif
 if(k==13)then
 leaf_c=leaf_c+1._r8/3._r8;fnrt_c=fnrt_c+1._r8;sapw_c=sapw_c+1._r8
 store_c=store_c+1._r8;struct_c=struct_c+1._r8
 endif
 leaf_c0=leaf_c;fnrt_c0=fnrt_c;sapw_c0=sapw_c;store_c0=store_c;struct_c0=struct_c;repro_c0=repro_c
 if(is_hydecid_dormant)then
 target_leaf_c=0._r8;target_fnrt_c=0._r8;target_sapw_c=0._r8;target_struct_c=0._r8
 target_store_c=target_store_c+max(0._r8,carbon_balance)
 endif
 nsteps=0;grow_leaf=.false.;grow_fnrt=.false.;grow_sapw=.false.;grow_store=.false.;grow_struct=.false.
'''+block+'''
 write(*,'(15(ES26.17E3,1X))')sum(leaf_c),fnrt_c,sapw_c,store_c,repro_c,struct_c,dbh,carbon_balance, &
 real(nsteps,r8),merge(1._r8,0._r8,grow_leaf),merge(1._r8,0._r8,grow_fnrt), &
 merge(1._r8,0._r8,grow_sapw),merge(1._r8,0._r8,grow_store),merge(1._r8,0._r8,grow_struct),leaf_c(1)
enddo
'''
    code=code.replace('contains\ninteger function fates_log()',body+'\ncontains\ninteger function fates_log()',1)
    allocation=src['allocation'];a=allocation.index('  function AllomCGrowthDeriv(');b=allocation.index('   end function AllomCGrowthDeriv',a)+len('   end function AllomCGrowthDeriv')
    routines='\n'.join([allocation[a:b],routine(allocation,'TargetAllometryCheck'),
        routine(src['allometry'],'CheckIntegratedAllometries'),routine(src['integrator'],'Euler')])
    # RKF45 is an unselected source branch; keep a hard-failing harness stub.
    routines+='''
subroutine RKF45(f,y,mask,dx,x,error,params,out,opt,passed)
interface
function f(y,mask,x,params)result(dydx)
import r8
real(r8),intent(in)::y(:),x,params(:)
logical,intent(in)::mask(:)
real(r8)::dydx(size(y))
end function
end interface
real(r8)::y(:),dx,x,error,params(:),out(:),opt
logical::mask(:),passed
error stop 'unselected RKF45 fixture branch'
end subroutine
'''
    code=code.replace('\nend program\n','\n'+routines+'\nend program\n')
    with tempfile.TemporaryDirectory(prefix='ctsm-growth-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[]
        result=subprocess.run([str(build/'fixture')],text=True,capture_output=True)
        if result.returncode:
            print(result.stdout[-6000:]);print(result.stderr);result.check_returncode()
        for line in result.stdout.splitlines():
            if not line.strip() or 'dbh counter:' in line:continue
            rows.append([float(v) for v in line.split()])
        failure_code=code.replace('do k=1,18','do k=2,2').replace('if(k==2)carbon_balance=10._r8','if(k==2)carbon_balance=100._r8')
        (build/'failure.F90').write_text(failure_code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','failure.F90','-o','failure'],cwd=build,check=True)
        failure=subprocess.run([str(build/'failure')],text=True,capture_output=True)
        assert failure.returncode!=0 and 'Plant Growth Integrator could not find' in failure.stdout
    assert len(rows)==90
    files=dict(FILES,integrator=integrator)
    metadata=dict(source_sha256={str(files[k].relative_to(ROOT)):hashlib.sha256(v.encode()).hexdigest() for k,v in src.items()},
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary_assumptions=dict(crown_reduction_for_class_2=.25,branch_fraction=.3,
            integrator='source selected Euler; unselected RKF45 hard-failing stub',allometry_error_kgC=1.))
    path=ROOT/'gpu_ctsm/fixtures/growth_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,phase_three=rows[72:],source_failure=dict(carbon_balance=100.,max_substeps=300,returncode=failure.returncode)),indent=2)+'\n');print(path)
if __name__=='__main__':main()
