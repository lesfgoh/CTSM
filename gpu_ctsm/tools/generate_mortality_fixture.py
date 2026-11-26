"""Compile selected original non-hydraulic FATES mortality bodies."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDMortalityFunctionsMod.F90'
ALLOMETRY=ROOT/'src/fates/biogeochem/FatesAllometryMod.F90'
PARAMETERS=dict(background=.02,hydraulic_scalar=.1,hydraulic_threshold=.2,
    starvation_scalar=.3,starvation_threshold=.5,cold_scalar=.2,freezing_tolerance=-5.,
    size_rate=.1,size_inflection=40.,age_rate=.05,age_inflection=80.)
NATIVE=dict(background='bmort',hydraulic_scalar='mort_scalar_hydrfailure',hydraulic_threshold='hf_sm_threshold',
    starvation_scalar='mort_scalar_cstarvation',starvation_threshold='mort_upthresh_cstarvation',
    cold_scalar='mort_scalar_coldstress',freezing_tolerance='freezetol',size_rate='mort_r_size_senescence',
    size_inflection='mort_ip_size_senescence',age_rate='mort_r_age_senescence',age_inflection='mort_ip_age_senescence')


def main():
    source=SOURCE.read_text();allometry=ALLOMETRY.read_text()
    def block(start,stop,text=source):
        a=text.index(start);return text[a:text.index(stop,a)]
    dormant=block('    is_decid_dormant =','    ! Size Dependent')
    size=block('    mort_r_size_senescence =','    ! Damage dependent mortality')
    hydro=block('          if ( (.not. is_decid_dormant)', '\n       end if\n\n       ! Carbon Starvation')
    hydro=block('       hf_sm_threshold =','       hf_flc_threshold =')+hydro
    starvation=block('          select case (hlm_mort_cstarvation_model)','\n       else\n          write(fates_log()')
    a=starvation.index('          case default');b=starvation.index('          end select',a)
    starvation=starvation[:a]+starvation[b:]
    cold=block('    temp_in_C =','       !mortality_rates')
    roots=block('   max_soil_ind = 1','      \n   return\n end subroutine get_thaw')
    start=roots.index('   call set_root_fraction');stop=roots.index(')',start)+1
    roots=roots[:start]+roots[stop:]
    fraction=block('    frac = max(0._r8,','\n\n  end subroutine storage_fraction',allometry)
    fraction=fraction.replace('c_store_target','target').replace('c_store','storage')
    body='\n'.join((roots,dormant,size,hydro,fraction,starvation,cold))
    population=block('    if (currentCohort%canopy_layer > 1)then','    return\n\n end subroutine Mortality_Derivative')
    population=population.replace('ExemptTreefallDist(currentCohort)','(.not.woody)')
    for old,new in {'currentCohort%canopy_layer':'canopy_layer','currentCohort%lmort_direct':'logging_direct',
            'currentCohort%lmort_collateral':'logging_collateral','currentCohort%lmort_infra':'logging_infra',
            'currentCohort%dndt':'dndt','currentCohort%n':'number','hlm_freq_day':'frequency'}.items():
        population=population.replace(old,new)
    for name,native in NATIVE.items():body=body.replace(f'EDPftvarcon_inst%{native}(cohort_in%pft)',name)
    for old,new in {'cohort_in%dbh':'dbh','cohort_in%coage':'age','prt_params%phen_leaf_habit(cohort_in%pft)':'habit',
            'cohort_in%status_coh':'status','btran_ft(cohort_in%pft)':'btran',
            'bc_in%t_soisno_sl':'soil','site_in%rootfrac_scr':'root','bc_in%nlevsoil':'4'}.items():body=body.replace(old,new)
    assert 'call ' not in body and '%' not in body, '\n'.join(line for line in body.splitlines() if 'call ' in line or '%' in line)
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),ihard_season_decid=2,ihard_stress_decid=3,isemi_stress_decid=4,leaves_off=1,cstarvation_model_lin=1,cstarvation_model_exp=2
real(r8),parameter::nearzero=1.e-30_r8,fates_check_param_set=9.9e32_r8,tfrz=273.15_r8,soil_tfrz_thresh=-2._r8,frost_mort_buffer=5._r8
real(r8)::storage,target,dbh,age,btran,mean_temp,soil(4),root(4),frac,cumrootfrac,hmort_thaw_frac_threshold,hf_sm_threshold
real(r8)::cmort,hmort,bmort,frmort,smort,asmort,mort_r_size_senescence,mort_ip_size_senescence,mort_r_age_senescence,mort_ip_age_senescence,temp_in_C,temp_dep_fraction
real(r8)::'''+','.join(PARAMETERS)+'''
real(r8)::number,mortality_disturbance_fraction,frequency,logging_direct,logging_collateral,logging_infra,dndt_logging,dndt,dgmort,next_number
integer::habit,status,hlm_mort_cstarvation_model,max_soil_ind,i_soil,ios
integer::canopy_layer
logical::is_decid_dormant,woody
do
read(*,*,iostat=ios) storage,target,dbh,age,btran,mean_temp,habit,status,hlm_mort_cstarvation_model,root,soil,'''+','.join(PARAMETERS)+''',number,canopy_layer,woody,mortality_disturbance_fraction,frequency,logging_direct,logging_collateral,logging_infra
if(ios/=0)exit
bmort=background
'''+body+'''
dgmort=0._r8
'''+population+'''
next_number=max(0._r8,number+dndt*frequency)
write(*,'(10(ES26.17E3,1X))')bmort,cmort,hmort,frmort,smort,asmort,real(max_soil_ind,r8),minval(soil(1:max_soil_ind)),dndt,next_number
enddo
end program
'''
    cases=[]
    for index in range(12):
        case=dict(storage=.2,target=1.,dbh=20.,age=30.,btran=.1,mean_temp=298.15,
            habit=1,status=2,model=1+index%2,root=[.1,.2,.3,.4],soil=[298.15]*4,parameters=PARAMETERS.copy())
        if index==1:case['storage']=0.
        if index==2:case['storage']=2.
        if index==3:case.update(habit=2,status=1)
        if index==4:case['soil'][2]=270.
        if index==5:case.update(root=[.8,.1,.05,.05],soil=[298.15,268.,268.,268.])
        if index==6:case['parameters']['hydraulic_threshold']=0.
        if index==7:case['soil'][0]=271.15
        if index==8:case['parameters'].update(size_inflection=9.9e32,age_inflection=9.9e32)
        if index==9:case.update(dbh=40.,age=80.,mean_temp=270.)
        if index==10:case.update(storage=-.1)
        if index==11:case.update(storage=100.,target=0.)
        case['population']=dict(number=100.+index,canopy_layer=1+index%2,woody=index%3!=0,
            disturbance_fraction=.3,years_per_day=1./365.,logging_fraction=.003 if index==3 else 0.)
        cases.append(case)
    rows=[]
    for c in cases:
        values=[c[k] for k in ('storage','target','dbh','age','btran','mean_temp','habit','status','model')]+c['root']+c['soil']+list(c['parameters'].values())
        p=c['population']
        suffix=[p['number'],p['canopy_layer'],'.true.' if p['woody'] else '.false.',p['disturbance_fraction'],
            p['years_per_day'],p['logging_fraction']/3.,2.*p['logging_fraction']/3.,0.]
        rows.append(' '.join(str(x) for x in values+suffix))
    with tempfile.TemporaryDirectory(prefix='fates-mortality-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        output=subprocess.check_output([str(build/'fixture')],input='\n'.join(rows)+'\n',text=True)
    for c,row in zip(cases,output.splitlines()):c['expected']=[float(x) for x in row.split()]
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,ALLOMETRY)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],selection='normal physiology, non-hydraulic, damage off')
    path=ROOT/'gpu_ctsm/fixtures/mortality_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
