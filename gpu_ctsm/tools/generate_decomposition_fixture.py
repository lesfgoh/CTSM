"""Compile selected CENTURY/FATES cascade, rate and carbon source blocks."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BGC=ROOT/'src/soilbiogeochem/SoilBiogeochemDecompCascadeBGCMod.F90'
POT=ROOT/'src/soilbiogeochem/SoilBiogeochemPotentialMod.F90'
ACT=ROOT/'src/soilbiogeochem/SoilBiogeochemDecompMod.F90'
UPDATE=ROOT/'src/biogeochem/CNCStateUpdate1Mod.F90'


def main():
    bgc=BGC.read_text();pot=POT.read_text();act=ACT.read_text();update=UPDATE.read_text()
    a=bgc.index('      ! some of these are dependent on the soil texture properties')
    texture=bgc[a:bgc.index('      initial_stock_soildepth',a)]
    a=bgc.index('      f_s2s1 =');paths=bgc[a:bgc.index('      ! some of these',a)]
    a=bgc.index('      i_l1s1 = 1');indices=bgc[a:bgc.index('      if (.not. use_fates) then',a)]
    a=bgc.index('      k_l1 =');base=bgc[a:bgc.index('     ! calc ref rate',a)]
    a=bgc.index('            decomp_k(c,j,i_met_lit) =');rates=bgc[a:bgc.index('            ! same for cwd',a)]
    a=bgc.index('      pathfrac_decomp_cascade(bounds%begc:bounds%endc,1:nlevdecomp,i_l1s1)')
    coefficients=bgc[a:bgc.index('    end associate',a)]
    a=pot.index('               if (decomp_cpools_vr(c,j,cascade_donor_pool(k)) > 0._r8 .and.')
    potential=pot[a:pot.index('                  if ( .not. floating_cn_ratio_decomp_pools',a)]
    a=act.index('                     p_decomp_cpool_loss(c,j,k) = p_decomp_cpool_loss(c,j,k) * fpi_vr(c,j)')
    limit=act[a:act.index('                     if (use_soil_matrixcn)',a)]
    a=act.index('                  decomp_cascade_hr_vr(c,j,k) = rf_decomp_cascade(c,j,k) * p_decomp_cpool_loss')
    actual=act[a:act.index('                  if (decomp_method == mimics_decomp)',a)]
    a=update.index('               do k = 1, ndecomp_cascade_transitions',update.index('               ! litter and SOM HR fluxes'))
    increment=update[a:update.index('\n            end if\n',a)]+'\n'
    cases=[]
    def case(name,**overrides):
        c=dict(name=name,sand=[0.,50.,100.],respiration_fractions=[.55,.5,.4,.55,.55,.55],
            lifetime_years=[.04,.1,.1,1.,10.,100.],days_per_year=365.,spinup_multiplier=[1.]*6,
            temperature=[.2,.5,1.],moisture=[1.,.7,.2],depth=[1.,.8,.5],oxygen=[1.,.5,.2],
            carbon=[[10.+j*2+i*3 for i in range(6)] for j in range(3)],
            input_flux=[[1e-6*(1+i+j) if i<3 else 0. for i in range(6)] for j in range(3)],
            mineral_nitrogen=[[1e-6*(1 if i%3==0 else -1 if i%3==1 else 0) for i in range(8)] for _ in range(3)],
            immobilization_fraction=[1.,.5,0.],timestep=1800.)
        c.update(overrides);cases.append(c)
    case('texture_and_selective_immobilization')
    case('one_day',timestep=86400.)
    case('all_nitrogen_satisfied',immobilization_fraction=[1.]*3)
    case('zero_immobilization',immobilization_fraction=[0.]*3)
    case('no_n_demand',mineral_nitrogen=[[0.]*8 for _ in range(3)])
    case('empty_pools_fresh_litter',carbon=[[0.]*6 for _ in range(3)],mineral_nitrogen=[[0.]*8 for _ in range(3)])
    case('cold_dry_inactive',moisture=[0.]*3,mineral_nitrogen=[[0.]*8 for _ in range(3)])
    case('zero_litter_input',input_flux=[[0.]*6 for _ in range(3)])
    case('texture_other',sand=[25.,60.,85.])
    case('explicit_acceleration',spinup_multiplier=[1.,1.,1.,1.,5.,20.])
    case('respiration_zero',respiration_fractions=[0.]*6)
    case('respiration_one',respiration_fractions=[1.]*6)
    real=lambda x:f'{float(x):.17e}_r8'
    array=lambda xs:'['+','.join(real(x) for x in xs)+']'
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlevdecomp=3,ndecomp_cascade_transitions=8,num_bgc_soilc=1
integer,parameter::i_met_lit=1,i_cel_lit=2,i_lig_lit=3,i_act_som=4,i_slo_som=5,i_pas_som=6,i_cwdl2=9,i_cwdl3=10
logical,parameter::use_fates=.true.
real(r8),parameter::secspday=86400._r8
type bounds_type
integer::begc=1,endc=1
end type
type params_type
real(r8)::tau_l1_bgc,tau_l2_l3_bgc,tau_s1_bgc,tau_s2_bgc,tau_s3_bgc
end type
type shared_type
real(r8)::tau_cwd=1._r8
end type
type con_type
character(20)::cascade_step_name(10)
end type
type flux_type
real(r8)::decomp_cpools_sourcesink_col(1,3,6),decomp_cascade_hr_vr_col(1,3,8),decomp_cascade_ctransfer_vr_col(1,3,8)
end type
type(bounds_type)::bounds
type(params_type)::params_inst
type(shared_type)::CNParamsShareInst
type(con_type)::decomp_cascade_con
type(flux_type)::cf_soil
integer::c,j,k,fc,i,filter_bgc_soilc(1)=[1],cascade_donor_pool(10),cascade_receiver_pool(10)
integer::i_l1s1,i_l2s1,i_l3s2,i_s1s2,i_s1s3,i_s2s1,i_s2s3,i_s3s1
real(r8)::cellsand(1,3),t,f_s1s2(1,3),f_s1s3(1,3),rf_s1s2(1,3),rf_s1s3(1,3),f_s2s1,f_s2s3
real(r8)::rf_l1s1,rf_l2s1,rf_l3s2,rf_s2s1,rf_s2s3,rf_s3s1,rf_cwdl2=0._r8,rf_cwdl3=0._r8,cwd_fcel=0._r8,cwd_flig=0._r8
real(r8)::pathfrac_decomp_cascade(1,3,10),rf_decomp_cascade(1,3,10),decomp_k(1,3,6)
real(r8)::t_scalar(1,3),w_scalar(1,3),o_scalar(1,3),depth_scalar(1,3),days_per_year,dt
real(r8)::k_l1,k_l2_l3,k_s1,k_s2,k_s3,k_frag
real(r8)::spinup_geogterm_l1(1),spinup_geogterm_l23(1),spinup_geogterm_s1(1),spinup_geogterm_s2(1),spinup_geogterm_s3(1)
real(r8)::decomp_cpools_vr(1,3,6),incoming(1,3,6),candidate(1,3,6)
real(r8)::p_decomp_cpool_loss(1,3,8),potential_copy(1,3,8),pmnf_decomp_cascade(1,3,8),fpi_vr(1,3)
real(r8)::decomp_cascade_hr_vr(1,3,8),decomp_cascade_ctransfer_vr(1,3,8)
'''+indices+paths
    def write(field,n):return f"write(*,'(*(ES26.17E3,1X))')(({field}(1,j,i),i=1,{n}),j=1,3)\n"
    def matrix(field,rows):return ''.join(f'{field}(1,{j+1},:)={array(row)}\n' for j,row in enumerate(rows))
    for cs in cases:
        code+='cellsand(1,:)='+array(cs['sand'])+'\n'+texture
        for name,value in zip(('rf_l1s1','rf_l2s1','rf_l3s2','rf_s2s1','rf_s2s3','rf_s3s1'),cs['respiration_fractions']):code+=name+'='+real(value)+'\n'
        code+=coefficients+write('pathfrac_decomp_cascade',8)+write('rf_decomp_cascade',8)
        for key,name in [('temperature','t_scalar'),('moisture','w_scalar'),('oxygen','o_scalar'),('depth','depth_scalar')]:code+=name+'(1,:)='+array(cs[key])+'\n'
        for name,value in zip(('tau_l1_bgc','tau_l2_l3_bgc','tau_s1_bgc','tau_s2_bgc','tau_s3_bgc'),[cs['lifetime_years'][i] for i in (0,1,3,4,5)]):code+='params_inst%'+name+'='+real(value)+'\n'
        for name,index in [('l1',0),('l23',1),('s1',3),('s2',4),('s3',5)]:code+=f'spinup_geogterm_{name}='+real(cs['spinup_multiplier'][index])+'\n'
        code+='days_per_year='+real(cs['days_per_year'])+'\n'+base
        code+='do j=1,3\ndo fc=1,1\nc=filter_bgc_soilc(fc)\n'+rates+'enddo\nenddo\n'+write('decomp_k',6)
        code+=matrix('decomp_cpools_vr',cs['carbon'])+matrix('incoming',cs['input_flux'])+matrix('pmnf_decomp_cascade',cs['mineral_nitrogen'])
        code+='fpi_vr(1,:)='+array(cs['immobilization_fraction'])+'\ndt='+real(cs['timestep'])+'\n'
        code+='do k=1,8\ndo j=1,3\nc=1\n'+potential+'else\np_decomp_cpool_loss(c,j,k)=0._r8\nendif\nenddo\nenddo\n'
        code+='potential_copy=p_decomp_cpool_loss\ndecomp_cascade_hr_vr=0._r8\ndecomp_cascade_ctransfer_vr=0._r8\n'
        code+='do k=1,8\ndo j=1,3\nc=1\nif(decomp_cpools_vr(c,j,cascade_donor_pool(k))>0._r8)then\n'
        code+='if(pmnf_decomp_cascade(c,j,k)>0._r8)then\n'+limit+'endif\n'+actual+'endif\nenddo\nenddo\n'
        code+='cf_soil%decomp_cpools_sourcesink_col=incoming*dt\ncf_soil%decomp_cascade_hr_vr_col=decomp_cascade_hr_vr\ncf_soil%decomp_cascade_ctransfer_vr_col=decomp_cascade_ctransfer_vr\n'
        code+='c=1\ndo j=1,3\n'+increment+'enddo\ncandidate=decomp_cpools_vr+cf_soil%decomp_cpools_sourcesink_col\n'
        for field,n in [('potential_copy',8),('p_decomp_cpool_loss',8),('decomp_cascade_hr_vr',8),
                ('decomp_cascade_ctransfer_vr',8),('cf_soil%decomp_cpools_sourcesink_col',6),('candidate',6),('pmnf_decomp_cascade',8)]:code+=write(field,n)
    code+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-decomposition-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-fmax-errors=4','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    fields=('path','respiration_fraction','rates','potential_loss','actual_loss','respiration','transfer','source_increment','carbon_after_reactions','mineral_nitrogen')
    assert len(rows)==len(cases)*len(fields)
    for i,c in enumerate(cases):c['expected']=dict(zip(fields,rows[i*10:(i+1)*10]))
    path=ROOT/'gpu_ctsm/fixtures/decomposition_reference.json'
    path.write_text(json.dumps(dict(scope='Extracted FATES CENTURY texture/path/rate constants, potential carbon loss, actual immobilizing-branch scaling and CNCStateUpdate1 source vector; prescribed upstream N demand/fpi, no vertical transport or full N solver',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (BGC,POT,ACT,UPDATE)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled decomposition cases to {path}')


if __name__=='__main__':main()
