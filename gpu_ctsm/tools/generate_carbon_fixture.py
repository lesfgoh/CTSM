"""Compile extracted FATES respiration, growth tax and storage allocation blocks."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
FILES={
 'leaf':ROOT/'src/fates/biogeophys/LeafBiophysicsMod.F90',
 'allometry':ROOT/'src/fates/biogeochem/FatesAllometryMod.F90',
 'plant':ROOT/'src/fates/biogeophys/FatesPlantRespPhotosynthMod.F90',
 'main':ROOT/'src/fates/main/EDMainMod.F90',
 'accumulate':ROOT/'src/fates/biogeophys/EDAccumulateFluxesMod.F90',
 'allocation':ROOT/'src/fates/parteh/PRTAllometricCarbonMod.F90'}

def main():
    source={k:p.read_text() for k,p in FILES.items()}
    fraction=next(line for line in source['allometry'].splitlines() if line.strip().startswith('frac = max(0._r8, c_store /'))
    leaf=source['leaf'];a=leaf.index('    if( frac .lt. 1._r8 )then',leaf.index('  subroutine LowstorageMainRespReduction'))
    reduction=leaf[a:leaf.index('  end subroutine LowstorageMainRespReduction',a)]
    reduction=reduction.replace('lb_params%maintresp_reduction_curvature(ft)','curvature').replace('lb_params%maintresp_reduction_intercept(ft)','intercept')
    plant=source['plant']
    a=plant.index('                        sapw_c_undamaged =');b=plant.index('                        select case(hlm_parteh_mode)',a)
    pools=plant[a:b]
    a=plant.index('                           live_stem_n =',b);b=plant.index('                        case(carbon_nitrogen_phosphorus)',a)
    nitrogen=plant[a:b].replace('prt_params%nitr_stoich_p1(ft,prt_params%organ_param_id(sapw_organ))','sap_nc').replace('prt_params%nitr_stoich_p1(ft,prt_params%organ_param_id(fnrt_organ))','root_nc')
    a=plant.index('                        if ( int(woody(ft)) == itrue) then',plant.index('! Live stem MR'))
    b=plant.index('                        ! Part IX:',a)
    respiration=plant[a:b]
    replacements={'currentCohort%':'','bc_in(s)%t_veg_pa(ifp)':'tveg','bc_in(s)%t_soisno_sl(j)':'tsoil(j)',
        'bc_in(s)%nlevsoil':'nsoil','rootfr_ft(ft,j)':'rootfr(j)'}
    for old,new in replacements.items():respiration=respiration.replace(old,new)
    a=plant.index('  subroutine RootLayerNFixation(');b=plant.index('  end subroutine RootLayerNFixation',a)+len('  end subroutine RootLayerNFixation')
    fixation=plant[a:b].replace('prt_params%nfix_mresp_scfrac(ft)','nfix_fraction')
    daily=source['main'];a=daily.index('                currentCohort%resp_g_acc_hold = prt_params%grperc(ft) * &')
    growth=daily[a:daily.index('             else',a)]
    a=daily.index('             currentCohort%npp_acc       =',a)
    growth+=daily[a:daily.index('             currentCohort%npp_acc_hold',a)]
    growth=growth.replace('currentCohort%','').replace('prt_params%grperc(ft)','grperc')
    alloc=source['allocation'];a=alloc.index('         if( carbon_balance < 0.0_r8 ) then')
    allocation=alloc[a:alloc.index('      case (2)',a)]
    accum='\n'.join(line.replace('ccohort%','') for line in source['accumulate'].splitlines()
        if line.strip().startswith(('ccohort%gpp_acc  =','ccohort%resp_m_acc =','ccohort%sym_nfix_daily =')))
    assert len(accum.splitlines())==3
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),itrue=1,nsoil=3,hlm_days_per_year=365
real(r8),parameter::tfrz=273.15_r8,nearzero=1e-30_r8
integer::i,j,ft=1,woody(1)
real(r8)::frac,curvature,intercept,maintresp_reduction_factor,c_store,c_store_target
real(r8)::sapw_c,sapw_c_undamaged,sapw_c_bgw,sapw_c_agw,agb_frac,branch_frac,crown_reduction
real(r8)::sap_nc,root_nc,fnrt_c,live_stem_n,live_croot_n,fnrt_n,q10_mr,maintresp_nonleaf_baserate
real(r8)::tcwood,tcsoi,tveg,tsoil(nsoil),rootfr(nsoil),livestem_mr,livecroot_mr,froot_mr
real(r8)::fnrt_mr_layer,fnrt_mr_nfix_layer,nfix_layer,sym_nfix_tstep,dtime,nfix_fraction
real(r8)::gpp_acc,resp_m_acc,resp_g_acc_hold,npp_acc,grperc,gpp_tstep,resp_m_tstep,sym_nfix_daily
real(r8)::timesteps(3)=[900._r8,1800._r8,900._r8]
real(r8)::store_c,target_store_c,carbon_balance,store_c_flux,store_below_target,store_target_fraction
real(r8)::fractions(7)=[0._r8,.2_r8,.5_r8,1.2_r8,.9_r8,1._r8,.5_r8]
real(r8)::curves(7)=[0._r8,.5_r8,1._r8,1._r8,.3_r8,.5_r8,2._r8]
real(r8)::gross(4)=[1._r8,.8_r8,.5_r8,0._r8],mr(4)=[.2_r8,1._r8,.5_r8,0._r8]
real(r8)::stores(5)=[0._r8,5._r8,10._r8,2._r8,.1_r8],balances(5)=[1._r8,1._r8,1._r8,-1._r8,-1._r8]
intercept=.8_r8
do i=1,7
c_store=fractions(i)*10._r8;c_store_target=10._r8;curvature=curves(i)
if(i==6)then
c_store=.1_r8;c_store_target=0._r8
endif
'''+fraction+'\n'+reduction+'''
write(*,'(2(ES26.17E3,1X))')maintresp_reduction_factor,frac
enddo
sapw_c=3._r8;fnrt_c=.2_r8;agb_frac=.7_r8;branch_frac=.3_r8
sap_nc=.01_r8;root_nc=.02_r8;q10_mr=2._r8;maintresp_nonleaf_baserate=1e-6_r8
maintresp_reduction_factor=.6_r8;dtime=1800._r8
rootfr=[.2_r8,.3_r8,.5_r8];tsoil=[283.15_r8,293.15_r8,303.15_r8]
do i=1,4
woody=1;if(i==4)woody=0
tveg=293.15_r8+5._r8*real(i-1,r8)
nfix_fraction=.2_r8;if(i==2)nfix_fraction=0._r8
crown_reduction=0._r8;if(i==3)crown_reduction=.4_r8
'''+pools+nitrogen+respiration+'''
write(*,'(5(ES26.17E3,1X))')livestem_mr,livecroot_mr,froot_mr,sym_nfix_tstep/dtime,livestem_mr+livecroot_mr+froot_mr+2e-8_r8
enddo
grperc=.25_r8
do i=1,4
gpp_acc=gross(i);resp_m_acc=mr(i)
'''+growth+'''
write(*,'(2(ES26.17E3,1X))')resp_g_acc_hold/real(hlm_days_per_year,r8),npp_acc
enddo
do i=1,5
store_c=stores(i);target_store_c=10._r8;carbon_balance=balances(i)
'''+allocation+'''
write(*,'(3(ES26.17E3,1X))')store_c,carbon_balance,store_c_flux
enddo
gpp_acc=0._r8;resp_m_acc=0._r8;sym_nfix_daily=0._r8
do i=1,3
gpp_tstep=1e-6_r8*timesteps(i);resp_m_tstep=2e-7_r8*timesteps(i);sym_nfix_tstep=3e-9_r8*timesteps(i)
'''+accum+'''
enddo
write(*,'(3(ES26.17E3,1X))')gpp_acc,resp_m_acc,sym_nfix_daily
contains
'''+fixation+'\nend program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-carbon-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    metadata=dict(source_sha256={str(FILES[k].relative_to(ROOT)):hashlib.sha256(v.encode()).hexdigest() for k,v in source.items()},
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    result=dict(metadata=metadata,reduction=rows[:7],maintenance=rows[7:11],daily_budget=rows[11:15],storage=rows[15:20],accumulation=rows[20])
    path=ROOT/'gpu_ctsm/fixtures/carbon_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)
if __name__=='__main__':main()
