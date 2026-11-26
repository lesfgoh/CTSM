"""Compile native SiteOxAere and non-lake ebullition with pinned constants."""
import hashlib,json,shutil,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'
CONSTANTS=ROOT/'src/main/clm_varcon.F90'
SHARED=ROOT/'tools/mksurfdata_esmf/src'


def main():
    source=SOURCE.read_text();a=source.index('  subroutine SiteOxAere(')
    aere=source[a:source.index('  end subroutine SiteOxAere',a)+len('  end subroutine SiteOxAere')]
    aere='\n'.join(line for line in aere.splitlines() if not line.lstrip().startswith('use '))+'\n'
    a=source.index('      bubble_f = 0.57_r8',source.index('  subroutine ch4_ebul'))
    ebul=source[a:source.index('    end associate',a)]
    ebul=ebul.replace('               if (vgc > vgc_max * bubble_f)',
        '               pressure_ref(c,j)=pressure\n               ratio_ref(c,j)=vgc\n               if (vgc > vgc_max * bubble_f)')
    a=source.index('            do j = 1,nlevsoi',source.index('            call SiteOxAere',source.index('  subroutine ch4_aere')))
    cap=source[a:source.index('         end do\n      end if ! not lake',a)]
    acases=[];ecases=[];ccases=[]
    def acase(name,**kw):
        c=dict(name=name,porosity=[.45,.5,.5],water_volume=[.1,.3,.5],temperature=[280.,290.,300.],
            methane=[.01,.1,1.],oxygen=[.01,.02,.03],effective_roots=[.2,.3,.5],root_fraction=[.5,.3,.2],
            nodes=[.04,.18,.4],thickness=[.1,.2,.3],transpiration=.001,annual_npp=600.,ground_conductance=.01,
            atmospheric_methane=8e-5,atmospheric_oxygen=8.6,tiller_porosity=.3,
            aboveground_npp=1e-5,belowground_npp=2e-5,unsaturated_ratio=.2,minimum_porosity=.001,area_scale=1.,path_resistance=1.,
            jwt=0,saturated=False,vegetated=True,transpiration_loss=True,prognostic_oxidation=True)
        c.update(kw);acases.append(c)
    acase('sequential_unsaturated_porosity')
    acase('saturated_no_porosity_decay',saturated=True)
    acase('warm_layers_only_mutate',temperature=[270.,290.,300.])
    acase('below_water_table_only',jwt=2)
    acase('all_above_water_table',jwt=3)
    acase('bare_patch',vegetated=False)
    acase('negative_transpiration',transpiration=-.001)
    acase('transpiration_off',transpiration_loss=False)
    acase('fixed_aere_oxidation',prognostic_oxidation=False)
    acase('missing_annual_npp_ratio',aboveground_npp=None,belowground_npp=None)
    acase('nonpositive_npp_ratio_fallback',aboveground_npp=-1.,belowground_npp=2e-5)
    acase('negative_annual_npp',annual_npp=-10.)
    acase('no_ground_conductance',ground_conductance=0.)
    acase('no_roots_epsilon_conductance',root_fraction=[0.,0.,0.],effective_roots=[0.,0.,0.])
    acase('no_backwards_diffusion',methane=[0.,0.,0.],oxygen=[10.,10.,10.])
    acase('oversaturated_water',water_volume=[.6,.6,.6])
    acase('porosity_minimum_floor',unsaturated_ratio=0.)
    def ecase(name,**kw):
        c=dict(name=name,methane=[.1,1.,10.],temperature=[280.,290.,300.],porosity=[.45,.5,.5],nodes=[.04,.18,.4],
            interfaces=[0.,.1,.3,.6],water_table_layer=0,atmospheric_pressure=101325.,surface_water=20.,surface_fraction=.2,
            maximum_saturation=.9,timestep=1800.,saturated=False);c.update(kw);ecases.append(c)
    ecase('ordinary_unsaturated')
    ecase('saturated_pond_pressure',saturated=True)
    ecase('no_surface_fraction',saturated=True,surface_fraction=0.)
    ecase('no_pond_water',saturated=True,surface_water=0.)
    ecase('partial_water_table',water_table_layer=1)
    ecase('all_above_water_table',water_table_layer=3)
    ecase('freezing_gate',temperature=[270.,273.15,273.15001])
    ecase('zero_methane',methane=[0.,0.,0.])
    ecase('strong_supersaturation',methane=[100.,100.,100.])
    ecase('low_air_pressure',atmospheric_pressure=60000.)
    ecase('timestep_scaling',timestep=3600.)
    ecase('zero_threshold',maximum_saturation=0.)
    for name,dt,weights,concentration,production in [
            ('patch_limits_before_weighting',1800.,[.2,.8],[.01,.1,1.],[1e-7,2e-7,3e-7]),
            ('no_production',1800.,[.5,.5],[.01,.1,1.],[0.,0.,0.]),
            ('zero_stock_with_production',3600.,[1.,0.],[0.,0.,0.],[1e-6,2e-6,3e-6])]:
        ccases.append(dict(name=name,timestep=dt,patch_weights=weights,methane=concentration,production=production,
            diffusion=[[1e-6,1e-7,1e-8],[1.,1.,1.]],transpiration=[[1e-8,1e-7,1e-6],[2.,2.,2.]],
            oxygen_import=[[1e-6,2e-6,3e-6],[4e-6,5e-6,6e-6]]))
    con=CONSTANTS.read_text();decl=[]
    for line in con.splitlines():
        if any(s in line for s in [':: c_h_inv(', 'data c_h_inv(', ':: kh_theta(', 'data kh_theta(', ':: kh_tbase =',
            ':: d_con_g(', 'data (d_con_g(']):decl.append(line.replace(', public',''))
    real=lambda x:f'{float(x):.17e}_r8'
    arr=lambda vs:'['+','.join(real(v) for v in vs)+']'
    code='''program reference
use shr_kind_mod,only:r8=>shr_kind_r8
use shr_const_mod,only:rpi=>SHR_CONST_PI,grav=>SHR_CONST_G,tfrz=>SHR_CONST_TKFRZ,denh2o=>SHR_CONST_RHOFW,SHR_CONST_RGAS
implicit none
integer,parameter::nlevsoi=3,ngases=3,num_methc=1
real(r8),parameter::rgasLatm=.0821_r8,spval=1.e36_r8
logical,parameter::lake=.false.
logical::transpirationloss,use_aereoxid_prog,is_vegetated
integer::sat,jwt(1),i,j,c,p,fc,filter_methc(1)=[1]
type parameter_type
real(r8)::unsat_aere_ratio,porosmin,scale_factor_aere,rob
end type
type(parameter_type)::params_inst
real(r8)::watsat(1,3),h2osoi_vol(1,3),t_soisno(1,3),conc_ch4(1,3),conc_o2(1,3),rootr(3),rootfr(3),z(1,3),dz(1,3),zi(1,0:3)
real(r8)::wtcol(2),ch4_prod_depth(1,3),ch4_aere_depth(1,3),ch4_tran_depth(1,3),o2_aere_depth(1,3),aeretran
real(r8)::qflx_tran_veg,annsum_npp,annavg_agnpp,annavg_bgnpp,elai=1._r8,poros_tiller,grnd_ch4_cond,c_atm(2),tranloss(3),aere(3),oxaere(3)
real(r8)::dtime,vgc,vgc_min,k_h_inv,k_h,k_h_cc,pressure,bubble_f,ebul_timescale,vgc_max,rgasm
real(r8)::forc_pbot(1),h2osfc(1),frac_h2osfc(1),lakedepth(1),lake_icefrac(1,3),ch4_ebul_depth(1,3),pressure_ref(1,3),ratio_ref(1,3)
'''+ '\n'.join(decl)+'\nrgasm=SHR_CONST_RGAS/1000._r8\n'
    for c in acases:
        for lhs,key in [('watsat(1,:)','porosity'),('h2osoi_vol(1,:)','water_volume'),('t_soisno(1,:)','temperature'),('conc_ch4(1,:)','methane'),
            ('conc_o2(1,:)','oxygen'),('rootr','effective_roots'),('rootfr','root_fraction'),('z(1,:)','nodes'),('dz(1,:)','thickness')]:code+=lhs+'='+arr(c[key])+'\n'
        for lhs,key in [('qflx_tran_veg','transpiration'),('annsum_npp','annual_npp'),('grnd_ch4_cond','ground_conductance'),('poros_tiller','tiller_porosity'),
            ('params_inst%unsat_aere_ratio','unsaturated_ratio'),('params_inst%porosmin','minimum_porosity'),('params_inst%scale_factor_aere','area_scale'),('params_inst%rob','path_resistance')]:code+=lhs+'='+real(c[key])+'\n'
        code+='c_atm='+arr([c['atmospheric_methane'],c['atmospheric_oxygen']])+'\n'
        for lhs,key in [('annavg_agnpp','aboveground_npp'),('annavg_bgnpp','belowground_npp')]:code+=lhs+'='+('spval' if c[key] is None else real(c[key]))+'\n'
        for lhs,key in [('is_vegetated','vegetated'),('transpirationloss','transpiration_loss'),('use_aereoxid_prog','prognostic_oxidation')]:code+=lhs+'='+('.true.' if c[key] else '.false.')+'\n'
        code+=f'jwt={c["jwt"]}\nsat={int(c["saturated"])}\n'
        code+='''call SiteOxAere(is_vegetated,watsat(1,:),h2osoi_vol(1,:),t_soisno(1,:),conc_ch4(1,:),rootr,qflx_tran_veg,jwt(1), &
annsum_npp,annavg_agnpp,annavg_bgnpp,elai,poros_tiller,rootfr,grnd_ch4_cond,conc_o2(1,:),c_atm,z(1,:),dz(1,:),sat,tranloss,aere,oxaere)
write(*,*) tranloss
write(*,*) aere
write(*,*) oxaere
write(*,*) poros_tiller
'''
    for c in ecases:
        for lhs,key in [('conc_ch4(1,:)','methane'),('t_soisno(1,:)','temperature'),('watsat(1,:)','porosity'),('z(1,:)','nodes'),('zi(1,:)','interfaces')]:code+=lhs+'='+arr(c[key])+'\n'
        for lhs,key in [('forc_pbot','atmospheric_pressure'),('h2osfc','surface_water'),('frac_h2osfc','surface_fraction'),('vgc_max','maximum_saturation'),('dtime','timestep')]:code+=lhs+'='+real(c[key])+'\n'
        code+=f'jwt={c["water_table_layer"]}\nsat={int(c["saturated"])}\npressure_ref=0._r8\nratio_ref=0._r8\n'+ebul+'\nwrite(*,*) ch4_ebul_depth\nwrite(*,*) pressure_ref\nwrite(*,*) ratio_ref\n'
    for case in ccases:
        code+='conc_ch4(1,:)='+arr(case['methane'])+'\nch4_prod_depth(1,:)='+arr(case['production'])+'\nwtcol='+arr(case['patch_weights'])+'\ndtime='+real(case['timestep'])+'\nc=1\n'
        code+='ch4_aere_depth=0._r8\nch4_tran_depth=0._r8\no2_aere_depth=0._r8\n'
        for patch in range(2):
            code+=f'p={patch+1}\n'
            for lhs,key in [('aere','diffusion'),('tranloss','transpiration'),('oxaere','oxygen_import')]:code+=lhs+'='+arr(case[key][patch])+'\n'
            code+=cap+'\n'
        code+='write(*,*) ch4_aere_depth\nwrite(*,*) ch4_tran_depth\nwrite(*,*) o2_aere_depth\n'
    code+='contains\n'+aere+'\nend program\n' 
    dependencies=[SHARED/'shr_kind_mod.F90',SHARED/'shr_const_mod.F90']
    with tempfile.TemporaryDirectory() as td:
        build=Path(td);(build/'ref.f90').write_text(code)
        for path in dependencies:shutil.copy(path,build/path.name)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',*[p.name for p in dependencies],'ref.f90','-o','ref'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'ref')],text=True).splitlines()
    cursor=0
    for c in acases:
        c['expected']={key:[float(v) for v in rows[cursor+i].split()] for i,key in enumerate(['transpiration','diffusion','oxygen_import','final_tiller_porosity'])};cursor+=4
    for c in ecases:
        c['expected']={key:[float(v) for v in rows[cursor+i].split()] for i,key in enumerate(['rate','pressure','saturation_ratio'])};cursor+=3
    for c in ccases:
        c['expected']={key:[float(v) for v in rows[cursor+i].split()] for i,key in enumerate(['methane','transpiration','oxygen_import'])};cursor+=3
    assert cursor==len(rows)
    path=ROOT/'gpu_ctsm/fixtures/methane_exchange_reference.json'
    path.write_text(json.dumps(dict(scope='Native complete SiteOxAere and non-lake ch4_ebul calculation body with original Henry/diffusion/shared constants; explicit diagnostic inputs',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,CONSTANTS,*dependencies)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],aerenchyma=acases,ebullition=ecases,column=ccases),indent=2)+'\n')
    print(f'Wrote {len(acases)} aerenchyma and {len(ecases)} ebullition, {len(ccases)} column-cap compiled cases to {path}')


if __name__=='__main__':main()
