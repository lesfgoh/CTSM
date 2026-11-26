"""Compile native ch4_tran Henry/storage/relative-concentration/soil D blocks."""
import hashlib,json,shutil,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'
CONSTANTS=ROOT/'src/main/clm_varcon.F90'
SHARED=ROOT/'tools/mksurfdata_esmf/src'


def main():
    text=SOURCE.read_text();a=text.index('      ! Set the Henry\'s Law coefficients',text.index('  subroutine ch4_tran'))
    henry=text[a:text.index('      ! Perform competition for oxygen',a)]
    a=text.index('      ! Calculate concentration relative to m^3 of air or water:',a)
    phase=text[a:text.index('      ! Loop over species',a)]
    a=text.index('         ! Determine gas diffusion and fraction of open pore',a)
    diffusion=text[a:text.index('         ! Set up coefficients for tridiagonal solver',a)]
    a=text.index('         ! Adjust the grnd_ch4_cond to keep it positive',text.index('  subroutine ch4_tran'))
    resistance=text[a:text.index('         ! Determine gas diffusion',a)]
    resistance=resistance.replace('                  spec_grnd_cond(c,s) =',
        '                  pond_ref(s)=pondres\n                  snow_ref(s)=snowres(c)\n                  spec_grnd_cond(c,s) =')
    cases=[]
    def case(name,**kw):
        c=dict(name=name,temperature=[280.,290.,300.],ground_temperature=285.,porosity=[.45,.5,.5],suction=[100.,200.,300.],
            exponent=[4.,6.,8.],water_volume=[.1,.3,.5],liquid=[10.,30.,80.],ice=[0.,20.,40.],organic_matter=[0.,50.,130.],
            thickness=[.1,.2,.3],concentration=[[.01,.1],[.1,.2],[1.,.3]],surface_concentration=[.02,.4],atmosphere=[8e-5,8.6],
            water_table_layer=1,saturated=False,freeze_out=False,saturation_power=2.,gas_scale=1.,liquid_scale=1.,
            organic_maximum=130.,organic_scale=1.,ground_conductance=.01,snow_layers=0,
            snow_temperature=[265.,270.],snow_thickness=[.05,.1],snow_liquid=[0.,2.],snow_ice=[5.,15.])
        c.update(kw);cases.append(c)
    case('mixed_water_table')
    case('all_unsaturated',water_table_layer=3)
    case('surface_transition',water_table_layer=0)
    case('last_layer_transition',water_table_layer=2)
    case('inundated_surface_water',water_table_layer=0,saturated=True)
    case('cold_no_storage_freezeout',temperature=[260.,273.15,280.],water_table_layer=0)
    case('cold_storage_freezeout',temperature=[260.,273.15,280.],water_table_layer=0,freeze_out=True)
    case('cold_saturated_virtual_freezeout',temperature=[260.,273.15,280.],water_table_layer=0,saturated=True,freeze_out=True)
    case('pure_ice_storage_floor',liquid=[0.,0.,0.],ice=[20.,60.,100.],temperature=[260.]*3,freeze_out=True,water_table_layer=0)
    case('dry_zero_water',water_volume=[0.]*3,liquid=[0.]*3,ice=[0.]*3,freeze_out=True)
    case('closed_air_pores',water_volume=[.6]*3,water_table_layer=3)
    case('pure_organic_nonpositive_maximum',organic_maximum=0.)
    case('pure_organic_negative_maximum',organic_maximum=-1.)
    case('scaled_organic_fraction_cap',organic_scale=3.)
    case('zero_diffusivity_source_floor',gas_scale=0.,liquid_scale=0.)
    case('sensitivity_diffusivity_scaling',gas_scale=2.,liquid_scale=3.,saturation_power=3.)
    case('airy_snow_resistance',snow_layers=2)
    case('water_diffusion_in_compact_snow',snow_layers=2,snow_liquid=[1.,5.],snow_ice=[44.,85.])
    case('solid_ice_snow_diffusivity_floor',snow_layers=2,snow_liquid=[0.,0.],snow_ice=[45.85,91.7])
    case('single_active_snow_layer',snow_layers=1)
    case('frozen_legacy_pond_resistance',temperature=[260.,273.15,280.],water_volume=[.6]*3,liquid=[0.]*3,ice=[60.]*3)
    case('zero_ground_conductance',ground_conductance=0.)
    real=lambda v:f'{float(v):.17e}_r8'
    arr=lambda vs:'['+','.join(real(v) for v in vs)+']'
    decl=[]
    for line in CONSTANTS.read_text().splitlines():
        if any(s in line for s in [':: c_h_inv(', 'data c_h_inv(', ':: kh_theta(', 'data kh_theta(', ':: kh_tbase =',
            ':: d_con_g(', 'data (d_con_g(', ':: d_con_w(', 'data (d_con_w(']):decl.append(line.replace(', public',''))
    code='''program reference
use shr_kind_mod,only:r8=>shr_kind_r8
use shr_const_mod,only:tfrz=>SHR_CONST_TKFRZ,denh2o=>SHR_CONST_RHOFW,denice=>SHR_CONST_RHOICE
implicit none
integer,parameter::nlevsoi=3,nlevsno=2,ngases=3,num_methc=1
logical,parameter::lake=.false.
real(r8),parameter::rgasLatm=.0821_r8,psi_fc=3.4e3_r8,smallnumber=1.e-12_r8
integer::i,j,c,g,s,fc,filter_methc(1)=[1],jwt(1),sat
logical::ch4frzout
type column_type
integer::gridcell(1)=[1]
end type
type parameter_type
real(r8)::om_frac_sf
end type
type(column_type)::col
type(parameter_type)::params_inst
real(r8)::k_h_inv,t_soisno_c,f_a,eps,om_frac,satpow,scale_factor_gasdiff,scale_factor_liqdiff,organic_max
real(r8)::t_soisno(1,-1:3),t_grnd(1),watsat(1,3),sucsat(1,3),bsw(1,3),h2osoi_vol(1,3),h2osoi_liq(1,-1:3),h2osoi_ice(1,-1:3),cellorg(1,3),dz(1,-1:3)
real(r8)::conc_ch4(1,3),conc_o2(1,3),surface_layer_conc_ch4(1),surface_layer_conc_o2(1),c_atm(1,3)
real(r8)::k_h_cc(1,-1:3,3),epsilon_t(1,0:3,3),conc_ch4_rel(1,-1:3),conc_o2_rel(1,-1:3),h2osoi_vol_min(1,0:3),liqfrac(1,0:3),diffus(1,-1:3),diffus_ref(0:3,2)
integer::snl(1)
real(r8)::grnd_ch4_cond(1),snowres(1),pondres,pondz,ponddiff,snowdiff,airfrac,waterfrac,icefrac,spec_grnd_cond(1,2),pond_ref(2),snow_ref(2)
'''+ '\n'.join(decl)+'\n'
    for c in cases:
        for lhs,key in [('t_soisno(1,1:3)','temperature'),('watsat(1,:)','porosity'),('sucsat(1,:)','suction'),('bsw(1,:)','exponent'),
            ('h2osoi_vol(1,:)','water_volume'),('h2osoi_liq(1,1:3)','liquid'),('h2osoi_ice(1,1:3)','ice'),('cellorg(1,:)','organic_matter'),('dz(1,1:3)','thickness')]:code+=lhs+'='+arr(c[key])+'\n'
        for lhs,key in [('t_grnd','ground_temperature'),('satpow','saturation_power'),('scale_factor_gasdiff','gas_scale'),('scale_factor_liqdiff','liquid_scale'),
            ('organic_max','organic_maximum'),('params_inst%om_frac_sf','organic_scale')]:code+=lhs+'='+real(c[key])+'\n'
        code+='conc_ch4(1,:)='+arr([row[0] for row in c['concentration']])+'\nconc_o2(1,:)='+arr([row[1] for row in c['concentration']])+'\n'
        code+='surface_layer_conc_ch4='+real(c['surface_concentration'][0])+'\nsurface_layer_conc_o2='+real(c['surface_concentration'][1])+'\n'
        code+='c_atm(1,1:2)='+arr(c['atmosphere'])+f'\njwt={c["water_table_layer"]}\nsat={int(c["saturated"])}\n'
        for lhs,key in [('t_soisno(1,-1:0)','snow_temperature'),('h2osoi_liq(1,-1:0)','snow_liquid'),('h2osoi_ice(1,-1:0)','snow_ice'),('dz(1,-1:0)','snow_thickness')]:code+=lhs+'='+arr(c[key])+'\n'
        code+=f'snl={-c["snow_layers"]}\ngrnd_ch4_cond={real(c["ground_conductance"])}\n'
        code+='ch4frzout='+('.true.' if c['freeze_out'] else '.false.')+'\n'+henry+'\n'+phase+'\ndo s=1,2\n'+resistance+'\n'+diffusion+'\ndiffus_ref(:,s)=diffus(1,0:3)\nenddo\n'
        for name in ['k_h_cc(1,:,1:2)','epsilon_t(1,:,1:2)','conc_ch4_rel','conc_o2_rel','h2osoi_vol_min','liqfrac','diffus_ref','spec_grnd_cond','snow_ref','pond_ref','grnd_ch4_cond']:
            code+='write(*,*) '+name+'\n'
    code+='end program\n'
    dependencies=[SHARED/'shr_kind_mod.F90',SHARED/'shr_const_mod.F90']
    with tempfile.TemporaryDirectory() as td:
        build=Path(td);(build/'ref.f90').write_text(code)
        for path in dependencies:shutil.copy(path,build/path.name)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',*[p.name for p in dependencies],'ref.f90','-o','ref'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'ref')],text=True).splitlines()
    assert len(rows)==11*len(cases)
    for i,c in enumerate(cases):
        c['expected']={key:[float(v) for v in rows[11*i+k].split()] for k,key in enumerate(['henry','capacity','relative_methane','relative_oxygen','bounded_water','liquid_fraction','diffusivity','conductance','snow_resistance','pond_resistance','ground'])}
        for key,n in [('henry',5),('capacity',4),('diffusivity',4)]:
            flat=c['expected'][key];c['expected'][key]=[[flat[j],flat[n+j]] for j in range(n)]
    path=ROOT/'gpu_ctsm/fixtures/methane_diffusion_reference.json'
    path.write_text(json.dumps(dict(scope='Complete native ch4_tran Henry, phase/storage/relative-concentration, soil diffusivity and snow/legacy-pond resistance blocks with source constants',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,CONSTANTS,*dependencies)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled phase/diffusivity cases to {path}')


if __name__=='__main__':main()
