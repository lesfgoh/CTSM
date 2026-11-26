"""Compile complete selected NitrifDenitrif numerical body with explicit inputs."""
import hashlib,json,re,shutil,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/soilbiogeochem/SoilBiogeochemNitrifDenitrifMod.F90'
CONSTANTS=ROOT/'src/main/clm_varcon.F90'
SHARED=ROOT/'tools/mksurfdata_esmf/src'


def main():
    source=SOURCE.read_text()
    a=source.index('      surface_tension_water = params_inst%surface_tension_water')
    body=source[a:source.index('    end associate',a)]
    # Diagnostic copies only; original scientific expressions stay intact.
    body=body.replace('            !---------------- nitrification',
        '            organic_fraction_ref(c,j)=om_frac\n            !---------------- nitrification')
    body=body.replace('            diffus(c,j) = diffus(c,j) * D0',
        '            relative_diffusivity_ref(c,j)=diffus(c,j)\n            diffus(c,j) = diffus(c,j) * D0')
    arrays=sorted(set(re.findall(r'\b([a-z][a-z0-9_]*)\s*\(c,\s*j\)',body,re.I))|{'organic_fraction_ref','relative_diffusivity_ref'})
    params=sorted(set(re.findall(r'params_inst%([a-z][a-z0-9_]*)',body)))
    param_fields=params+['k_nitr_max_perday','denitrif_respiration_coefficient','denitrif_respiration_exponent',
        'denitrif_nitrateconc_coefficient','denitrif_nitrateconc_exponent']
    cases=[]
    def case(name,**kwargs):
        c=dict(name=name,ammonium=[1.,2.,0.],nitrate=[.5,1.,0.],potential_respiration=[1e-5,5e-6,0.],
            temperature_scalar=[.5,1.,2.],moisture_scalar=[.7,.9,0.],
            soil=dict(temperature=[285.,298.15,310.],porosity=[.45]*3,field_capacity=[.3]*3,exponent=[4.]*3,
                organic_matter=[0.,50.,130.],potential=[-.1,-1.,-15.],total_water_volume=[.25,.4,.45],
                liquid=[10.,50.,100.],thickness=[.1,.2,.3],dry_bulk_density=[1200.,1300.,1000.]),
            oxygen=dict(consumption=[1e-7,1e-5,0.],concentration=[.2,.3,0.]),
            anoxia_parameters=dict(surface_tension=.072,coefficient=1e-7,alpha=.5,beta=.5,gamma=1.,delta=1.,
                organic_scale=1.,organic_max=130.),
            parameters=dict(maximum_nitrification_per_day=.1,respiration_coefficient=.1,respiration_exponent=1.3,
                nitrate_coefficient=.2,nitrate_exponent=1.1),use_methane=True,no_frozen=False)
        for key,value in kwargs.items():
            if isinstance(value,dict):c[key].update(value)
            else:c[key]=value
        cases.append(c)
    case('mineral_organic_inactive_oxygen')
    case('methane_disabled',use_methane=False)
    case('nonpositive_organic_max',anoxia_parameters=dict(organic_max=0.))
    case('organic_fraction_cap',anoxia_parameters=dict(organic_scale=3.))
    case('field_capacity_zero_ratio_floor',soil=dict(field_capacity=[0.]*3),anoxia_parameters=dict(organic_max=-1.))
    case('field_capacity_equals_porosity',soil=dict(field_capacity=[.45]*3))
    case('no_oxygen_consumption',oxygen=dict(consumption=[0.]*3))
    case('oxygen_zero',oxygen=dict(consumption=[1e-7]*3,concentration=[0.]*3))
    case('freeze_boundary_enabled',soil=dict(temperature=[273.15-1e-8,273.15,273.15+1e-8]),no_frozen=True)
    case('freeze_boundary_default',soil=dict(temperature=[273.15-1e-8,273.15,273.15+1e-8]))
    case('zero_stocks_and_respiration',ammonium=[0.]*3,nitrate=[0.]*3,potential_respiration=[0.]*3)
    case('tiny_respiration_fallback',potential_respiration=[1e-20,1e-15,1e-12])
    case('nitrate_limited',nitrate=[1e-8]*3,potential_respiration=[1e-5]*3)
    case('carbon_limited',potential_respiration=[1e-12]*3,nitrate=[100.]*3)
    case('wfps_bounds',soil=dict(total_water_volume=[0.,.225,.9]))
    case('rates_disabled',parameters=dict(maximum_nitrification_per_day=0.,respiration_coefficient=0.,nitrate_coefficient=0.))
    case('zero_substrate_zero_exponents',potential_respiration=[0.]*3,nitrate=[0.]*3,
        parameters=dict(respiration_exponent=0.,nitrate_exponent=0.))
    real=lambda x:f'{float(x):.17e}_r8'
    array=lambda xs:'['+','.join(real(x) for x in xs)+']'
    constants='\n'.join(line.replace(', public','') for line in CONSTANTS.read_text().splitlines()
        if re.match(r'\s*(real\(r8\), public :: d_con_[gw]|data \(d_con_[gw]\()',line))+'\n'
    code='''program fixture
use shr_const_mod,only:grav=>SHR_CONST_G,rpi=>SHR_CONST_PI,SHR_CONST_TKFRZ
implicit none
integer,parameter::r8=kind(1.d0),nlevdecomp=3,num_bgc_soilc=1,ngases=3
real(r8),parameter::secspday=86400._r8
integer::c,j,fc,i,filter_bgc_soilc(1)=[1]
logical::use_lch4,no_frozen_nitrif_denitrif
type bounds_type
integer::begc=1,endc=1
end type
type column_type
real(r8)::dz(1,3)
end type
type params_type
real(r8)::'''+','.join(param_fields)+'''
end type
type shared_type
real(r8)::organic_max
end type
type(bounds_type)::bounds
type(column_type)::col
type(params_type)::params_inst
type(shared_type)::CNParamsShareInst
real(r8)::pH(1),co2diff_con(2),surface_tension_water,rij_kro_a,rij_kro_alpha,rij_kro_beta,rij_kro_gamma,rij_kro_delta,organic_max
real(r8)::fc_air_frac,fc_air_frac_as_frac_porosity,om_frac,diffus_millingtonquirk,diffus_moldrup,r_max,rho_w=1e3_r8
real(r8)::g_per_m3__to__ug_per_gsoil,g_per_m3_sec__to__ug_per_gsoil_day,D0
real(r8)::denit_resp_coef,denit_resp_exp,denit_nitrate_coef,denit_nitrate_exp,k_nitr_max_perday
'''+constants+'real(r8)::'+','.join(f'{name}(1,3)' for name in arrays)+'\n'
    soil_fields=dict(temperature='t_soisno',porosity='watsat',field_capacity='watfc',exponent='bsw',organic_matter='cellorg',
        potential='soilpsi',total_water_volume='h2osoi_vol',liquid='h2osoi_liq',dry_bulk_density='bd')
    anoxia_fields=dict(surface_tension='surface_tension_water',coefficient='rij_kro_a',alpha='rij_kro_alpha',beta='rij_kro_beta',
        gamma='rij_kro_gamma',delta='rij_kro_delta',organic_scale='om_frac_sf')
    parameter_fields=dict(maximum_nitrification_per_day='k_nitr_max_perday',respiration_coefficient='denitrif_respiration_coefficient',
        respiration_exponent='denitrif_respiration_exponent',nitrate_coefficient='denitrif_nitrateconc_coefficient',nitrate_exponent='denitrif_nitrateconc_exponent')
    outputs=dict(nitrification='pot_f_nit_vr',denitrification='pot_f_denit_vr',n2_n2o_ratio='n2_n2o_ratio_denit_vr',
        anaerobic_fraction='anaerobic_frac',relative_diffusivity='relative_diffusivity_ref',minimum_radius='r_min',radius='r_psi',
        water_gas_diffusivity_ratio='ratio_diffusivity_water_gas',organic_fraction='organic_fraction_ref',temperature_factor='k_nitr_t_vr',
        ph_factor='k_nitr_ph_vr',moisture_factor='k_nitr_h2o_vr',rate_constant='k_nitr_vr',wet_bulk_density='soil_bulkdensity',
        nitrate_mass_density='smin_no3_massdens_vr',co2_production='soil_co2_prod',maximum_carbon_denitrification='fmax_denit_carbonsubstrate_vr',
        maximum_nitrate_denitrification='fmax_denit_nitrate_vr',base_denitrification='f_denit_base_vr',diffusion_ratio_factor='ratio_k1',
        gas_diffusivity='diffus',nitrate_co2_ratio='ratio_no3_co2',water_filled_percent='wfps_vr',water_ratio_factor='fr_WFPS')
    for cs in cases:
        for name in arrays:code+=name+'=0._r8\n'
        code+='om_frac=0._r8\n'
        for key,name in soil_fields.items():code+=name+'(1,:)='+array(cs['soil'][key])+'\n'
        code+='col%dz(1,:)='+array(cs['soil']['thickness'])+'\n'
        for key,name in [('ammonium','smin_nh4_vr'),('nitrate','smin_no3_vr'),('potential_respiration','phr_vr'),('temperature_scalar','t_scalar'),('moisture_scalar','w_scalar')]:code+=name+'(1,:)='+array(cs[key])+'\n'
        for key,name in [('consumption','o2_decomp_depth_unsat'),('concentration','conc_o2_unsat')]:code+=name+'(1,:)='+array(cs['oxygen'][key])+'\n'
        for key,name in anoxia_fields.items():code+='params_inst%'+name+'='+real(cs['anoxia_parameters'][key])+'\n'
        code+='CNParamsShareInst%organic_max='+real(cs['anoxia_parameters']['organic_max'])+'\n'
        for key,name in parameter_fields.items():code+='params_inst%'+name+'='+real(cs['parameters'][key])+'\n'
        for name,key in [('denit_resp_coef','respiration_coefficient'),('denit_resp_exp','respiration_exponent'),('denit_nitrate_coef','nitrate_coefficient'),('denit_nitrate_exp','nitrate_exponent'),('k_nitr_max_perday','maximum_nitrification_per_day')]:code+=name+'='+real(cs['parameters'][key])+'\n'
        code+='use_lch4='+('.true.' if cs['use_methane'] else '.false.')+'\nno_frozen_nitrif_denitrif='+('.true.' if cs['no_frozen'] else '.false.')+'\n'+body
        for name in outputs.values():code+=f"write(*,'(*(ES26.17E3,1X))'){name}(1,:)\n"
    code+='end program\n'
    dependencies=[SHARED/'shr_kind_mod.F90',SHARED/'shr_const_mod.F90']
    with tempfile.TemporaryDirectory(prefix='ctsm-nitrification-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        for path in dependencies:shutil.copy(path,build/path.name)
        subprocess.run(['gfortran','-O0','-fcheck=all','-fmax-errors=4','-ffree-line-length-none',*[p.name for p in dependencies],'fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    size=len(outputs);assert len(rows)==len(cases)*size
    for i,c in enumerate(cases):c['expected']=dict(zip(outputs,rows[i*size:(i+1)*size]))
    path=ROOT/'gpu_ctsm/fixtures/nitrification_reference.json'
    path.write_text(json.dumps(dict(scope='Complete numerical NitrifDenitrif body, with explicit methane oxygen and soil inputs; diagnostic copies before diffusivity overwrite; unused methane-off scratch initialized to zero, not a source oracle',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,CONSTANTS,*dependencies)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled N gas potential cases to {path}')


if __name__=='__main__':main()
