"""Compile native virtual-layer oxidation and resize/competition numerics."""
import hashlib,json,shutil,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'
CONSTANTS=ROOT/'src/main/clm_varcon.F90'
SHARED=ROOT/'tools/mksurfdata_esmf/src'


def main():
    text=SOURCE.read_text();a=text.index('  subroutine surface_layer_oxid(')
    oxid=text[a:text.index('  end subroutine surface_layer_oxid',a)+len('  end subroutine surface_layer_oxid')]
    a=text.index('         ! Initialize variables',text.index('      ! Calculate surface layer oxidation including'))
    body=text[a:text.index('         ! Set source values in surface layer',a)]
    cases=[]
    def case(name,**kw):
        c=dict(name=name,methane=.01,oxygen=.1,thickness=.05,porosity=.45,saturated_suction=100.,exponent=4.,water_volume=.3,
            potential=-1000.,temperature=290.,microtopography_sigma=.05,surface_water=20.,bubbles=0.,jwt=1,timestep=1800.,saturated=False,
            maximum_saturated=1.25e-5,methane_half_saturated=.01,q10=2.,critical_potential=-200000.,oxygen_half=.02,
            methane_half_unsaturated=.001,maximum_unsaturated=1.25e-6)
        c.update(kw);cases.append(c)
    case('ordinary_resizing')
    case('bubble_input_at_soil_surface',bubbles=1e-5,jwt=0)
    case('shrinking_layer',thickness=.3,surface_water=200.)
    case('minimum_unsaturated_thickness',microtopography_sigma=0.)
    case('saturated_minimum_water_layer',saturated=True,jwt=0,surface_water=0.)
    case('saturated_pond_growth',saturated=True,jwt=0,surface_water=200.)
    case('freezing_cutoff',temperature=273.15)
    case('zero_oxygen',oxygen=0.)
    case('zero_methane',methane=0.)
    case('dry_surface',water_volume=0.)
    case('field_capacity_cap',water_volume=.8)
    case('only_oxygen_limited',oxygen=1e-6,methane=10.,maximum_unsaturated=.1)
    case('only_methane_limited',methane=1e-6,oxygen=10.,maximum_unsaturated=.1)
    case('both_limited_source_rejects_leftover',methane=.01,oxygen=.1,maximum_unsaturated=.1)
    case('different_suction_exponent',saturated_suction=300.,exponent=8.)
    real=lambda v:f'{float(v):.17e}_r8'
    con=CONSTANTS.read_text();decl=[]
    for line in con.splitlines():
        if any(s in line for s in [':: c_h_inv(', 'data c_h_inv(', ':: kh_theta(', 'data kh_theta(', ':: kh_tbase =']):decl.append(line.replace(', public',''))
    parammap=dict(vmax_ch4_oxid='maximum_saturated',k_m='methane_half_saturated',q10_ch4oxid='q10',smp_crit='critical_potential',
        k_m_o2='oxygen_half',k_m_unsat='methane_half_unsaturated',vmax_oxid_unsat='maximum_unsaturated')
    code='''program reference
use shr_kind_mod,only:r8=>shr_kind_r8
use shr_const_mod,only:tfrz=>SHR_CONST_TKFRZ
implicit none
integer,parameter::ngases=3
real(r8),parameter::rgasLatm=.0821_r8,psi_fc=3.4e3_r8
type parameter_type
real(r8)::vmax_ch4_oxid,k_m,q10_ch4oxid,smp_crit,k_m_o2,k_m_unsat,vmax_oxid_unsat
end type
type column_type
real(r8)::micro_sigma(1)
end type
type(parameter_type)::params_inst
type(column_type)::col
integer::c=1,sat,jwt(1)
real(r8)::watsat(1,1),sucsat(1,1),bsw(1,1),h2osoi_vol(1,1),smp_l(1,1),t_soisno(1,1),h2osfc(1)
real(r8)::surface_layer_conc_ch4(1),surface_layer_conc_o2(1),surface_layer_thickness(1),surface_layer_thickness_old(1)
real(r8)::surface_layer_ch4_oxid(1),surface_layer_o2_oxid(1),ch4_ebul_total(1),dtime,o2demand,ch4demand,surface_layer_ch4stress,surface_layer_o2stress
real(r8)::potential_ch4,potential_o2,available_ch4,available_o2
logical::source_valid
'''+ '\n'.join(decl)+'\n'
    for c in cases:
        for lhs,key in [('watsat(1,1)','porosity'),('sucsat(1,1)','saturated_suction'),('bsw(1,1)','exponent'),('h2osoi_vol(1,1)','water_volume'),
            ('smp_l(1,1)','potential'),('t_soisno(1,1)','temperature'),('h2osfc','surface_water'),('col%micro_sigma','microtopography_sigma'),
            ('surface_layer_conc_ch4','methane'),('surface_layer_conc_o2','oxygen'),('surface_layer_thickness','thickness'),('ch4_ebul_total','bubbles'),('dtime','timestep')]:
            code+=lhs+'='+real(c[key])+'\n'
        for lhs,key in parammap.items():code+='params_inst%'+lhs+'='+real(c[key])+'\n'
        code+=f'sat={int(c["saturated"])}\njwt={c["jwt"]}\n'
        # Copy potential values at the native point immediately before resizing.
        adapted=body.replace('         ! assume a surface water (not soil) layer for sat=1',
            '         potential_ch4=surface_layer_ch4_oxid(1)\n         potential_o2=surface_layer_o2_oxid(1)\n         ! assume a surface water (not soil) layer for sat=1')
        code+=adapted+'\n'
        # Native check inequalities; retain rejection rather than stopping the
        # harness so source failure branches can be tested explicitly.
        code+='''available_ch4=-surface_layer_ch4_oxid(1)+surface_layer_conc_ch4(1)/dtime
if(jwt(1)==0) available_ch4=available_ch4+ch4_ebul_total(1)/surface_layer_thickness(1)
available_o2=-surface_layer_o2_oxid(1)+surface_layer_conc_o2(1)/dtime
source_valid=available_ch4>=-1.e-12_r8 .and. available_o2>=-1.e-12_r8
if(surface_layer_ch4stress<1._r8 .and. available_ch4>1.e-12_r8) source_valid=.false.
if(surface_layer_o2stress<1._r8 .and. available_o2>1.e-12_r8) source_valid=.false.
write(*,*) surface_layer_conc_ch4,surface_layer_conc_o2,surface_layer_thickness
write(*,*) potential_ch4,potential_o2
write(*,*) surface_layer_ch4_oxid,surface_layer_o2_oxid
write(*,*) surface_layer_ch4stress,surface_layer_o2stress
write(*,*) merge(1,0,source_valid)
'''
    code+='contains\n'+oxid+'\nend program\n'
    dependencies=[SHARED/'shr_kind_mod.F90',SHARED/'shr_const_mod.F90']
    with tempfile.TemporaryDirectory() as td:
        build=Path(td);(build/'ref.f90').write_text(code)
        for path in dependencies:shutil.copy(path,build/path.name)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',*[p.name for p in dependencies],'ref.f90','-o','ref'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'ref')],text=True).splitlines()
    assert len(rows)==5*len(cases)
    for i,c in enumerate(cases):
        c['expected']={key:[float(v) for v in rows[5*i+k].split()] for k,key in enumerate(['state','potential','oxidation','stress'])}
        c['expected']['valid']=bool(int(rows[5*i+4]))
    path=ROOT/'gpu_ctsm/fixtures/methane_surface_reference.json'
    path.write_text(json.dumps(dict(scope='Native surface_layer_oxid subroutine plus source resize/competition block; source error inequalities recorded as validity',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,CONSTANTS,*dependencies)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled virtual-layer cases to {path}')


if __name__=='__main__':main()
