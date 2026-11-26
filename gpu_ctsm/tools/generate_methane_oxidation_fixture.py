"""Compile complete oxidation calculation body with source constants."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'
CONSTANTS=ROOT/'src/main/clm_varcon.F90'


def main():
    source=SOURCE.read_text();a=source.index('      t0 = tfrz + 12._r8',source.index('  subroutine ch4_oxid'))
    body=source[a:source.index('    end associate',a)]
    # Use original physical constants declarations, not copied harness values.
    con=CONSTANTS.read_text();declarations=[]
    for line in con.splitlines():
        if any(s in line for s in [':: c_h_inv(', 'data c_h_inv(', ':: kh_theta(', 'data kh_theta(', ':: kh_tbase =']):
            declarations.append(line.replace(', public',''))
    declarations.append(next(line for line in source.splitlines() if 'parameter :: rgasLatm =' in line))
    cases=[]
    def case(name,**kw):
        c=dict(name=name,methane=[1e-5,.001,.1],oxygen=[.2,.1,.01],temperature=[280.,290.,300.],
            water=[.1,.3,.5],porosity=[.45,.5,.5],potential=[-10000.,-1000.,0.],jwt=2,saturated=False,
            maximum_saturated=1.25e-5,methane_half_saturated=.01,q10=2.,critical_potential=-200000.,
            oxygen_half=.02,methane_half_unsaturated=.001,maximum_unsaturated=1.25e-6)
        c.update(kw);cases.append(c)
    case('ordinary_unsaturated')
    case('saturated',saturated=True,jwt=0)
    case('saturated_flag_with_nonzero_jwt',saturated=True)
    case('all_above_water_table',jwt=3)
    case('all_below_water_table',jwt=0)
    case('freezing_gate',temperature=[270.,273.15,273.15001])
    case('zero_methane',methane=[0.,0.,0.])
    case('zero_oxygen',oxygen=[0.,0.,0.])
    case('dry_upland',water=[0.,0.,0.],jwt=3)
    case('oversaturated_water',water=[.6,.6,.6])
    case('severe_moisture_stress',potential=[-1e7,-1e6,-1e5],jwt=3)
    case('positive_matric_potential',potential=[0.,1.,100.],jwt=3)
    case('zero_maximum',maximum_saturated=0.,maximum_unsaturated=0.)
    real=lambda v:f'{float(v):.17e}_r8'
    arr=lambda vs:'['+','.join(real(v) for v in vs)+']'
    code='''program reference
implicit none
integer,parameter::r8=kind(1.d0),ngases=3,nlevsoi=3,num_methc=1
real(r8),parameter::tfrz=273.15_r8
integer::c,j,fc,filter_methc(1)=[1],jwt(1),sat
real(r8)::t0,porevol,h2osoi_vol_min,conc_ch4_rel,conc_o2_rel,oxid_a,smp_fact,porewatfrac,k_h_cc,k_h_inv,k_m_eff,vmax_eff
real(r8)::vmax_ch4_oxid,k_m,q10_ch4oxid,smp_crit,k_m_o2,k_m_unsat,vmax_oxid_unsat
real(r8)::conc_ch4(1,3),conc_o2(1,3),h2osoi_vol(1,3),watsat(1,3),smp_l(1,3),t_soisno(1,3),ch4_oxid_depth(1,3),o2_oxid_depth(1,3)
'''+ '\n'.join(declarations)+'\n'
    for c in cases:
        for lhs,key in [('conc_ch4(1,:)','methane'),('conc_o2(1,:)','oxygen'),('h2osoi_vol(1,:)','water'),
                ('watsat(1,:)','porosity'),('smp_l(1,:)','potential'),('t_soisno(1,:)','temperature')]:code+=lhs+'='+arr(c[key])+'\n'
        for lhs,key in [('vmax_ch4_oxid','maximum_saturated'),('k_m','methane_half_saturated'),('q10_ch4oxid','q10'),
                ('smp_crit','critical_potential'),('k_m_o2','oxygen_half'),('k_m_unsat','methane_half_unsaturated'),('vmax_oxid_unsat','maximum_unsaturated')]:
            code+=lhs+'='+real(c[key])+'\n'
        code+=f'jwt={c["jwt"]}\nsat={int(c["saturated"])}\n'+body+'\nwrite(*,*) ch4_oxid_depth\nwrite(*,*) o2_oxid_depth\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-ffree-line-length-none','-O0',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==2*len(cases)
    for i,c in enumerate(cases):c['expected']={key:[float(v) for v in rows[2*i+k].split()] for k,key in enumerate(['methane','oxygen'])}
    path=ROOT/'gpu_ctsm/fixtures/methane_oxidation_reference.json'
    path.write_text(json.dumps(dict(scope='Complete ch4_oxid calculation body; original Henry/Rgas constants, explicit nonhistorical diagnostic parameters',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,CONSTANTS)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled cases to {path}')


if __name__=='__main__':main()
