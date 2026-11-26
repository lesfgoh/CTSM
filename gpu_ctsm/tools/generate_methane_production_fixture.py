"""Compile complete ch4_prod layer body for selected vertical FATES soil."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'
CONSTANTS=ROOT/'src/main/clm_varcon.F90'


def main():
    text=SOURCE.read_text();a=text.index('      partition_z = 1._r8',text.index('  subroutine ch4_prod'))
    body=text[a:text.index('    end associate',a)]
    body=re.sub(r"call endrun\(msg=.*?__LINE__\)\)","stop 'unexpected missing respiration source'",body,flags=re.S)
    cases=[]
    def case(name,**kw):
        c=dict(name=name,temperature=[280.,290.,300.],thickness=[.1,.2,.3],respiration=[.001,.002,.003],
            som_respiration=.001,litter_respiration=.0004,root_respiration=[1e-5,2e-5,3e-5],
            oxygen_scalar=[.8,.4],potential_nitrification=[1e-7,2e-7,3e-7],
            inundation=.4,lagged_inundation=.2,lagged_layer_saturation=[.2,.4,.8],annual_inundation=.1,
            oxygen=[.2,.1,.01],ph=6.5,respiration_fraction=[.5,.25],jwt=1,saturated=False,
            anoxia=True,use_nitrification=True,use_ph=False,remove_cn_limitation=False,anoxic_microsites=False,
            q10=1.5,reference_temperature=298.15,methane_fraction=.3,respiration_scale=1.,
            minimum_oxygen_scalar=.1,oxygen_inhibition=10.,minimum_ph=4.,maximum_ph=9.)
        c.update(kw);cases.append(c)
    case('ordinary_vertical_fates')
    case('saturated_rising',saturated=True,jwt=0)
    case('saturated_seasonal_without_anoxia',saturated=True,jwt=0,anoxia=False)
    case('saturated_first_year',saturated=True,jwt=0,anoxia=False,annual_inundation=None)
    case('saturated_falling',saturated=True,jwt=0,lagged_inundation=.6)
    case('no_inundation',saturated=True,jwt=0,inundation=0.,lagged_inundation=0.,anoxia=False)
    case('no_seasonal_excess',saturated=True,jwt=0,anoxia=False,annual_inundation=.6)
    case('all_above_water_table',jwt=3)
    case('all_below_water_table',jwt=0)
    case('vertical_cold_retains_upstream_respiration',temperature=[270.,273.15,275.],jwt=0)
    case('zero_respiration',respiration=[0.,0.,0.],som_respiration=0.,litter_respiration=0.)
    case('zero_oxygen_scalar_no_division',oxygen_scalar=[0.,1.])
    case('no_nitrification_demand',use_nitrification=False)
    case('ph_optimum',use_ph=True)
    case('ph_lower_strict_endpoint',use_ph=True,ph=4.)
    case('ph_upper_strict_endpoint',use_ph=True,ph=9.)
    case('diagnostic_microsites',anoxic_microsites=True)
    case('diagnostic_cn_limit_removed',remove_cn_limitation=True)
    case('diagnostic_zero_fphr_retained',remove_cn_limitation=True,respiration_fraction=[0.,.5])
    case('fraction_capped_after_redox',methane_fraction=3.,q10=2.)
    case('scaled_respiration',respiration_scale=2.)
    real=lambda x:f'{float(x):.17e}_r8'
    arr=lambda xs:'['+','.join(real(x) for x in xs)+']'
    carbon_line=next(line for line in CONSTANTS.read_text().splitlines() if 'parameter :: catomw =' in line).replace(', public','')
    code='''program reference
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=3,nlevdecomp=2,nlevdecomp_full=3,nlev_soildecomp_standard=3,num_methc=1
logical,parameter::lake=.false.,use_cn=.false.,use_fates_bgc=.true.
real(r8),parameter::tfrz=273.15_r8,spval=1.e36_r8
logical::anoxia,use_nitrif_denitrif,usephfact,ch4rmcnlim,anoxicmicrosites
integer::c,j,fc,filter_methc(1)=[1],sat,jwt(1)
real(r8)::partition_z,base_decomp,q10lake,q10lakebase,mino2lim,q10ch4,q10ch4base,f_ch4,rootlitfrac,cnscalefactor,lake_decomp_fact,pHmax,pHmin,pH_fact_ch4,f_ch4_adj,t_fact_ch4,seasonalfin,oxinhib
real(r8)::somhr(1),lithr(1),finundated(1),annavg_finrw(1),finundated_lag(1),sif(1),pH(1)
real(r8)::t_soisno(1,3),dz(1,3),zi(1,3),hr_vr(1,3),rootfr_col(1,3),rr_vr(1,3),layer_sat_lag(1,3),conc_o2(1,3),lake_soilc(1,3),pot_f_nit_vr(1,3)
real(r8)::o_scalar(1,2),fphr(1,2),ch4_prod_depth(1,3),o2_decomp_depth(1,3)
'''+carbon_line+'\n'
    for c in cases:
        for lhs,key in [('t_soisno(1,:)','temperature'),('dz(1,:)','thickness'),('hr_vr(1,:)','respiration'),
                ('rr_vr(1,:)','root_respiration'),('o_scalar(1,:)','oxygen_scalar'),('pot_f_nit_vr(1,:)','potential_nitrification'),
                ('layer_sat_lag(1,:)','lagged_layer_saturation'),('conc_o2(1,:)','oxygen'),('fphr(1,:)','respiration_fraction')]:code+=lhs+'='+arr(c[key])+'\n'
        for lhs,key in [('somhr','som_respiration'),('lithr','litter_respiration'),('finundated','inundation'),('finundated_lag','lagged_inundation'),
                ('pH','ph'),('q10ch4','q10'),('q10ch4base','reference_temperature'),('f_ch4','methane_fraction'),('cnscalefactor','respiration_scale'),
                ('mino2lim','minimum_oxygen_scalar'),('oxinhib','oxygen_inhibition'),('pHmin','minimum_ph'),('pHmax','maximum_ph')]:code+=lhs+'='+real(c[key])+'\n'
        for lhs,key in [('anoxia','anoxia'),('use_nitrif_denitrif','use_nitrification'),('usephfact','use_ph'),('ch4rmcnlim','remove_cn_limitation'),('anoxicmicrosites','anoxic_microsites')]:
            code+=lhs+'='+('.true.' if c[key] else '.false.')+'\n'
        code+='annavg_finrw='+('spval' if c['annual_inundation'] is None else real(c['annual_inundation']))+'\n'
        code+=f'jwt={c["jwt"]}\nsat={int(c["saturated"])}\nsif=1._r8\n'+body+'\nwrite(*,*) ch4_prod_depth\nwrite(*,*) o2_decomp_depth\nwrite(*,*) sif\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-ffree-line-length-none','-O0',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==3*len(cases)
    for i,c in enumerate(cases):c['expected']={key:[float(v) for v in rows[3*i+k].split()] for k,key in enumerate(['methane','oxygen_demand','seasonal_factor'])}
    path=ROOT/'gpu_ctsm/fixtures/methane_production_reference.json'
    path.write_text(json.dumps(dict(scope='Complete layer production body with vertical FATES/non-lake switches; held FATES root_resp is explicit boundary, nonhistorical diagnostic parameters',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,CONSTANTS)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled cases to {path}')


if __name__=='__main__':main()
