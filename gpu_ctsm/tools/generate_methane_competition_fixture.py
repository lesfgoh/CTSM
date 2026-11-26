"""Compile native ch4_tran competition, source formation and bubble routing."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'


def main():
    text=SOURCE.read_text();a=text.index('      ! Perform competition for oxygen and methane')
    competition=text[a:text.index('      ! Calculate surface layer oxidation',a)]
    a=text.index('      ! Set the source term for each species',a)
    sources=text[a:text.index('      ! Calculate concentration relative',a)]
    # Error checks retain actual native diagnostics. Abort adapters change
    # only unavailable host metadata and messages, not numerical operations.
    sources=re.sub(r'call endrun\(subgrid_index=c, subgrid_level=subgrid_level_column, &\s*msg=err_msg//errMsg\(sourcefile, __LINE__\)\)',
        "print *,trim(err_msg)\n               stop 1",sources)
    cases=[]
    def case(name,**kw):
        c=dict(name=name,methane=[.1,.2,.3],oxygen=[.4,.5,.6],production=[1e-5,2e-5,3e-5],
            oxidation=[1e-4,2e-4,3e-4],aerenchyma=[2e-5,3e-5,4e-5],ebullition=[1e-3,2e-3,3e-3],
            oxygen_oxidation=[2e-4,4e-4,6e-4],oxygen_decomposition=[4e-4,3e-4,2e-4],
            oxygen_aerenchyma=[1e-5,2e-5,3e-5],timestep=1800.,thickness=[.1,.2,.3],water_table_layer=1,
            saturated=False,prognostic_aerenchyma=True,fixed_aerenchyma_oxidation=.25,surface_thickness=.05)
        c.update(kw);cases.append(c)
    case('both_limited')
    case('neither_limited',methane=[10.]*3,oxygen=[10.]*3)
    case('only_methane_limited',methane=[.01]*3,oxygen=[10.]*3)
    case('only_oxygen_limited',methane=[10.]*3,oxygen=[.01]*3)
    case('both_oxygen_more_limiting',methane=[.1]*3,oxygen=[.001]*3)
    case('both_methane_more_limiting',methane=[.001]*3,oxygen=[.1]*3)
    case('zero_stocks_no_production',methane=[0.]*3,oxygen=[0.]*3,production=[0.]*3,oxygen_aerenchyma=[0.]*3)
    case('zero_decomposition_recalculation',methane=[.001]*3,oxygen=[.1]*3,oxygen_decomposition=[0.]*3)
    case('zero_other_ch4_sinks_recalculation',methane=[.1]*3,oxygen=[.001]*3,aerenchyma=[0.]*3,ebullition=[0.]*3)
    case('zero_demands',oxidation=[0.]*3,aerenchyma=[0.]*3,ebullition=[0.]*3,oxygen_oxidation=[0.]*3,oxygen_decomposition=[0.]*3)
    case('oxygen_import_releases_limitation',oxygen_aerenchyma=[.01]*3)
    case('production_releases_limitation',production=[.01]*3)
    case('fixed_rhizosphere_fraction',prognostic_aerenchyma=False)
    case('fixed_rhizosphere_all',prognostic_aerenchyma=False,fixed_aerenchyma_oxidation=1.)
    case('bubbles_to_virtual_unsaturated_layer',water_table_layer=0)
    case('bubbles_to_atmosphere_saturated',water_table_layer=0,saturated=True)
    case('bubbles_to_last_layer',water_table_layer=3)
    real=lambda x:f'{float(x):.17e}_r8'
    arr=lambda xs:'['+','.join(real(v) for v in xs)+']'
    code='''program reference
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=3,num_methc=1
integer::c,j,fc,filter_methc(1)=[1],jwt(1),sat
logical::use_aereoxid_prog
character(len=256)::err_msg
real(r8)::dtime,o2demand,ch4demand,aereoxid
real(r8)::conc_ch4(1,3),conc_o2(1,3),ch4_prod_depth(1,3),ch4_oxid_depth(1,3),ch4_aere_depth(1,3),ch4_ebul_depth(1,3)
real(r8)::o2_oxid_depth(1,3),o2_decomp_depth(1,3),o2_aere_depth(1,3),o2stress(1,3),ch4stress(1,3),dz(1,3),conc_ch4_bef(1,3)
real(r8)::source(1,0:3,2),ch4_ebul_total(1),ch4_surf_aere(1),surface_layer_thickness(1)
'''
    for c in cases:
        for lhs,key in [('conc_ch4(1,:)','methane'),('conc_o2(1,:)','oxygen'),('ch4_prod_depth(1,:)','production'),
            ('ch4_oxid_depth(1,:)','oxidation'),('ch4_aere_depth(1,:)','aerenchyma'),('ch4_ebul_depth(1,:)','ebullition'),
            ('o2_oxid_depth(1,:)','oxygen_oxidation'),('o2_decomp_depth(1,:)','oxygen_decomposition'),('o2_aere_depth(1,:)','oxygen_aerenchyma'),('dz(1,:)','thickness')]:
            code+=lhs+'='+arr(c[key])+'\n'
        code+=f'dtime={real(c["timestep"])}\naereoxid={real(c["fixed_aerenchyma_oxidation"])}\n'
        code+='use_aereoxid_prog='+('.true.' if c['prognostic_aerenchyma'] else '.false.')+'\n'
        code+=f'jwt={c["water_table_layer"]}\nsat={int(c["saturated"])}\nsurface_layer_thickness={real(c["surface_thickness"])}\n'
        code+="err_msg='unset'\nsource=0._r8\n"+competition+'\n'+sources+'\n'
        for name in ['ch4_oxid_depth','ch4_aere_depth','ch4_ebul_depth','o2_oxid_depth','o2_decomp_depth','ch4stress','o2stress',
                'source(1,:,1)','source(1,:,2)','ch4_ebul_total','ch4_surf_aere']:
            code+='write(*,*) '+name+'\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==11*len(cases)
    for i,c in enumerate(cases):c['expected']={key:[float(v) for v in rows[11*i+k].split()] for k,key in enumerate([
        'oxidation','aerenchyma','ebullition','oxygen_oxidation','oxygen_decomposition','methane_stress','oxygen_stress',
        'methane_source','oxygen_source','ebullition_total','atmospheric_aerenchyma'])}
    path=ROOT/'gpu_ctsm/fixtures/methane_competition_reference.json'
    path.write_text(json.dumps(dict(scope='Native ch4_tran two-resource competition, soil source/error checks and native bubble routing; surface oxidation handled separately',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(SOURCE.relative_to(ROOT)):hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled cases to {path}')


if __name__=='__main__':main()
