"""Compile the CENTURY non-FUN per-layer NH4/NO3 competition source block."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/soilbiogeochem/SoilBiogeochemCompetitionMod.F90'
CONSTANTS=ROOT/'src/main/clm_varcon.F90'


def main():
    source=SOURCE.read_text()
    a=source.index('               !  first compete for nh4')
    b=source.index('\n            end do\n         end do\n\n         if ( local_use_fun ) then',a)
    block=source[a:b]+'\n'
    names=sorted(set(re.findall(r'\b([a-z][a-z0-9_]*)\(c,j\)',block,re.I)))
    flags=('nlimit_nh4','nlimit_no3');arrays=[n for n in names if n not in flags]
    constant=next(line for line in CONSTANTS.read_text().splitlines() if line.lstrip().startswith('real(r8), public, parameter :: nitrif_n2o_loss_frac'))
    constant=constant.replace(', public','')
    cases=[]
    def case(name,**overrides):
        c=dict(name=name,ammonium=[0.,.001,.1],nitrate=[0.,.002,.2],
            potential_immobilization=[1e-6,2e-6,3e-6],plant_demand=[0.]*3,
            potential_nitrification=[.3e-6,.6e-6,.9e-6],potential_denitrification=[.2e-6,.4e-6,.6e-6],
            n2_n2o_ratio=[0.,1.,10.],weights=[1.,2.,3.,1.5,2.5,4.],timestep=1800.,carbon_only=False)
        c.update(overrides);cases.append(c)
    case('fates_c12_empty_limited_ample')
    case('c12_carbon_only_supplement',carbon_only=True)
    case('ammonium_ample',ammonium=[1.]*3,nitrate=[0.]*3)
    case('nitrate_only',ammonium=[0.]*3,nitrate=[1.]*3)
    case('nitrate_both_limited',ammonium=[1e-4]*3,nitrate=[2e-4]*3)
    case('no_nitrification_denitrification',potential_nitrification=[0.]*3,potential_denitrification=[0.]*3)
    case('all_empty',ammonium=[0.]*3,nitrate=[0.]*3,potential_immobilization=[0.]*3,
        potential_nitrification=[0.]*3,potential_denitrification=[0.]*3)
    case('empty_carbon_only',ammonium=[0.]*3,nitrate=[0.]*3,potential_immobilization=[0.]*3,
        potential_nitrification=[0.]*3,potential_denitrification=[0.]*3,carbon_only=True)
    case('plant_competition',plant_demand=[.5e-6,1e-6,2e-6])
    case('plant_supplement',plant_demand=[.5e-6,1e-6,2e-6],carbon_only=True)
    case('weighted_caps',plant_demand=[.5e-6,1e-6,2e-6],weights=[1000.,1.,.1,1000.,1.,.1])
    case('nitrifier_preference',weights=[1.,.01,100.,1.,.01,100.])
    case('equal_weights',weights=[1.]*6)
    case('no_microbe_demand',potential_immobilization=[0.]*3)
    # First-stage strict equality computed in source operation order.
    case('nh4_exact_equality',ammonium=[(i+n)*1800. for i,n in zip([1e-6,2e-6,3e-6],[.3e-6,.6e-6,.9e-6])])
    real=lambda x:f'{float(x):.17e}_r8'
    array=lambda xs:'['+','.join(real(x) for x in xs)+']'
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),decomp_method=1,mimics_decomp=2
logical,parameter::local_use_fun=.false.
logical::carbon_only_flag
integer::c,j
real(r8)::dt,compet_plant_nh4,compet_decomp_nh4,compet_nit,compet_plant_no3,compet_decomp_no3,compet_denit
'''+constant+'\n'
    code+='real(r8)::'+','.join(f'{name}(1,3)' for name in arrays)+'\n'
    code+='integer::nlimit_nh4(1,3),nlimit_no3(1,3)\n'
    inputs={'ammonium':'smin_nh4_vr','nitrate':'smin_no3_vr','potential_immobilization':'potential_immob_vr',
        'plant_demand':'plant_ndemand_vr','potential_nitrification':'pot_f_nit_vr',
        'potential_denitrification':'pot_f_denit_vr','n2_n2o_ratio':'n2_n2o_ratio_denit_vr'}
    output={'fraction_nh4':'fpi_nh4_vr','fraction_no3':'fpi_no3_vr','immobilization_nh4':'actual_immob_nh4_vr',
        'immobilization_no3':'actual_immob_no3_vr','plant_nh4':'smin_nh4_to_plant_vr','plant_no3':'smin_no3_to_plant_vr',
        'nitrification':'f_nit_vr','denitrification':'f_denit_vr','n2o_nitrification':'f_n2o_nit_vr',
        'n2o_denitrification':'f_n2o_denit_vr','supplement':'supplement_to_sminn_vr',
        'limited_nh4':'nlimit_nh4','limited_no3':'nlimit_no3'}
    for cs in cases:
        for name in arrays:code+=name+'=0._r8\n'
        for key,name in inputs.items():code+=name+'(1,:)='+array(cs[key])+'\n'
        for name,value in zip(('compet_plant_nh4','compet_decomp_nh4','compet_nit','compet_plant_no3','compet_decomp_no3','compet_denit'),cs['weights']):code+=name+'='+real(value)+'\n'
        code+='dt='+real(cs['timestep'])+'\ncarbon_only_flag='+('.true.' if cs['carbon_only'] else '.false.')+'\n'
        code+='do j=1,3\nc=1\n'+block+'enddo\n'
        for name in output.values():code+=f"write(*,'(*(ES26.17E3,1X))')real({name}(1,:),r8)\n"
    code+='''contains
logical function allocate_carbon_only()
allocate_carbon_only=carbon_only_flag
end function
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-split-nitrogen-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-fmax-errors=4','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    size=len(output);assert len(rows)==len(cases)*size
    for i,c in enumerate(cases):c['expected']=dict(zip(output,rows[i*size:(i+1)*size]))
    path=ROOT/'gpu_ctsm/fixtures/split_nitrogen_reference.json'
    path.write_text(json.dumps(dict(scope='Unmodified main per-layer NH4/NO3 competition for CENTURY non-FUN; supplied potentials/weights, no potential production or later column redistribution',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,CONSTANTS)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled NH4/NO3 competition cases to {path}')


if __name__=='__main__':main()
