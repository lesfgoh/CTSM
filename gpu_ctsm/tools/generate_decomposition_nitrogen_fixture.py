"""Compiled selected CENTURY potential-N and single-mineral competition blocks."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
POT=ROOT/'src/soilbiogeochem/SoilBiogeochemPotentialMod.F90'
COMP=ROOT/'src/soilbiogeochem/SoilBiogeochemCompetitionMod.F90'
CASCADE=ROOT/'gpu_ctsm/fixtures/decomposition_reference.json'


def main():
    p=POT.read_text();comp=COMP.read_text();base=json.loads(CASCADE.read_text())['cases'][0]
    a=p.index('      do l = 1, ndecomp_pools')
    cn=p[a:p.index('      ! calculate the non-nitrogen-limited fluxes',a)]
    a=p.index('               if (decomp_cpools_vr(c,j,cascade_donor_pool(k)) > 0._r8 .and.')
    loss=p[a:p.index('                  if ( .not. floating_cn_ratio_decomp_pools',a)]
    a=p.index('                        ratio = 0._r8',a)
    demand=p[a:p.index('                     else   ! 100% respiration',a)]
    a=p.index('      ! Sum up all the potential immobilization fluxes')
    totals=p[a:p.index('      ! Add up potential hr for methane calculations',a)]
    a=comp.index('               if (sum_ndemand_vr(c,j)*dt < sminn_vr(c,j)) then')
    competition=comp[a:comp.index('\n            end do\n',a)]+'\n'
    cases=[]
    def case(name,**overrides):
        stock=[row[:] for row in base['carbon']]
        ratios=[40.,100.,200.,10.,12.,10.]
        c=dict(name=name,carbon=stock,nitrogen=[[v/ratios[i] for i,v in enumerate(row)] for row in stock],
            som_cn_ratio=[10.,12.,10.],availability_fraction=[0.,.5,2.],plant_fraction=[0.,0.,0.],
            carbon_only=False,timestep=1800.)
        c.update(overrides);cases.append(c)
    case('limited_half_sufficient')
    case('exact_equality',availability_fraction=[1.]*3)
    case('slightly_below',availability_fraction=[1.-1e-10]*3)
    case('slightly_above',availability_fraction=[1.+1e-10]*3)
    case('no_mineral_n',availability_fraction=[0.]*3)
    case('ample_mineral_n',availability_fraction=[2.]*3)
    case('carbon_only_supplement',carbon_only=True)
    case('carbon_only_at_equality',availability_fraction=[1.]*3,carbon_only=True)
    case('plant_competition',plant_fraction=[.5,1.,2.])
    case('plant_carbon_only',plant_fraction=[.5,1.,2.],carbon_only=True)
    case('empty_organic_pools',carbon=[[0.]*6 for _ in range(3)],nitrogen=[[0.]*6 for _ in range(3)])
    case('zero_litter_n',nitrogen=[[0.,0.,0.]+row[3:] for row in cases[0]['nitrogen']])
    case('floating_litter_and_fixed_som',nitrogen=[[v/ratio for v,ratio in zip(row,[10.,20.,30.,90.,120.,70.])] for row in cases[0]['carbon']])
    case('other_target_cn',som_cn_ratio=[8.,15.,20.])
    real=lambda x:f'{float(x):.17e}_r8'
    array=lambda xs:'['+','.join(real(x) for x in xs)+']'
    def reshape(values,n):return [values[i:i+n] for i in range(0,len(values),n)]
    def matrix(field,rows):return ''.join(f'{field}(1,{j+1},:)={array(row)}\n' for j,row in enumerate(rows))
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),ndecomp_pools=6,ndecomp_cascade_transitions=8,nlevdecomp=3,num_bgc_soilc=1
integer,parameter::decomp_method=1,mimics_decomp=2
type bounds_type
integer::begc=1,endc=1
end type
type(bounds_type)::bounds
integer::c,j,k,l,fc,i,filter_bgc_soilc(1)=[1],cascade_donor_pool(8)=[1,2,3,4,4,5,5,6],cascade_receiver_pool(8)=[4,4,5,5,6,4,6,4]
logical::floating_cn_ratio_decomp_pools(6)=[.true.,.true.,.true.,.false.,.false.,.false.],carbon_only_flag
real(r8)::decomp_cpools_vr(1,3,6),decomp_npools_vr(1,3,6),cn_decomp_pools(1,3,6),initial_cn_ratio(6),decomp_k(1,3,6)
real(r8)::pathfrac_decomp_cascade(1,3,8),rf_decomp_cascade(1,3,8),p_decomp_cpool_loss(1,3,8),pmnf_decomp_cascade(1,3,8),ratio
real(r8)::immob(1,3),potential_immob_vr(1,3),gross_nmin_vr(1,3),p_decomp_npool_to_din(1,3,8)
real(r8)::sum_ndemand_vr(1,3),plant_ndemand_vr(1,3),sminn_vr(1,3),fpi_vr(1,3),actual_immob_vr(1,3),sminn_to_plant_vr(1,3),supplement_to_sminn_vr(1,3)
integer::nlimit(1,3)
real(r8)::dt
'''
    code+=matrix('decomp_k',reshape(base['expected']['rates'],6))
    code+=matrix('pathfrac_decomp_cascade',reshape(base['expected']['path'],8))
    code+=matrix('rf_decomp_cascade',reshape(base['expected']['respiration_fraction'],8))
    for cs in cases:
        code+=matrix('decomp_cpools_vr',cs['carbon'])+matrix('decomp_npools_vr',cs['nitrogen'])
        code+='initial_cn_ratio='+array([90.,90.,90.]+cs['som_cn_ratio'])+'\n'
        # Source leaves empty floating CN undefined; initialize only this
        # unused harness payload. Tests compare defined reference values only.
        code+='cn_decomp_pools=0._r8\np_decomp_cpool_loss=0._r8\npmnf_decomp_cascade=0._r8\n'
        code+=cn+'do k=1,8\ndo j=1,3\nc=1\n'+loss+demand+'endif\nenddo\nenddo\n'
        code+='gross_nmin_vr=0._r8\np_decomp_npool_to_din=0._r8\n'+totals
        code+='dt='+real(cs['timestep'])+'\n'
        code+='plant_ndemand_vr(1,:)=potential_immob_vr(1,:)*'+array(cs['plant_fraction'])+'\n'
        code+='sum_ndemand_vr=plant_ndemand_vr+potential_immob_vr\n'
        code+='sminn_vr(1,:)=sum_ndemand_vr(1,:)*dt*'+array(cs['availability_fraction'])+'\n'
        code+='supplement_to_sminn_vr=0._r8\ncarbon_only_flag='+('.true.' if cs['carbon_only'] else '.false.')+'\n'
        code+='do j=1,3\nc=1\n'+competition+'enddo\n'
        for field,n in [('cn_decomp_pools',6),('p_decomp_cpool_loss',8),('pmnf_decomp_cascade',8)]:
            code+=f"write(*,'(*(ES26.17E3,1X))')(({field}(1,j,i),i=1,{n}),j=1,3)\n"
        for field in ('potential_immob_vr','gross_nmin_vr','sminn_vr','plant_ndemand_vr','fpi_vr','actual_immob_vr','sminn_to_plant_vr','supplement_to_sminn_vr'):
            code+=f"write(*,'(*(ES26.17E3,1X))'){field}(1,:)\n"
        code+="write(*,'(*(I8,1X))')nlimit(1,:)\n"
    code+='''contains
logical function allocate_carbon_only()
allocate_carbon_only=carbon_only_flag
end function
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-decomposition-nitrogen-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-fmax-errors=4','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    fields=('cn_ratio','carbon_loss','mineral_demand','immobilization','gross_mineralization','mineral_input','plant_input','fraction','actual_immobilization','plant_uptake','supplement','limited')
    assert len(rows)==len(cases)*12
    for i,c in enumerate(cases):
        c['expected']=dict(zip(fields,rows[12*i:12*(i+1)]))
        c['mineral_nitrogen']=c['expected'].pop('mineral_input');c['plant_demand']=c['expected'].pop('plant_input')
    path=ROOT/'gpu_ctsm/fixtures/decomposition_nitrogen_reference.json'
    path.write_text(json.dumps(dict(scope='Extracted six-pool CENTURY floating/fixed CN, eight nonterminal SOM-recipient potential-N formulas, ordered totals and ordinary single-mineral-N competition; excludes nitrification/FUN/MIMICS/transport',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (POT,COMP,CASCADE)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        rates=base['expected']['rates'],path=base['expected']['path'],respiration=base['expected']['respiration_fraction'],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled potential-N/competition cases to {path}')


if __name__=='__main__':main()
