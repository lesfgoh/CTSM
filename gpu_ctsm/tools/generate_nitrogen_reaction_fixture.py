"""Compile actual N transfer and non-FUN split-N reaction source increments."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
ACT=ROOT/'src/soilbiogeochem/SoilBiogeochemDecompMod.F90'
UPDATE=ROOT/'src/soilbiogeochem/SoilBiogeochemNStateUpdate1Mod.F90'
CONSTANTS=ROOT/'src/main/clm_varcon.F90'
POTENTIAL=ROOT/'gpu_ctsm/fixtures/decomposition_nitrogen_reference.json'


def main():
    reference=json.loads(POTENTIAL.read_text());source=ACT.read_text();u=UPDATE.read_text()
    a=source.index('                  if (decomp_npools_vr(c,j,cascade_donor_pool(k)) > 0._r8 .and.')
    transfer=source[a:source.index('                  if ( cascade_receiver_pool(k) /= 0 ) then',a)]
    a=u.index('      do k = 1, ndecomp_cascade_transitions',u.index('      ! decomposition fluxes'))
    organic=u[a:u.index('   end if  !',a)]
    a=u.index('               ! mineralization fluxes (divert a fraction')
    mineral=u[a:u.index('               ! update diagnostic total',a)]
    constant=next(line for line in CONSTANTS.read_text().splitlines() if line.lstrip().startswith('real(r8), public, parameter :: nitrif_n2o_loss_frac')).replace(', public','')
    cases=[]
    def case(name,base=0,**overrides):
        b=reference['cases'][base]
        c=dict(name=name,carbon=b['carbon'],nitrogen=b['nitrogen'],som_cn_ratio=b['som_cn_ratio'],
            cn_ratio=b['expected']['cn_ratio'],potential_carbon_loss=b['expected']['carbon_loss'],
            potential_mineral_demand=b['expected']['mineral_demand'],
            potential_immobilization=b['expected']['immobilization'],gross_mineralization=b['expected']['gross_mineralization'],
            fraction=[.25,.5,1.],nh4_share=[.7,.5,.2],ammonium=[1.]*3,nitrate=[1.]*3,
            organic_input=[[1e-8*(i+j+1) if i<3 else 0. for i in range(6)] for j in range(3)],
            ammonium_input=[1e-7,2e-7,0.],nitrate_input=[0.]*3,
            plant_nh4=[1e-7,0.,2e-7],plant_no3=[0.,1e-7,1e-7],
            nitrification=[1e-7,2e-7,0.],denitrification=[0.,1e-7,1e-7],supplement=[0.]*3,timestep=1800.)
        c.update(overrides);cases.append(c)
    case('prescribed_split_receipts')
    case('unlimited_immobilization',fraction=[1.]*3)
    case('no_immobilization',fraction=[0.]*3)
    case('all_immobilization_nh4',nh4_share=[1.]*3)
    case('all_immobilization_no3',nh4_share=[0.]*3)
    case('one_day',timestep=86400.)
    case('explicit_supplement',supplement=[1e-6,2e-6,3e-6])
    case('zero_litter_n',base=11)
    case('empty_organic',base=10)
    case('no_external_organic_input',organic_input=[[0.]*6 for _ in range(3)])
    real=lambda x:f'{float(x):.17e}_r8'
    array=lambda xs:'['+','.join(real(x) for x in xs)+']'
    def reshape(values,n):return [values[i:i+n] for i in range(0,len(values),n)]
    def matrix(field,rows):return ''.join(f'{field}(1,{j+1},:)={array(row)}\n' for j,row in enumerate(rows))
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),ndecomp_cascade_transitions=8,nlevdecomp=3,num_bgc_soilc=1,i_atm=0
integer::c,j,k,fc,i,filter_bgc_soilc(1)=[1],cascade_donor_pool(8)=[1,2,3,4,4,5,5,6],cascade_receiver_pool(8)=[4,4,5,5,6,4,6,4]
logical,parameter::use_fun=.false.
'''+constant+'''
type flux_type
real(r8)::decomp_npools_sourcesink_col(1,3,6),decomp_cascade_ntransfer_vr_col(1,3,8),decomp_cascade_sminn_flux_vr_col(1,3,8)
real(r8)::gross_nmin_vr_col(1,3),actual_immob_nh4_vr_col(1,3),actual_immob_no3_vr_col(1,3)
real(r8)::smin_nh4_to_plant_vr_col(1,3),smin_no3_to_plant_vr_col(1,3),f_nit_vr_col(1,3),f_denit_vr_col(1,3),supplement_to_sminn_vr_col(1,3)
real(r8)::sminn_to_plant_fun_nh4_vr_col(1,3),sminn_to_plant_fun_no3_vr_col(1,3)
end type
type state_type
real(r8)::smin_nh4_vr_col(1,3),smin_no3_vr_col(1,3)
end type
type(flux_type)::nf
type(state_type)::ns
real(r8)::decomp_npools_vr(1,3,6),cn_decomp_pools(1,3,6),p_decomp_cpool_loss(1,3,8),decomp_cascade_ntransfer_vr(1,3,8)
real(r8)::pmnf(1,3,8),fraction(3),share(3),immob(1,3),input_n(1,3,6),candidate(1,3,6),dt
'''
    for cs in cases:
        code+=matrix('decomp_npools_vr',cs['nitrogen'])+matrix('cn_decomp_pools',reshape(cs['cn_ratio'],6))
        code+=matrix('p_decomp_cpool_loss',reshape(cs['potential_carbon_loss'],8))+matrix('pmnf',reshape(cs['potential_mineral_demand'],8))
        code+='fraction='+array(cs['fraction'])+'\nshare='+array(cs['nh4_share'])+'\ndt='+real(cs['timestep'])+'\n'
        code+='do k=1,8\ndo j=1,3\nif(pmnf(1,j,k)>0._r8)then\np_decomp_cpool_loss(1,j,k)=p_decomp_cpool_loss(1,j,k)*fraction(j)\npmnf(1,j,k)=pmnf(1,j,k)*fraction(j)\nendif\nc=1\n'+transfer+'enddo\nenddo\n'
        code+=matrix('input_n',cs['organic_input'])
        code+='nf%decomp_npools_sourcesink_col=input_n*dt\nnf%decomp_cascade_ntransfer_vr_col=decomp_cascade_ntransfer_vr\nnf%decomp_cascade_sminn_flux_vr_col=pmnf\n'+organic
        code+='immob(1,:)='+array(cs['potential_immobilization'])+'*fraction\n'
        code+='nf%actual_immob_nh4_vr_col(1,:)=immob(1,:)*share\nnf%actual_immob_no3_vr_col(1,:)=immob(1,:)*(1._r8-share)\n'
        code+='nf%gross_nmin_vr_col(1,:)='+array(cs['gross_mineralization'])+'\n'
        for key,field in [('plant_nh4','smin_nh4_to_plant_vr_col'),('plant_no3','smin_no3_to_plant_vr_col'),
                ('nitrification','f_nit_vr_col'),('denitrification','f_denit_vr_col'),('supplement','supplement_to_sminn_vr_col')]:code+='nf%'+field+'(1,:)='+array(cs[key])+'\n'
        code+='ns%smin_nh4_vr_col(1,:)='+array(cs['ammonium'])+'+'+array(cs['ammonium_input'])+'*dt\n'
        code+='ns%smin_no3_vr_col(1,:)='+array(cs['nitrate'])+'+'+array(cs['nitrate_input'])+'*dt\n'
        code+='do j=1,3\nc=1\n'+mineral+'enddo\ncandidate=decomp_npools_vr+nf%decomp_npools_sourcesink_col\n'
        for field,n in [('decomp_cascade_ntransfer_vr',8),('nf%decomp_npools_sourcesink_col',6),('candidate',6)]:
            code+=f"write(*,'(*(ES26.17E3,1X))')(({field}(1,j,i),i=1,{n}),j=1,3)\n"
        code+="write(*,'(*(ES26.17E3,1X))')ns%smin_nh4_vr_col(1,:)\nwrite(*,'(*(ES26.17E3,1X))')ns%smin_no3_vr_col(1,:)\n"
    code+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-nitrogen-reaction-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-fmax-errors=4','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==len(cases)*5
    for i,c in enumerate(cases):c['expected']=dict(zip(('donor_transfer','organic_source','organic','ammonium','nitrate'),rows[5*i:5*(i+1)]))
    path=ROOT/'gpu_ctsm/fixtures/nitrogen_reaction_reference.json'
    path.write_text(json.dumps(dict(scope='Extracted actual N transfer and organic/mineral reaction source blocks; prescribed coherent split-competition receipts, no transport/leaching or potential production',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ACT,UPDATE,CONSTANTS,POTENTIAL)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled N reaction cases to {path}')


if __name__=='__main__':main()
