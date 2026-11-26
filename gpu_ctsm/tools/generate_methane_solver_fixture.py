"""Native faces/bands/RHS/Tridiagonal/safeguards with compiled phase inputs."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'
TRI=ROOT/'src/biogeophys/TridiagonalMod.F90'
PHASE=ROOT/'gpu_ctsm/fixtures/methane_diffusion_reference.json'


def main():
    text=SOURCE.read_text();a=text.index('         ! Set up coefficients for tridiagonal solver',text.index('  subroutine ch4_tran'))
    body=text[a:text.index('      enddo  ! species',a)]
    # Strip diagnostic warnings only, preserving the deficit correction.
    a=body.index('                     if (deficit > 1.e-3_r8')
    b=body.index('                     conc_ch4_rel(c,j) = 0._r8',a)
    body=body[:a]+body[b:]
    # Record native raw solution/bands/RHS before positivity operations.
    for species,name in [(1,'conc_ch4_rel'),(2,'conc_o2_rel')]:
        pattern=r'(call Tridiagonal\(bounds,.*?'+name+r'\(bounds%begc:bounds%endc,\s*:\)\))'
        extra=f'\nraw_ref(:,{species})={name}(1,:)\na_ref(:,{species})=at(1,:)\nb_ref(:,{species})=bt(1,:)\nc_ref(:,{species})=ct(1,:)\nr_ref(:,{species})=rt(1,:)\n'
        body,count=re.subn(pattern,lambda m:m.group(1)+extra,body,count=1,flags=re.S)
        assert count==1
    # Raw CH4 flux is recorded before its positivity adjustment.
    body=body.replace('            ! Ensure that concentrations stay above 0\n',
        '            raw_flux_ref=ch4_surf_diff(1)\n            ! Ensure that concentrations stay above 0\n',1)
    tri=TRI.read_text();a=tri.index('  subroutine Tridiagonal (')
    tri=tri[a:tri.index('  end subroutine Tridiagonal',a)+len('  end subroutine Tridiagonal')]
    tri='\n'.join(line for line in tri.splitlines() if not line.lstrip().startswith(('use ','SHR_ASSERT_')))+'\n'
    reference=json.loads(PHASE.read_text());cases=[]
    for c in reference['cases']:
        cases.append(dict(name=c['name'],phase_case=c['name'],surface_thickness=.05,timestep=1800.,
            source=[[0.,0.]]*4,diffusivity_scale=1.,phase=c['expected'],thickness=c['thickness'],water_table_layer=c['water_table_layer'],saturated=c['saturated']))
    base=cases[0]
    def case(name,**kw):
        c=dict(base,name=name);c.update(kw);cases.append(c)
    case('positive_explicit_source',source=[[1e-7,2e-6],[1e-6,3e-6],[2e-6,4e-6],[3e-6,5e-6]])
    case('negative_explicit_source',source=[[-1e-6,-2e-6]]*4)
    case('large_negative_source_safeguards',source=[[-.001,-.01]]*4)
    case('large_oxygen_source_cap',source=[[0.,1.]]*4)
    case('short_timestep',timestep=1.)
    case('different_virtual_thickness',surface_thickness=.2)
    saturated_case=next(c for c in cases if c['name']=='inundated_surface_water')
    case('source_balance_rejects_saturated_Henry_mismatch',phase=saturated_case['phase'],phase_case='inundated_surface_water',
        water_table_layer=0,saturated=True,diffusivity_scale=1e6)
    real=lambda v:f'{float(v):.17e}_r8'
    arr=lambda vs:'['+','.join(real(v) for v in vs)+']'
    flat=lambda xs:[xs[j][k] for k in range(2) for j in range(len(xs))]
    code='''program reference
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=3,num_methc=1
integer::c,j,g,s,fc,filter_methc(1)=[1],jwt(1),sat,jtop(1)
type bounds_type
integer::begc=1,endc=1
end type
type column_type
integer::gridcell(1)=[1]
end type
type(bounds_type)::bounds
type(column_type)::col
real(r8)::dtime_ch4,dzj,dzm1,deficit,scale_factor_gasdiff=1._r8
real(r8)::surface_layer_thickness(1),dz(1,3),diffus(1,-1:3),diffus_ref(0:3,2),spec_grnd_cond(1,2)
real(r8)::k_h_cc(1,-1:3,2),epsilon_t(1,0:3,2),epsilon_t_old(1,0:3,2),source(1,0:3,2),source_old(1,0:3,2)
real(r8)::conc_ch4_rel(1,-1:3),conc_o2_rel(1,-1:3),conc_ch4_rel_old(1,-1:3),c_atm(1,2)
real(r8)::dp1_zp1(1,0:3),dm1_zm1(1,0:3),at(1,-1:3),bt(1,-1:3),ct(1,-1:3),rt(1,-1:3)
real(r8)::ch4_surf_diff(1),ch4_surf_ebul(1),ch4_ebul_total(1)=0._r8
real(r8)::raw_ref(-1:3,2),a_ref(-1:3,2),b_ref(-1:3,2),c_ref(-1:3,2),r_ref(-1:3,2),dm_ref(0:3,2),dp_ref(0:3,2)
real(r8)::initial(0:3,2),final(0:3,2),raw_flux_ref,prebalance_flux,errch4
logical::balance_valid
'''
    for c in cases:
        p=c['phase'];rel=list(zip(p['relative_methane'],p['relative_oxygen']))
        for lhs,values,shape in [('k_h_cc(1,:,:)',p['henry'],'[5,2]'),('epsilon_t(1,:,:)',p['capacity'],'[4,2]'),
            ('diffus_ref',p['diffusivity'],'[4,2]'),('source(1,:,:)',c['source'],'[4,2]')]:
            if lhs=='diffus_ref':values=[[v*c['diffusivity_scale'] for v in row] for row in values]
            code+=lhs+'=reshape('+arr(flat(values))+','+shape+')\n'
        code+='conc_ch4_rel(1,:)='+arr(p['relative_methane'])+'\nconc_o2_rel(1,:)='+arr(p['relative_oxygen'])+'\n'
        code+='initial(:,1)=conc_ch4_rel(1,0:3)*epsilon_t(1,:,1)\ninitial(:,2)=conc_o2_rel(1,0:3)*epsilon_t(1,:,2)\n'
        code+='c_atm(1,:)='+arr(rel[0])+'\nspec_grnd_cond(1,:)='+arr(p['conductance'])+'\ndz(1,:)='+arr(c['thickness'])+'\n'
        code+=f'surface_layer_thickness={real(c["surface_thickness"])}\ndtime_ch4={real(c["timestep"])}\njwt={c["water_table_layer"]}\nsat={int(c["saturated"])}\n'
        code+='do s=1,2\ndiffus(1,0:3)=diffus_ref(:,s)\ndp1_zp1=0._r8\n'+body+'\ndm_ref(:,s)=dm1_zm1(1,:)\ndp_ref(:,s)=dp1_zp1(1,:)\nenddo\n'
        code+='''final(:,1)=conc_ch4_rel(1,0:3)*epsilon_t(1,:,1)
final(:,2)=conc_o2_rel(1,0:3)*epsilon_t(1,:,2)
prebalance_flux=ch4_surf_diff(1)
errch4=(final(0,1)-initial(0,1)-source(1,0,1)*dtime_ch4)*surface_layer_thickness(1)
do j=1,nlevsoi
errch4=errch4+(final(j,1)-initial(j,1)-source(1,j,1)*dtime_ch4)*dz(1,j)
enddo
errch4=errch4+ch4_surf_diff(1)*dtime_ch4
balance_valid=abs(errch4)<1.e-8_r8
if(balance_valid) ch4_surf_diff(1)=ch4_surf_diff(1)-errch4/dtime_ch4
'''
        for name in ['dm_ref','dp_ref','a_ref','b_ref','c_ref','r_ref','raw_ref','final']:
            code+='write(*,*) '+name+'\n'
        code+='write(*,*) raw_flux_ref,prebalance_flux,ch4_surf_diff,errch4\nwrite(*,*) merge(1,0,balance_valid)\n'
    code+='contains\n'+tri+'\nend program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==10*len(cases)
    for i,c in enumerate(cases):
        c['expected']={key:[float(v) for v in rows[10*i+k].split()] for k,key in enumerate(['lower_face','upper_face','lower','diagonal','upper','rhs','raw_relative','concentration','flux'])}
        c['expected']['balance_valid']=bool(int(rows[10*i+9]))
        for key,n in [('lower_face',4),('upper_face',4),('lower',5),('diagonal',5),('upper',5),('rhs',5),('raw_relative',5),('concentration',4)]:
            xs=c['expected'][key];c['expected'][key]=[[xs[j],xs[n+j]] for j in range(n)]
    path=ROOT/'gpu_ctsm/fixtures/methane_solver_reference.json'
    path.write_text(json.dumps(dict(scope='Native faces, matrix/RHS, original Tridiagonal, CH4/O2 safeguards and methane balance absorption; starting phase coefficients from independent compiled fixture',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,TRI,PHASE)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled gas solver cases to {path}')


if __name__=='__main__':main()
