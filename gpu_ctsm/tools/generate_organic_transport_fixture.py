"""Compile pinned mixing profiles, Patankar bands, native solve and bedrock fold."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/soilbiogeochem/SoilBiogeochemLittVertTranspMod.F90'
TRIDIAGONAL=ROOT/'src/biogeophys/TridiagonalMod.F90'
STATE=ROOT/'src/soilbiogeochem/SoilBiogeochemStateType.F90'


def main():
    source=SOURCE.read_text()
    a=source.index('      !------ first get diffusivity / advection terms')
    profile=source[a:source.index('      !------ loop over litter/som types',a)]
    a=source.index('               if(.not. use_soil_matrixcn .or. s .eq. 1)then')
    faces=source[a:source.index('               ! Calculate the tridiagonal coefficients',a)]
    a=source.index('               ! Calculate the tridiagonal coefficients',a)
    solve=source[a:source.index('            else\n               ! for CWD pools',a)]
    # Fixed maximum-capacity harness passes the selected physical slices.
    for name in ('a_tri','b_tri','c_tri','r_tri'):
        solve=solve.replace(name+'(bounds%begc:bounds%endc, :)',name+'(bounds%begc:bounds%endc,0:nlevdecomp+1)')
    a=source.index('            if (.not. use_soil_matrixcn) then',source.index('            end if ! not CWD',a))
    fold=source[a:source.index('         end do ! s (pool loop)',a)]
    tri=TRIDIAGONAL.read_text();a=tri.index('  subroutine Tridiagonal (')
    tri=tri[a:tri.index('  end subroutine Tridiagonal',a)+len('  end subroutine Tridiagonal')]
    tri='\n'.join(line for line in tri.splitlines() if not line.lstrip().startswith(('use ','SHR_ASSERT_')))+'\n'
    state=STATE.read_text();a=state.index('  function get_spinup_latitude_term(')
    geographic=state[a:state.index('  end function get_spinup_latitude_term',a)+len('  end function get_spinup_latitude_term')]+'\n'
    cases=[]
    def case(name,**overrides):
        c=dict(name=name,n=4,nodes=[.025,.12,.34,.7,1.3],interfaces=[0.,.05,.2,.5,1.,1.8],thickness=[.05,.15,.3,.5],
            concentration=[[10.+3*j,5.+j] for j in range(4)],source=[[.2,-.1],[.1,.2],[0.,.1],[-.1,0.]],
            bedrock=4,active_layer=5.,last_year_active_layer=4.,diffusivity=1e-6,cryoturbation_diffusivity=3e-6,
            maximum_active_layer_depth=2.,maximum_cryoturbation_depth=3.,advection=0.,
            accelerated=False,pool_factors=[1.,1.],latitude=9.,timestep=1800.)
        c.update(overrides);cases.append(c)
    case('ordinary_bioturbation')
    case('downward_advection',advection=1e-6)
    case('upward_advection',advection=-1e-6)
    case('zero_mixing_floor',diffusivity=0.)
    case('tiny_negative_advection_floor',advection=-1e-40)
    case('fully_frozen',active_layer=0.,last_year_active_layer=0.)
    case('cryoturbation_previous_year',active_layer=.12,last_year_active_layer=.35)
    case('cryoturbation_at_threshold',active_layer=2.,last_year_active_layer=1.5)
    case('cryoturbation_finite_cutoff',active_layer=.35,last_year_active_layer=.2,maximum_cryoturbation_depth=.8)
    case('shallow_bedrock_bioturbation',bedrock=2)
    case('shallow_bedrock_empty_below',bedrock=2,concentration=[[10.,5.],[13.,6.],[0.,0.],[0.,0.]],
        source=[[.2,-.1],[.1,.2],[0.,0.],[0.,0.]])
    case('shallow_bedrock_cryoturbation',bedrock=2,active_layer=.2,last_year_active_layer=.3)
    case('one_soil_layer_above_bedrock',bedrock=1)
    case('zero_reaction_source',source=[[0.]*2 for _ in range(4)])
    case('negative_reaction_candidate',source=[[-12.,-6.],[0.,0.],[0.,0.],[1.2,.6]],diffusivity=1e-3)
    case('explicit_acceleration',accelerated=True,pool_factors=[1.,5.],latitude=60.)
    case('near_one_acceleration',accelerated=True,pool_factors=[1.+1e-7,1.-1e-7],latitude=-75.)
    case('single_physical_layer',n=1,nodes=[.04,.2],interfaces=[0.,.1,.3],thickness=[.1],
        concentration=[[10.,5.]],source=[[.2,-.1]],bedrock=1)
    real=lambda x:f'{float(x):.17e}_r8'
    array=lambda xs:'['+','.join(real(x) for x in xs)+']'
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),maxlev=4,ndecomp_pools=2,num_bgc_soilc=1
logical,parameter::use_soil_matrixcn=.false.
type bounds_type
integer::begc=1,endc=1
end type
type column_type
integer::nbedrock(1),gridcell(1)=[1]
end type
type gridcell_type
real(r8)::latdeg(1)
end type
type(bounds_type)::bounds
type(column_type)::col
type(gridcell_type)::grc
integer::nlevdecomp,s,i_type=1,fc,c,j,i,filter_bgc_soilc(1)=[1],spinup_state,jtop(1)
real(r8)::som_diffus,cryoturb_diffusion_k,max_altdepth_cryoturbation,max_depth_cryoturb,som_adv_flux,dtime
real(r8)::altmax(1),altmax_lastyear(1),som_adv_coef(1,maxlev+1),som_diffus_coef(1,maxlev+1),spinup_factor(2),spinup_term,epsilon
real(r8)::zsoi(maxlev+1),zisoi(maxlev+1),dzsoi_decomp(maxlev),dz_node(maxlev+1)
real(r8)::adv_flux(1,maxlev+1),diffus(1,maxlev+1),conc_trcr(1,0:maxlev+1)
real(r8)::a_tri(1,0:maxlev+1),b_tri(1,0:maxlev+1),c_tri(1,0:maxlev+1),r_tri(1,0:maxlev+1)
real(r8)::d_p1_zp1(1,maxlev+1),d_m1_zm1(1,maxlev+1),f_p1(1,maxlev+1),f_m1(1,maxlev+1),pe_p1(1,maxlev+1),pe_m1(1,maxlev+1)
real(r8)::w_m1,w_p1,d_m1,d_p1,aaa,pe,a_p_0,tri_ma_vr(1,100)
real(r8),target::concentrations(1,maxlev+1,2),sources(1,maxlev,2),tendencies(1,maxlev,2)
real(r8),pointer::conc_ptr(:,:,:),source(:,:,:),trcr_tendency_ptr(:,:,:)
real(r8)::matrix_input(1,100)
aaa(pe)=max(0._r8,(1._r8-.1_r8*abs(pe))**5)
epsilon=1.e-30
write(*,'(ES26.17E3)')epsilon
conc_ptr=>concentrations
source=>sources
trcr_tendency_ptr=>tendencies
'''
    fields=('effective_advection','effective_diffusivity','lower','diagonal','upper','rhs','solution','transport_tendency','concentration')
    for cs in cases:
        n=cs['n'];code+=f'nlevdecomp={n}\ncol%nbedrock={cs["bedrock"]}\n'
        for name,key in [('altmax','active_layer'),('altmax_lastyear','last_year_active_layer'),('grc%latdeg','latitude')]:code+=name+'='+real(cs[key])+'\n'
        for name,key in [('som_diffus','diffusivity'),('cryoturb_diffusion_k','cryoturbation_diffusivity'),
                ('max_altdepth_cryoturbation','maximum_active_layer_depth'),('max_depth_cryoturb','maximum_cryoturbation_depth'),
                ('som_adv_flux','advection'),('dtime','timestep')]:code+=name+'='+real(cs[key])+'\n'
        code+=f'spinup_state={1 if cs["accelerated"] else 0}\nspinup_factor='+array(cs['pool_factors'])+'\n'
        code+=f'zsoi(1:{n+1})='+array(cs['nodes'])+f'\nzisoi(1:{n+1})='+array(cs['interfaces'][1:])+f'\ndzsoi_decomp(1:{n})='+array(cs['thickness'])+'\n'
        code+='concentrations=0._r8\nsources=0._r8\ntendencies=0._r8\n'
        for j,(old,src) in enumerate(zip(cs['concentration'],cs['source'])):
            code+=f'concentrations(1,{j+1},:)='+array(old)+f'\nsources(1,{j+1},:)='+array(src)+'\n'
        code+=profile+f"write(*,'(*(ES26.17E3,1X))')som_adv_coef(1,1:{n+1})\nwrite(*,'(*(ES26.17E3,1X))')som_diffus_coef(1,1:{n+1})\n"
        code+='do s=1,2\n'+faces+solve
        for name in ('adv_flux','diffus'):code+=f"write(*,'(*(ES26.17E3,1X))'){name}(1,1:{n+1})\n"
        for name in ('a_tri','b_tri','c_tri','r_tri','conc_trcr'):code+=f"write(*,'(*(ES26.17E3,1X))'){name}(1,0:{n+1})\n"
        code+=fold+f"write(*,'(*(ES26.17E3,1X))')trcr_tendency_ptr(1,1:{n},s)\nwrite(*,'(*(ES26.17E3,1X))')conc_ptr(1,1:{n},s)\nenddo\n"
    code+='contains\n'+tri+geographic+'end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-organic-transport-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-fmax-errors=4','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    epsilon=rows[0][0];cursor=1
    for cs in cases:
        cs['expected']=dict(raw_advection=rows[cursor],raw_diffusivity=rows[cursor+1],pools=[]);cursor+=2
        for _ in range(2):cs['expected']['pools'].append(dict(zip(fields,rows[cursor:cursor+9])));cursor+=9
    assert cursor==len(rows)
    path=ROOT/'gpu_ctsm/fixtures/organic_transport_reference.json'
    path.write_text(json.dumps(dict(scope='Selected non-matrix non-CWD profiles, acceleration, source epsilon floor, exact Patankar bands, native Tridiagonal and sequential bedrock fold; data/type adapters only',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,TRIDIAGONAL,STATE)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],epsilon=epsilon,cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled organic transport cases to {path}')


if __name__=='__main__':main()
