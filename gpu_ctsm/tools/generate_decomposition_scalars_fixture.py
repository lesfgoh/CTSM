"""Compile soilpsi producer and selected vertical BGC environmental blocks."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BGC=ROOT/'src/soilbiogeochem/SoilBiogeochemDecompCascadeBGCMod.F90'
HYDRO=ROOT/'src/biogeophys/HydrologyNoDrainageMod.F90'


def main():
    bgc=BGC.read_text();hydro=HYDRO.read_text()
    a=bgc.rindex('         if ( .not. use_century_tfunc ) then')
    b=bgc.index('         ! calculate the rate constant scalar for soil water content.',a)
    thermal=bgc[a:b]
    a=bgc.index('         do j = 1,nlevdecomp',b)
    b=bgc.index('         if (use_lch4) then',a)
    moisture=bgc[a:b]
    a=b;b=bgc.index('      end if\n\n      if ( normalize_q10_to_century_tfunc ) then',a)
    oxygen=bgc[a:b]
    a=bgc.index('      if ( normalize_q10_to_century_tfunc ) then',b)
    b=bgc.index('      ! add a term to reduce decomposition rate at depth',a)
    normalization=bgc[a:b]
    a=bgc.index('      do j = 1, nlevdecomp',b)
    b=bgc.index('      ! calculate rate constants for all litter and som pools',a)
    depth=bgc[a:b]
    a=hydro.index('               if (h2osoi_liq(c,j) > 0._r8) then',hydro.index('         ! Update soilpsi.'))
    b=hydro.index('            end do',a)
    potential=hydro[a:b]
    cases=[]
    def case(name,**kwargs):
        c=dict(name=name,liquid=[0.,20.,300.],thickness=[.05,.15,.3],porosity=[.45]*3,
            saturated_suction=[100.]*3,exponent=[4.]*3,temperature=[260.,273.15,298.15],
            potential=[-15.,-1.,-.001],depth=[.025,.125,.35],q10=2.,frozen_q10=4.,
            minimum_potential=-15.,maximum_potential=-.01,depth_efolding=.5,minimum_oxygen=.1,
            normalization_temperature=15.,century=False,normalize=True,methane=False,anoxia=False,
            oxygen_stress=[0.,.4,1.])
        c.update(kwargs);cases.append(c)
    case('default_normalized_q10')
    case('unnormalized_q10',normalize=False)
    case('century',century=True,normalize=False)
    case('warm',temperature=[288.15,298.15,313.15])
    case('cold',temperature=[220.,250.,273.14999999])
    case('dry_boundaries',potential=[-15.000001,-15.,-14.999999])
    case('wet_boundaries',potential=[-.0100001,-.01,0.])
    case('anoxia_floor',methane=True,anoxia=True,oxygen_stress=[0.,.05,.9])
    case('oxygen_not_upper_clipped',methane=True,anoxia=True,oxygen_stress=[.2,1.,1.1])
    case('methane_without_anoxia',methane=True,oxygen_stress=[0.,0.,0.])
    case('normalization_other_parameters',q10=1.5,frozen_q10=1.8,normalization_temperature=20.)
    case('soil_saturation_floor_and_no_upper_cap',liquid=[1e-9,.001,300.])
    real=lambda x:f'{float(x):.17e}_r8'
    array=lambda xs:'['+','.join(real(x) for x in xs)+']'
    logical=lambda x:'.true.' if x else '.false.'
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlevdecomp=3,num_bgc_soilc=1
real(r8),parameter::SHR_CONST_TKFRZ=273.15_r8,SHR_CONST_PI=acos(-1._r8),denh2o=1000._r8
type bounds_type
integer::begc=1,endc=1
end type
type(bounds_type)::bounds
integer::filter_bgc_soilc(1)=[1],fc,c,j
real(r8)::t_soisno(1,3),soilpsi(1,3),h2osoi_liq(1,3),dz(1,3),watsat(1,3),sucsat(1,3),bsw(1,3)
real(r8)::vwc,fsattmp,psi,t1,catanf,catanf_30,Q10hr,froz_q10,minpsi,maxpsi,normalization_factor,normalization_tref
real(r8)::t_scalar(1,3),w_scalar(1,3),o_scalar(1,3),depth_scalar(1,3),zsoi(3),decomp_depth_efolding
real(r8)::o2stress_unsat(1,3),mino2lim
logical::use_century_tfunc,normalize_q10_to_century_tfunc,use_lch4,anoxia
catanf(t1)=11.75_r8+(29.7_r8/SHR_CONST_PI)*atan(SHR_CONST_PI*.031_r8*(t1-15.4_r8))
catanf_30=catanf(30._r8)
'''
    for cs in cases:
        for key,field in [('liquid','h2osoi_liq(1,:)'),('thickness','dz(1,:)'),('porosity','watsat(1,:)'),
                ('saturated_suction','sucsat(1,:)'),('exponent','bsw(1,:)')]:code+=field+'='+array(cs[key])+'\n'
        code+='c=1\ndo j=1,3\n'+potential+'enddo\n'
        code+="write(*,'(*(ES26.17E3,1X))')soilpsi(1,:)\n"
        for key,field in [('temperature','t_soisno(1,:)'),('potential','soilpsi(1,:)'),('depth','zsoi'),
                ('oxygen_stress','o2stress_unsat(1,:)')]:code+=field+'='+array(cs[key])+'\n'
        for key,field in [('q10','Q10hr'),('frozen_q10','froz_q10'),('minimum_potential','minpsi'),
                ('maximum_potential','maxpsi'),('depth_efolding','decomp_depth_efolding'),
                ('minimum_oxygen','mino2lim'),('normalization_temperature','normalization_tref')]:code+=field+'='+real(cs[key])+'\n'
        for key,field in [('century','use_century_tfunc'),('normalize','normalize_q10_to_century_tfunc'),
                ('methane','use_lch4'),('anoxia','anoxia')]:code+=field+'='+logical(cs[key])+'\n'
        code+=thermal+moisture+oxygen+normalization+depth
        code+="write(*,'(*(ES26.17E3,1X))')t_scalar(1,:),w_scalar(1,:),o_scalar(1,:),depth_scalar(1,:)\n"
    code+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-decomposition-scalars-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==2*len(cases)
    for i,c in enumerate(cases):c['expected']=dict(soil_potential=rows[2*i],scalars=rows[2*i+1])
    path=ROOT/'gpu_ctsm/fixtures/decomposition_scalars_reference.json'
    path.write_text(json.dumps(dict(scope='Extracted HydrologyNoDrainage soilpsi and vertical BGC thermal/moisture/oxygen/normalization/depth blocks; no cascade/pool advance or nonvertical branch',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (HYDRO,BGC)},
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled decomposition-scalar cases to {path}')


if __name__=='__main__':main()
