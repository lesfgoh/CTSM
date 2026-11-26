"""Compile pinned SurfaceRadiation cached-snow redistribution branches."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SurfaceRadiationMod.F90'


def main():
    source=SOURCE.read_text()
    a=source.index('          ! CASE1: No snow layers:')
    body=source[a:source.index('          ! This situation should not happen:',a)]
    cases=[]
    for old,current,subgrid,lake,depth in [(2,2,True,False,.2),(2,1,True,False,.2),
        (1,2,True,False,.2),(0,3,True,False,.2),(2,0,True,False,0.),
        (2,2,False,False,.05),(1,1,False,False,.05),(2,2,True,True,.05),
        (2,2,False,False,.10)]:
        fractions=([.3,.4,.3] if old==2 else [.7,.3] if old==1 else [0.])
        coeff=np.zeros((6,2,2));coeff[:old]=np.asarray(fractions[:-1])[:,None,None]
        coeff[-1]=fractions[-1]
        cases.append(dict(absorption=coeff.tolist(),cached_active=[i<old for i in range(5)],
            active=[i<current for i in range(5)],direct=[100.,50.],diffuse=[20.,30.],
            ground_absorbed=200. if (not subgrid or lake or current==0) else 180.,
            snow_absorbed=200.,snow_depth=depth,subgrid_fluxes=subgrid,lake=lake))
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlevsno=5,p=1,c=1,l=1,istdlak=1
integer::i,snl(1)
logical::use_subgrid_fluxes
real(r8)::sabg_lyr(1,-4:1),sabg(1),sabg_snow(1),sabg_snl_sum,sub_surf_abs_SW(1),snow_depth(1)
real(r8)::flx_absdv(1,-4:1),flx_absdn(1,-4:1),flx_absiv(1,-4:1),flx_absin(1,-4:1),trd(1,2),tri(1,2)
type landunit
 integer::itype(1)
end type
type(landunit)::lun
'''
    for case in cases:
        old=sum(case['cached_active']);current=sum(case['active'])
        coeff=np.asarray(case['absorption']);fixed=np.zeros_like(coeff)
        if old:fixed[5-old:5]=coeff[:old]
        fixed[-1]=coeff[-1]
        program+=f'snl=-{current}\nuse_subgrid_fluxes=.{str(case["subgrid_fluxes"]).lower()}.\nlun%itype={1 if case["lake"] else 2}\n'
        for name,key in [('sabg','ground_absorbed'),('sabg_snow','snow_absorbed'),('snow_depth','snow_depth')]:
            program+=f'{name}={case[key]:.17e}_r8\n'
        program+='trd(1,:)=[100._r8,50._r8];tri(1,:)=[20._r8,30._r8]\nsabg_snl_sum=0;sub_surf_abs_SW=0\n'
        for name,s,b in [('flx_absdv',0,0),('flx_absdn',0,1),('flx_absiv',1,0),('flx_absin',1,1)]:
            program+=f'{name}(1,:)=['+','.join(f'{x:.17e}_r8' for x in fixed[:,s,b])+']\n'
        program+=body+"write(*,'(*(ES26.17E3,1X))')sabg_lyr(1,:),sabg_snl_sum,sub_surf_abs_SW(1),sabg(1)-sabg_lyr(1,snl(1)+1)\n"
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-snow-absorption-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'fixture')],cwd=build,text=True).splitlines()
    for case,row in zip(cases,rows,strict=True):
        values=[float(x) for x in row.split()]
        case['expected']=dict(absorbed=values[:6],cached_active_sum=values[6],subsurface_fraction=values[7],penetrating=values[8])
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary='Unchanged SurfaceRadiation snow-layer redistribution, supplied absorption factors/streams/totals and current snl; no snow heat or host state advance.'),cases=cases)
    path=ROOT/'gpu_ctsm/fixtures/snow_absorption_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
