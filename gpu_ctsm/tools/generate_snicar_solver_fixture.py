"""Compile unchanged SNICAR adding-doubling equations on mixed optical inputs.

The source input-domain/error-reporting and lookup/mixing wrappers are not
compiled here. Successful solver equations, delta transform and constants
are extracted directly; inputs and energy/error limits are recorded.
"""
import hashlib,json,subprocess,tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SnowSnicarMod.F90'


def main():
    source=SOURCE.read_text()
    a=source.index('    real(r8):: trndir(')
    declarations=source[a:source.index('    ! variables used for nonspherical',a)]
    a=source.index('                 snl_btm_itf = snl_btm + 1')
    solver=source[a:source.index('                 ! Absorbed flux in each layer',a)]
    a=source.index('                  if (DELTA == 1) then')
    delta=source[a:source.index('                 !--------------------------- End of snow',a)]
    cases=[dict(tau=t,omega=w,g=g,mu=mu,substrate=alb) for t,w,g,mu,alb in [
        ([.001],[.999],[.85],.7,.2),([1.],[.9],[.7],.7,.2),
        ([1000.,1.],[.9999,.8],[.89,.6],.5,.2),
        ([.5,3.],[.95,.8],[.7,.5],.7,.3),
        ([2.,4.,8.],[.999,.995,.9],[.85,.8,.7],.2,.15),
        ([.5],[.95],[.7],.0001,.2),([3.],[.99],[.8],1.,.99),
        ([1.],[0.],[0.],.7,.2),
        ([.1,.3,1.,3.,10.],[.999,.99,.95,.9,.8],[.8,.8,.7,.6,.5],.6,.1)]]
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlevsno=5,DELTA=1,ivis=1,inir=2,nir_bnd_bgn=2,c_idx=1,bnd_idx=1
integer::i,snl_top,snl_btm,flg_slr_in
real(r8)::tau(-4:0),omega(-4:0),g(-4:0),tau_star(-4:0),omega_star(-4:0),g_star(-4:0)
real(r8)::mu_not,albsfc(1,2),albedo,F_sfc_pls,F_abs(-4:0)
'''+declarations+'\n'
    for case in cases:
        n=len(case['tau']);top=1-n
        program+=f'snl_top={top}\nsnl_btm=0\nmu_not=max({case["mu"]:.17e}_r8,.01_r8)\nalbsfc={case["substrate"]:.17e}_r8\n'
        program+='tau=0._r8;omega=0._r8;g=0._r8\n'
        for name in ('tau','omega','g'):
            program+=f'{name}({top}:0)=['+','.join(f'{x:.17e}_r8' for x in case[name])+']\n'
        program+=delta+'\nexp_min=exp(-argmax)\ndo flg_slr_in=1,2\n'+solver
        program+='do i=snl_top,snl_btm\nF_abs(i)=dftmp(i)-dftmp(i+1)\nenddo\n'
        program+="write(*,'(*(ES26.17E3,1X))') albedo,max(0._r8,F_abs(snl_top:0)),max(0._r8,dftmp(1)), &\n"
        program+='F_abs(snl_top:0),dftmp(1),1._r8-(sum(F_abs(snl_top:0))+dftmp(1)+F_sfc_pls)\nenddo\n'
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-snicar-solver-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        output=subprocess.check_output([str(build/'fixture')],text=True)
    rows=[[float(x) for x in row.split()] for row in output.splitlines()]
    assert len(rows)==2*len(cases)
    for k,case in enumerate(cases):
        n=len(case['tau']);r=rows[2*k:2*k+2]
        case['expected']=dict(albedo=[x[0] for x in r],absorption=[x[1:n+2] for x in r],
            raw_absorption=[x[n+2:2*n+3] for x in r],energy_residual=[x[-1] for x in r])
        assert all(abs(x[-1])<=1e-5 for x in r)
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary='Mixed raw tau/omega/g; source DELTA=1, 8-angle integration, cutoff/floor; no table/mixing/broadband/SZA wrappers.')
    path=ROOT/'gpu_ctsm/fixtures/snicar_solver_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
