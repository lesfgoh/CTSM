"""Compile pinned source optical/thermal ground-SW and balance-check expressions."""
from pathlib import Path
import hashlib,json,subprocess,tempfile
ROOT=Path(__file__).resolve().parents[2]


def main():
    RAD=ROOT/'src/biogeophys/SurfaceRadiationMod.F90'
    HEAT=ROOT/'src/biogeophys/SoilTemperatureMod.F90'
    CHECK=ROOT/'src/biogeophys/BalanceCheckMod.F90'
    rad,heat,check=[p.read_text() for p in (RAD,HEAT,CHECK)]
    a=rad.index('             absrad  = trd(p,ib)*(1._r8-albsod')
    b=rad.index('             if (lun%itype(l)',a)
    absorption=rad[a:b]
    a=rad.index('             if (snl(c) == 0)',b)
    b=rad.index('             if (use_snicar_frc)',a)
    common=rad[a:b]
    a=heat.index('            sabg_chk(p) = frac_sno_fluxes(c)')
    weighted=heat[a:heat.index('\n',a)]
    a=check.index('                   errsol(p) = fsa(p) + fsr(p)')
    solar=check[a:check.index('             else',a)]
    a=check.index('                errseb(p) = sabv(p) + sabg_chk(p)')
    surface=check[a:check.index('             else',a)]
    program='''program audit
    implicit none
    integer,parameter::r8=kind(1.d0),p=1,c=1,g=1,l=1,istdlak=2
    integer::ib,snl(1)
    logical::use_subgrid_fluxes
    real(r8)::trd(1,2),tri(1,2),albsod(1,2),albsoi(1,2),albsnd_hst(1,2),albsni_hst(1,2),albgrd(1,2),albgri(1,2),absrad
    real(r8)::sabg_soil(1),sabg_snow(1),sabg(1),fsa(1),sabg_chk(1),frac_sno_fluxes(1),fraction
    real(r8)::errsol(1),errseb(1),fsr(1),forc_solad_col(1,2),forc_solai(1,2),sabv(1),forc_lwrad(1)
    real(r8)::eflx_lwrad_out(1),eflx_sh_tot(1),eflx_lh_tot(1),eflx_soil_grnd(1),dhsdt_canopy(1)
    type landunit
    integer::itype(1)
    end type
    type(landunit)::lun
    '''
    cases=[(.2,.6,True,True,False),(.7,.1,True,True,False),(.2,.2,True,True,False),
           (.7,.1,False,True,False),(.7,.1,True,False,False),(.7,.1,True,True,True)]
    for old,current,resolved,subgrid,lake in cases:
     program+=f'fraction={old:.17e}_r8\nfrac_sno_fluxes={current:.17e}_r8\nsnl={-2 if resolved else 0}\nuse_subgrid_fluxes=.{str(subgrid).lower()}.\nlun%itype={2 if lake else 1}\n'
     program+='''trd(1,:)=[100._r8,80._r8];tri(1,:)=[30._r8,20._r8]
    albsod(1,:)=[.15_r8,.30_r8];albsoi(1,:)=[.17_r8,.32_r8]
    albsnd_hst(1,:)=[.80_r8,.50_r8];albsni_hst(1,:)=[.78_r8,.48_r8]
    albgrd=(1-fraction)*albsod+fraction*albsnd_hst
    albgri=(1-fraction)*albsoi+fraction*albsni_hst
    sabg_soil=0;sabg_snow=0;sabg=0;fsa=60;sabv=60
    forc_solad_col=100;forc_solai=100
    forc_lwrad=0;eflx_lwrad_out=0;eflx_sh_tot=0;eflx_lh_tot=0;dhsdt_canopy=0
     do ib=1,2
    '''+absorption+common+'enddo\n'+weighted+'''
    fsr=400-fsa
    eflx_soil_grnd=sabv+sabg_chk
    '''+solar+surface+"write(*,'(*(ES26.17E3,1X))')sabg_soil,sabg_snow,sabg,sabg_chk,errsol,errseb, &\n sabg_chk-sabg,(frac_sno_fluxes-fraction)*(sabg_snow-sabg_soil)\n"
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-ground-budget-audit-') as d:
     build=Path(d);(build/'audit.F90').write_text(program)
     subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','audit.F90','-o','audit'],cwd=build,check=True)
     rows=subprocess.check_output([str(build/'audit')],text=True).splitlines()
    metadata={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (RAD,HEAT,CHECK)}
    result={'metadata':dict(source_sha256=metadata,compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()),'boundary':'Source tile absorption/common-mean branches, sabg_chk and solar/SEB expressions. Harness supplies transmitted flux, cached albedo blend and a thermally closed sink; no heat solve.','cases':[]}
    for case,row in zip(cases,rows,strict=True):
     values=[float(x) for x in row.split()]
     result['cases'].append(dict(cached_fraction=case[0],current_fraction=case[1],resolved=case[2],subgrid=case[3],lake=case[4],expected=values))
     assert abs(values[4])<1e-10 and abs(values[5])<1e-10
     assert abs(values[6]-values[7])<1e-10
    path=ROOT/'gpu_ctsm/fixtures/ground_budget_reference.json';path.write_text(json.dumps(result,indent=2)+'\n')
    print(path)



if __name__=='__main__':main()
