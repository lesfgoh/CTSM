"""Compile original non-hillslope SubsurfaceLateralFlow water statements."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SoilHydrologyMod.F90'


def main():
    text=SOURCE.read_text();start=text.index('   subroutine SubsurfaceLateralFlow(')
    section=text[start:text.index('   end subroutine SubsurfaceLateralFlow',start)]
    init=section[section.index('       ! Convert layer thicknesses'):section.index('       ! Initial set')]
    tables=section[section.index('      ! The layer index'):section.index('      do fc = 1, num_hydrologyc\n         c = filter_hydrologyc(fc)\n         l = col%landunit(c)')]
    start=section.index('            ! Non-hillslope columns')
    rate=section[start:section.index('            ! convert flux',start)]
    removal=section[section.index('      !-- Topographic runoff'):section.index('       ! No drainage for urban')]
    expressions=init+tables+'\nc=1\nqflx_latflow_out=0._r8\n'+rate+removal
    for a,b in {'params_inst%e_ice':'e_ice','params_inst%baseflow_scalar':'baseflow_scalar',
        'params_inst%n_baseflow':'power','params_inst%aq_sp_yield_min':'yield_min',
        'col%topo_slope':'slope','lun%urbpoi(col%landunit(c))':'.false.'}.items():
        expressions=expressions.replace(a,b)
    cases=[]
    for changes in ({},{'depth':0.},{'depth':.5},{'depth':2.},{'scalar':1000.},
        {'bedrock':2},{'slope':0.},{'liquid':[0.,0.,0.,0.],'depth':2.},
        {'liquid':[15.,50.,100.,0.],'depth':2.},
        {'liquid':[30.,80.,150.,260.],'slope':0.},
        {'ice':[20.,50.,40.,0.],'liquid':[1.,5.,50.,150.]},
        {'ice':[30.,0.,0.,0.],'liquid':[0.,50.,100.,200.],'slope':0.}):
        case=dict(depth=.1,scalar=.01,slope=15.,bedrock=4,liquid=[15.,55.,110.,200.],ice=[0.]*4)
        case.update(changes);cases.append(case)
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=4,num_hydrologyc=1
integer::c,j,fc,i,jwt(1),filter_hydrologyc(1)=[1],nbedrock(1)
real(r8),parameter::rpi=acos(-1._r8),denice=917._r8,watmin=.01_r8,pondmx=0._r8
logical,parameter::no_lateral_flow=.false.
real(r8)::zi(1,0:4),dz(1,4),dzmm(1,4),watsat(1,4),sucsat(1,4),bsw(1,4),eff_porosity(1,4)
real(r8)::h2osoi_liq(1,4),h2osoi_ice(1,4),icefrac(1,4),ice_imped(1,4),zwt(1),frost_table(1),slope(1)
real(r8)::qflx_latflow_out(1),qflx_latflow_in(1),qflx_net_latflow(1),qflx_latflow_avg(1)
real(r8)::qflx_rsub_sat(1),qflx_drain(1),qflx_ice_runoff_xs(1),qflx_qrgwl(1),qflx_snwcp_liq(1)
real(r8)::ice_imped_col(1),h2osfc(1),drainage(1),xsi(1),xs1(1),xs(1)
real(r8)::vol_ice,dzsum,icefracsum,dtime,e_ice,baseflow_scalar,power,yield_min
real(r8)::drainage_tot,drainage_layer,s_y,available_h2osoi_liq
zi(1,:)=[0._r8,.05_r8,.2_r8,.5_r8,1._r8]
dz(1,:)=zi(1,1:4)-zi(1,0:3)
watsat=.45_r8
sucsat=120._r8
bsw=4._r8
e_ice=6._r8
power=2._r8
yield_min=.02_r8
dtime=1800._r8
'''
    def real(x):return f'{float(x):.17e}_r8'
    for case_index,case in enumerate(cases):
        program+=f'zwt={real(case["depth"])}\nbaseflow_scalar={real(case["scalar"])}\nslope={real(case["slope"])}\nnbedrock={case["bedrock"]}\n'
        for key,name in [('liquid','h2osoi_liq'),('ice','h2osoi_ice')]:
            program+=f'{name}(1,:)=[{",".join(map(real,case[key]))}]\n'
        program+='eff_porosity=max(0._r8,watsat-h2osoi_ice/(denice*dz))\nh2osfc=0._r8\nqflx_latflow_in=0._r8\nqflx_rsub_sat=0._r8\nqflx_snwcp_liq=0._r8\nfrost_table=1._r8\n'
        program+=expressions.replace('searchforwater',f'searchforwater_{case_index}')+"\nwrite(*,'(13(ES26.17E3,1X))')h2osoi_liq(1,:),h2osoi_ice(1,:),zwt(1),qflx_drain(1),h2osfc(1),qflx_ice_runoff_xs(1),qflx_latflow_out(1)\n"
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-lateral-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(text.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),
        cases=[dict(inputs=c,output=[x if math.isfinite(x) else str(x) for x in r]) for c,r in zip(cases,rows,strict=True)])
    path=ROOT/'gpu_ctsm/fixtures/lateral_drainage_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
