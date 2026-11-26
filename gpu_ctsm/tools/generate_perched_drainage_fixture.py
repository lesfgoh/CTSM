"""Compile the pinned non-hillslope perched drainage expressions."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'src/biogeophys/SoilHydrologyMod.F90'


def main():
    source = SOURCE.read_text()
    start = source.index('   subroutine PerchedLateralFlow(')
    section = source[start:source.index('   end subroutine PerchedLateralFlow', start)]
    locate = section[section.index('       ! locate frost table and perched water table'):
                     section.index('       ! compute drainage from perched saturated region')]
    rate = section[section.index('                ! Non-hillslope columns'):
                   section.index('             endif', section.index('                ! Non-hillslope columns'))]
    removal = section[section.index('       ! remove drainage from soil moisture storage'):
                      section.index('     end associate')]
    expressions = locate+"""
qflx_drain_perched_out=0._r8
c=1
if(frost_table(c)>zwt_perched(c))then
"""+rate+"""
endif
qflx_drain_perched=qflx_drain_perched_out
"""+removal
    # Replace only host object accesses with identical fixture scalars/arrays.
    for a, b in {'col%topo_slope':'topo_slope',
                 'params_inst%perched_baseflow_scalar':'baseflow_scalar',
                 'params_inst%aq_sp_yield_min':'yield_min'}.items():
        expressions = expressions.replace(a, b)
    program = """program fixture
implicit none
integer,parameter::r8=kind(1.d0),num_hydrologyc=1
integer::fc,c,k,i,filter_hydrologyc(1)=[1],nbedrock(1)=[4],k_frost(1),k_perch(1)
real(r8),parameter::rpi=acos(-1._r8)
real(r8)::zi(1,0:4),dz(1,4),hksat(1,4),watsat(1,4),sucsat(1,4),bsw(1,4)
real(r8)::frost_table(1),zwt_perched(1),topo_slope(1),h2osoi_liq(1,4)
real(r8)::baseflow_scalar,yield_min,dtime,q_perch_max,q_perch,wtsub,s_y
real(r8)::drainage_tot,drainage_layer,qflx_drain_perched(1),qflx_drain_perched_out(1)
zi(1,:)=[0._r8,.05_r8,.2_r8,.5_r8,1._r8]
dz(1,:)=zi(1,1:4)-zi(1,0:3)
hksat(1,:)=[.002_r8,.003_r8,.001_r8,.004_r8]
watsat=.45_r8
sucsat=120._r8
bsw=4._r8
yield_min=.02_r8
do i=1,6
h2osoi_liq(1,:)=[20._r8,60._r8,120._r8,0._r8]
frost_table=.5_r8
zwt_perched=.1_r8
topo_slope=15._r8
baseflow_scalar=1._r8
dtime=1800._r8
select case(i)
case(2)
baseflow_scalar=1000._r8
case(3)
topo_slope=0._r8
case(4)
zwt_perched=.5_r8
case(5)
zwt_perched=.2_r8
case(6)
zwt_perched=0._r8
end select
"""+expressions+"""
write(*,'(5(ES26.17E3,1X))')h2osoi_liq(1,:),qflx_drain_perched(1)
enddo
end program
"""
    with tempfile.TemporaryDirectory(prefix='ctsm-perched-') as directory:
        build = Path(directory)
        (build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',
                        'fixture.F90','-o','fixture'], cwd=build, check=True)
        rows = [[float(x) for x in line.split()] for line in
                subprocess.check_output([str(build/'fixture')], text=True).splitlines()]
    result = dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),
        cases=rows)
    path=ROOT/'gpu_ctsm/fixtures/perched_drainage_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(path)


if __name__ == '__main__':
    main()
