"""Compile the original ThetaBasedWaterTable assignments."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SoilHydrologyMod.F90'


def main():
    text=SOURCE.read_text();start=text.index('   subroutine ThetaBasedWaterTable(')
    section=text[start:text.index('   end subroutine ThetaBasedWaterTable',start)]
    statements=section[section.index('       ! calculate water table based'):section.index('     end associate')]
    cases=[dict(saturation=s,bedrock=b) for s,b in [([1.,1.,1.,1.],4),([.2,.7,.95,1.],4),
        ([.2,.3,.4,.5],4),([.8,.95,1.,1.],4),([.2,.7,.95,1.],3),([.2,.7,.95,1.],2),
        ([.2,.7,.95,1.],1),([.2,.9,1.,1.],4),([.2,.89999997,1.,1.],4)]]
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=4,num_hydrologyc=1
integer::c,fc,k,k_zwt,sat_flag,filter_hydrologyc(1)=[1],nbedrock(1)
real(r8),parameter::denh2o=1000._r8,denice=917._r8
real(r8)::zi(1,0:4),z(1,4),dz(1,4),h2osoi_liq(1,4),h2osoi_ice(1,4),h2osoi_vol(1,4),watsat(1,4),zwt(1)
real(r8)::sat_lev,s1,s2,m,b
zi(1,:)=[0._r8,.05_r8,.2_r8,.5_r8,1._r8]
dz(1,:)=zi(1,1:4)-zi(1,0:3)
z(1,:)=(zi(1,1:4)+zi(1,0:3))*.5_r8
watsat=.45_r8
h2osoi_ice=0._r8
'''
    for case in cases:
        values=','.join(f'{x:.17e}_r8' for x in case['saturation'])
        program+=f'nbedrock={case["bedrock"]}\nh2osoi_liq(1,:)=[{values}]*dz(1,:)*watsat(1,:)*denh2o\n'
        program+=statements+"\nwrite(*,'(ES26.17E3,1X,I4)')zwt(1),k_zwt\n"
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-theta-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(text.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),
        cases=[dict(inputs=c,output=r) for c,r in zip(cases,rows,strict=True)])
    path=ROOT/'gpu_ctsm/fixtures/theta_water_table_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
