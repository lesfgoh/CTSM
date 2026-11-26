"""Compile host unresolved-snow capacity and melt-priority expressions."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SoilTemperatureMod.F90'

def main():
    source=SOURCE.read_text()
    capacity='cv(c,1) = cv(c,1) + cpice*h2osno_no_layers(c)'
    assert capacity in source
    a=source.index('                     if (j == 1) then',source.index('! The rate of melting and freezing'))
    b=source.index('                     heatr = 0._r8',a)
    melt=source[a:b]
    program="""program fixture
implicit none
integer,parameter::r8=kind(1.d0)
real(r8),parameter::cpice=2117.27_r8,hfus=333700._r8
integer::c=1,j=1,i
real(r8)::cv(1,1),h2osno_no_layers(1),snow_depth(1),hm(1,1),xm(1,1)
real(r8)::qflx_snomelt(1),qflx_snow_drain(1),xmf(1),temp1,propor,heatr,dtime
dtime=1800._r8
do i=1,3
cv=200000._r8
h2osno_no_layers=1._r8
snow_depth=.005_r8
hm=0._r8
if(i==2)hm=10._r8
if(i==3)hm=400._r8
xm=hm*dtime/hfus
qflx_snomelt=0._r8
qflx_snow_drain=0._r8
xmf=0._r8
"""+capacity+"\n"+melt+"""
write(*,'(6(ES26.17E3,1X))')cv,h2osno_no_layers,snow_depth,qflx_snomelt,qflx_snow_drain,hm
enddo
end program
"""
    with tempfile.TemporaryDirectory(prefix='ctsm-unresolved-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),cases=rows)
    path=ROOT/'gpu_ctsm/fixtures/unresolved_snow_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)
if __name__=='__main__':main()
