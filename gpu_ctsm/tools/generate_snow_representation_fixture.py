"""Compile ordinary-soil snow layer activation/collapse source blocks."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SnowHydrologyMod.F90'

def main():
    source=SOURCE.read_text()
    section=source[source.index('  subroutine BuildFilter_SnowpackInitialized'):source.index('  end subroutine BuildFilter_SnowpackInitialized')]
    a=section.index('       else\n')
    activate=section[a+len('       else\n'):section.index('       end if',a)]
    a=source.index('          if ((ltype(l) == istdlak .and. snow_depth(c) < dzmin(1) + lsadz )')
    collapse=source[a:source.index('             do wi',a)]
    ice='w%waterstate_inst%h2osno_no_layers_col(c) = zwice(wi,c)'
    liquid='w%waterstate_inst%h2osoi_liq_col(c,1) + zwliq(wi,c)'
    assert ice in source and liquid in source
    mass=ice.replace('w%waterstate_inst%h2osno_no_layers_col(c)','unresolved(c)')
    mass+='\nsoil_liquid(c,1) = '+liquid.replace('w%waterstate_inst%h2osoi_liq_col(c,1)','soil_liquid(c,1)')
    program="""program fixture
implicit none
integer,parameter::r8=kind(1.d0),istdlak=2
integer::i,c=1,l=1,wi=1,snl(1),ltype(1)=[1]
real(r8),parameter::lsadz=0._r8
real(r8)::frac_sno_fluxes(1),snow_depth(1),h2osno_total(1),dzmin(1)
real(r8)::zwice(1,1),zwliq(1,1),unresolved(1),soil_liquid(1,1)
logical::snowpack_initialized(1),collapsed
dzmin=.01_r8
do i=1,9
snl=0
h2osno_total=1._r8
frac_sno_fluxes=.5_r8
snow_depth=.019_r8
select case(i)
case(2)
snow_depth=.02_r8
case(3)
snow_depth=.021_r8
case(4)
snl=-1
case(5)
snl=-1
h2osno_total=.4_r8
frac_sno_fluxes=1._r8
snow_depth=.02_r8
case(6)
snl=-1
frac_sno_fluxes=1._r8
snow_depth=.02_r8
case(7)
snl=-1
h2osno_total=0._r8
frac_sno_fluxes=0._r8
snow_depth=0._r8
case(8)
frac_sno_fluxes=0._r8
snow_depth=.05_r8
case(9)
snl=-2
frac_sno_fluxes=1._r8
snow_depth=.02_r8
end select
"""+activate+"""
collapsed=.false.
if(snl(c)<0.and.snow_depth(c)>0._r8)then
"""+collapse+"""
collapsed=.true.
endif
endif
if(snl(c)<0.and.h2osno_total(c)<=0._r8)collapsed=.true.
write(*,'(2(I2,1X),ES26.17E3)')merge(1,0,snowpack_initialized(c)),merge(1,0,collapsed),frac_sno_fluxes(c)*snow_depth(c)
enddo
do i=1,3
zwice=1._r8
zwliq=0._r8
if(i==2)then
zwice=.8_r8
zwliq=.2_r8
endif
if(i==3)then
zwice=0._r8
zwliq=1._r8
endif
unresolved=0._r8
soil_liquid=10._r8
"""+mass+"""
write(*,'(2(ES26.17E3,1X))')unresolved,soil_liquid
enddo
end program
"""
    with tempfile.TemporaryDirectory(prefix='ctsm-snow-representation-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),
        decisions=rows[:9],collapse_water=rows[9:])
    path=ROOT/'gpu_ctsm/fixtures/snow_representation_reference.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)
if __name__=='__main__':main()
