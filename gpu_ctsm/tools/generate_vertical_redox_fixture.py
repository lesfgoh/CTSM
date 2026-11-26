"""Compile source redox-lag update, retaining sequential host history."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'


def main():
    source=SOURCE.read_text();a=source.index('            ! Update lagged saturation status of layer')
    body=source[a:source.index('         else ! saturated',a)]
    cases=[dict(name='finite_lag',initial=[1.,1.,1.],water_tables=[3,2,1,0,1,3],timesteps=[1800.]*6,timescale=86400.),
        dict(name='instantaneous',initial=[1.,1.,1.],water_tables=[3,2,1,0,1,3],timesteps=[1800.]*6,timescale=0.),
        dict(name='fast_relaxation',initial=[0.,.5,1.],water_tables=[2,0,3],timesteps=[1800.,3600.,1800.],timescale=1.),
        dict(name='cold_memory_retained',initial=[1.,1.,1.],water_tables=[3,3,3],timesteps=[1.,10.,100.],timescale=1e9)]
    real=lambda x:f'{float(x):.17e}_r8'
    code='''program reference
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=3,num_soilc=1
integer::c,j,fc,filter_soilc(1)=[1],jwt(1)
real(r8)::dtime,redoxlags_vertical,layer_sat_lag(1,3)
'''
    for c in cases:
        code+='layer_sat_lag(1,:)=['+','.join(real(x) for x in c['initial'])+']\nredoxlags_vertical='+real(c['timescale'])+'\n'
        for jwt,dt in zip(c['water_tables'],c['timesteps']):
            code+=f'jwt={jwt}\ndtime={real(dt)}\n'+body+'\nwrite(*,*) layer_sat_lag\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-ffree-line-length-none','-O0',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    cursor=0
    for c in cases:
        c['expected']=[[float(x) for x in row.split()] for row in rows[cursor:cursor+len(c['timesteps'])]];cursor+=len(c['timesteps'])
    assert cursor==len(rows)
    path=ROOT/'gpu_ctsm/fixtures/vertical_redox_reference.json'
    path.write_text(json.dumps(dict(scope='Extracted full driver vertical redox update; sequential memory across water-table changes',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(SOURCE.relative_to(ROOT)):hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled sequences to {path}')


if __name__=='__main__':main()
