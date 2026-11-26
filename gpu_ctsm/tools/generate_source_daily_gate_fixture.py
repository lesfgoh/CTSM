"""Compile the original CTSM is_beg_curr_day predicate."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/utils/clm_time_manager.F90'


def main():
    source=SOURCE.read_text();statement=next(x.strip() for x in source.splitlines() if 'is_beg_curr_day = ( tod == dtime )' in x)
    cases=[(0,1800),(1800,1800),(3600,1800),(84600,1800),(900,900),(1800,900),(3600,3600)]
    program='program fixture\nimplicit none\ninteger::tod,dtime\nlogical::is_beg_curr_day\n'
    for tod,dt in cases:program+=f'tod={tod}\ndtime={dt}\n{statement}\nwrite(*,*)is_beg_curr_day\n'
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-daily-gate-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[x.strip()=='T' for x in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest()),
        cases=[dict(tod=tod,timestep=dt,due=value) for (tod,dt),value in zip(cases,rows,strict=True)])
    path=ROOT/'gpu_ctsm/fixtures/source_daily_gate_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
