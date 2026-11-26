"""Compile source soil/crop cold assignments for represented checkpoint fields."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'


def main():
    text=SOURCE.read_text();a=text.index('  subroutine InitCold(');b=text.index('       else if (lun%itype(l) == istdlak)',a)
    selected=['annavg_somhr','annavg_finrw','annsum_counter','tempavg_somhr','tempavg_finrw','layer_sat_lag',
        'conc_ch4_sat','conc_ch4_unsat','conc_o2_sat','conc_o2_unsat','conc_ch4_surface_layer_sat','conc_ch4_surface_layer_unsat',
        'conc_o2_surface_layer_sat','conc_o2_surface_layer_unsat','surface_layer_thickness_sat','surface_layer_thickness_unsat',
        'o2stress_sat','o2stress_unsat','o2_decomp_depth_sat','o2_decomp_depth_unsat','qflx_surf_lag','finundated','finundated_pre_snow','finundated_lag']
    names=[v+'_col' for v in selected];lines=[];arrays=set()
    for line in text[a:b].splitlines():
        match=re.match(r'\s*this%([a-z0-9_]+)\s*\((.*?)\)\s*=',line)
        if match and match[1] in names:
            lines.append(line)
            if ',' in match[2]:arrays.add(match[1])
    code='program ref\nimplicit none\ninteger,parameter::r8=kind(1.d0),nlevsoi=3\ninteger::c=1\nreal(r8),parameter::spval=1.e36_r8\ntype state_type\n'
    for name in names:code+='real(r8)::'+name+('(1,3)' if name in arrays else '(1)')+'\n'
    code+='end type\ntype(state_type)::this\n'+'\n'.join(lines)+'\n'
    for name in names:code+='write(*,*) this%'+name+'\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-O0',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==len(names)
    path=ROOT/'gpu_ctsm/fixtures/methane_cold_reference.json'
    path.write_text(json.dumps(dict(scope='Original selected InitCold soil/crop assignments, preserving override order; inactive landunit/file operations excluded',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        source_sha256={str(SOURCE.relative_to(ROOT)):hashlib.sha256(SOURCE.read_bytes()).hexdigest()},physical_layers=3,
        values={key:[float(x) for x in row.split()] for key,row in zip(selected,rows)}),indent=2)+'\n')
    print(f'Wrote {len(names)} compiled cold fields to {path}')


if __name__=='__main__':main()
