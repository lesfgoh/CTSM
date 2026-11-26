"""Compile native FATES-column annual update across multiple sample sequences."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'


def main():
    text=SOURCE.read_text();a=text.index('      do fc = 1,num_methc',text.index('  subroutine ch4_annualupdate'))
    body=text[a:text.index('    end associate',a)]
    cases=[]
    def case(name,**kw):
        c=dict(name=name,elapsed=0.,temporary_respiration=0.,temporary_inundation=0.,respiration=1.e36,inundation=1.e36,
            timesteps=[86400.]*5,respirations=[1.,2.,3.,4.,5.],fractions=[.1,.2,.3,.4,.5],days_per_year=3.)
        c.update(kw);cases.append(c)
    case('rollover_skips_triggering_sample')
    case('zero_respiration_rollover',respirations=[0.]*5)
    case('overshoot_is_not_carried',timesteps=[100000.,100000.,100000.,100000.,100000.])
    case('preloaded_accumulators',elapsed=2.*86400.,temporary_respiration=.6,temporary_inundation=.12)
    case('two_years',timesteps=[86400.]*7,respirations=[1.,2.,3.,4.,5.,6.,7.],fractions=[.1,.2,.3,.4,.5,.6,.7])
    case('full_365_day_boundary',days_per_year=365.,elapsed=365.*86400.-1800.,timesteps=[1800.,1800.],
        respirations=[100.,2.],fractions=[.9,.2],temporary_respiration=.002,temporary_inundation=.0008)
    real=lambda v:f'{float(v):.17e}_r8'
    code='''program reference
implicit none
integer,parameter::r8=kind(1.d0),num_methc=1,num_methp=1
integer::fc,fp,c,p,filter_methc(1)=[1],filter_methp(1)=[1]
type patch_type
integer::column(1)=[1]
end type
type column_type
logical::is_fates(1)=[.true.]
end type
type(patch_type)::patch
type(column_type)::col
real(r8)::annsum_counter(1),tempavg_somhr(1),tempavg_finrw(1),annavg_somhr(1),annavg_finrw(1),somhr(1),finundated(1),dt,secsperyear
real(r8)::tempavg_agnpp(1)=0._r8,tempavg_bgnpp(1)=0._r8,annavg_agnpp(1)=1.e36_r8,annavg_bgnpp(1)=1.e36_r8,agnpp(1)=99._r8,bgnpp(1)=77._r8
'''
    for c in cases:
        for lhs,key in [('annsum_counter','elapsed'),('tempavg_somhr','temporary_respiration'),('tempavg_finrw','temporary_inundation'),('annavg_somhr','respiration'),('annavg_finrw','inundation')]:code+=lhs+'='+real(c[key])+'\n'
        code+='secsperyear='+real(c['days_per_year']*86400.)+'\n'
        for dt,hr,frac in zip(c['timesteps'],c['respirations'],c['fractions']):
            code+='dt='+real(dt)+'\nsomhr='+real(hr)+'\nfinundated='+real(frac)+'\n'+body+'\n'
            code+='write(*,*) annsum_counter,tempavg_somhr,tempavg_finrw,annavg_somhr,annavg_finrw\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    cursor=0
    for c in cases:
        count=len(c['timesteps']);c['expected']=[[float(x) for x in row.split()] for row in rows[cursor:cursor+count]];cursor+=count
    assert cursor==len(rows)
    path=ROOT/'gpu_ctsm/fixtures/methane_history_reference.json'
    path.write_text(json.dumps(dict(scope='Complete native annual-update body, FATES host patch loop inactive; short diagnostic years plus real 365-day boundary',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(SOURCE.relative_to(ROOT)):hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled annual sequences to {path}')


if __name__=='__main__':main()
