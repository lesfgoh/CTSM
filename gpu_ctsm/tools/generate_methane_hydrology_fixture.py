"""Compile native methane get_jwt and TWS CalcFinundated paths."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'
STREAM=ROOT/'src/cpl/share_esmf/ch4FInundatedStreamType.F90'


def main():
    text=SOURCE.read_text();a=text.index('      ! The layer index of the first unsaturated layer',text.index('  subroutine get_jwt'))
    body=text[a:text.index('    end associate',a)]
    stream=STREAM.read_text();a=stream.index('             finundated(c) = this%fws_slope_gdc(g) * tws(g)')
    expression=stream[a:stream.index('\n',a)]+'\n'+next(line for line in stream.splitlines() if 'finundated(c) = min(' in line)+'\n'
    cases=[]
    def case(name,**kw):
        c=dict(name=name,temperature=[280.]*4,water_volume=[.1,.2,.5,.5],porosity=[.5]*4,saturation_threshold=.9)
        c.update(kw);cases.append(c)
    case('ordinary_crossing')
    case('all_saturated',water_volume=[.5]*4)
    case('all_unsaturated',water_volume=[.1]*4)
    case('equality_is_not_saturated',water_volume=[.45]*4)
    case('freezing_equality_is_permeable',temperature=[273.15]*4)
    case('shallowest_frozen_saturated_perch',temperature=[280.,260.,280.,260.],water_volume=[.1,.5,.5,.5])
    case('crossing_above_frozen_perch',temperature=[280.,280.,260.,280.],water_volume=[.1,.5,.5,.5])
    case('frozen_top_saturated',temperature=[260.,280.,280.,280.],water_volume=[.5]*4)
    case('frozen_dry_layer_does_not_perch',temperature=[280.,260.,280.,280.])
    case('deepest_of_multiple_crossings',water_volume=[.1,.5,.1,.5])
    case('threshold_equality_prevents_crossing',water_volume=[.1,.45,.5,.5])
    tws_cases=[dict(name=name,total_water_storage=tws,slope=a,intercept=b) for name,tws,a,b in [
        ('ordinary_tws',1000.,.0001,-.05),('lower_clamp',100.,.0001,-.05),('upper_clamp',20000.,.0001,-.05),
        ('zero_slope',1000.,0.,.2),('negative_slope',1000.,-.0001,.5)]]
    real=lambda v:f'{float(v):.17e}_r8'
    arr=lambda vs:'['+','.join(real(v) for v in vs)+']'
    code='''program ref
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=4,num_methc=1
real(r8),parameter::tfrz=273.15_r8
integer::c=1,g=1,j,fc,perch,jwt(1),filter_methc(1)=[1]
real(r8)::t_soisno(1,4),h2osoi_vol(1,4),watsat(1,4),f_sat
real(r8)::tws(1),finundated(1)
type stream_type
real(r8)::fws_slope_gdc(1),fws_intercept_gdc(1)
end type
type(stream_type)::this
'''
    for c in cases:
        for lhs,key in [('t_soisno(1,:)','temperature'),('h2osoi_vol(1,:)','water_volume'),('watsat(1,:)','porosity')]:code+=lhs+'='+arr(c[key])+'\n'
        code+='f_sat='+real(c['saturation_threshold'])+'\n'+body+'\nwrite(*,*) jwt,perch\n'
    for c in tws_cases:
        code+='tws='+real(c['total_water_storage'])+'\nthis%fws_slope_gdc='+real(c['slope'])+'\nthis%fws_intercept_gdc='+real(c['intercept'])+'\n'+expression+'\nwrite(*,*) finundated\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==len(cases)+len(tws_cases)
    for i,c in enumerate(cases):c['expected']=[int(x) for x in rows[i].split()]
    for i,c in enumerate(tws_cases):c['expected']=float(rows[len(cases)+i])
    path=ROOT/'gpu_ctsm/fixtures/methane_hydrology_reference.json'
    path.write_text(json.dumps(dict(scope='Native get_jwt loop and TWS diagnosis/clamping expressions, stream coefficients explicit',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,STREAM)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],water_table=cases,tws=tws_cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} water-table and {len(tws_cases)} TWS compiled cases to {path}')


if __name__=='__main__':main()
