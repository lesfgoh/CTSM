"""Compile fixed-window FatesRunningSummMod initialization/update statements."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/main/FatesRunningSummMod.F90'


def main():
    source=SOURCE.read_text()
    a=source.index('       this%c_index = modulo(',source.index('  subroutine InitRSumm'))
    initialize=source[a:source.index('    case (moving_ema_window)',a)]
    a=source.index('       this%c_index = this%c_index + 1',source.index('    case (fixed_window)',source.index('  subroutine UpdateRSumm')))
    update=source[a:source.index('    end select',a)]
    cases=[]
    def case(name,up,values,offset=0.,period=86400.,initial=288.15):
        cases.append(dict(name=name,update_period=up,period=period,initial=initial,offset=offset,values=values))
    case('half_hour_two_windows',1800.,[295.+i%7 for i in range(48)]+[270.+.25*(i%9) for i in range(48)])
    case('hourly_initial_extrema_then_reset',3600.,[300.]*24+[302.]*24)
    case('half_hour_offset',1800.,[300.]*43+[305.]*5,offset=9000.)
    case('full_period_offset_modulo',1800.,[280.,281.],offset=86400.)
    case('quarter_hour_incomplete',900.,[300.,302.,299.])
    case('short_window',1800.,[10.,20.,30.,40.,5.,4.],period=7200.,initial=15.)
    case('one_sample_windows',86400.,[3.,-2.],initial=0.)
    case('constant_fifteen_celsius',1800.,[288.15]*96)
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0)
real(r8),parameter::fates_huge=huge(1000._r8)
type definition
 real(r8)::mem_period,up_period
 integer::n_mem
end type
type summary
 type(definition),pointer::def_type
 real(r8)::c_mean,l_mean,c_minimum,l_minimum,c_maximum,l_maximum
 integer::c_index
end type
type(definition),target::rsumm_def
type(summary)::this
real(r8)::init_value,init_offset,new_value,wgt
'''
    real=lambda x:f'{float(x):.17e}_r8'
    output="write(*,'(7(ES26.17E3,1X))')real(this%c_index,r8),this%c_mean,this%l_mean, &\nthis%c_minimum,this%l_minimum,this%c_maximum,this%l_maximum\n"
    for c in cases:
        code+=f"rsumm_def%mem_period={real(c['period'])}\nrsumm_def%up_period={real(c['update_period'])}\n"
        code+='rsumm_def%n_mem=nint(rsumm_def%mem_period/rsumm_def%up_period)\nthis%def_type=>rsumm_def\n'
        code+=f"init_value={real(c['initial'])}\ninit_offset={real(c['offset'])}\n"+initialize+output
        for value in c['values']:code+=f'new_value={real(value)}\n'+update+output
    code+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-running-summary-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    cursor=0
    for c in cases:
        count=len(c['values'])+1;c['expected']=rows[cursor:cursor+count];cursor+=count
    assert cursor==len(rows) and all(len(row)==7 for row in rows)
    output_path=ROOT/'gpu_ctsm/fixtures/running_summary_reference.json'
    output_path.write_text(json.dumps(dict(scope='Extracted fixed-window initialization/update; period/offset and all mean/extrema/index fields; no EMA or patch fusion',
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} running-summary sequences ({len(rows)} snapshots) to {output_path}')


if __name__=='__main__':main()
