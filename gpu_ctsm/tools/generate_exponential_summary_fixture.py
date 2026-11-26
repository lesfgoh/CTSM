"""Compile complete original EMA Init/Update/Fuse/Copy summary procedures."""
import hashlib,json,math,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/main/FatesRunningSummMod.F90'


def main():
    source=SOURCE.read_text();procedures=[]
    for name in ('InitRSumm','UpdateRSumm','FuseRSumm','CopyFromDonor'):
        a=source.index('  subroutine '+name+'(');end='  end subroutine '+name
        b=source.index(end,a)+len(end);procedures.append(source[a:b])
    code='''module native
use,intrinsic::ieee_arithmetic
implicit none
integer,parameter::r8=kind(1.d0),moving_ema_window=0,fixed_window=1
real(r8),parameter::nearzero=1.d-30,fates_huge=huge(1.d0)
real(r8)::nan
logical,parameter::debug=.true.
character(*),parameter::sourcefile='ema_summary'
type rsumm_def_type
real(r8)::mem_period,up_period
integer::n_mem,method=moving_ema_window
end type
type rsumm_type
type(rsumm_def_type),pointer::def_type
real(r8)::c_mean,l_mean,c_minimum,l_minimum,c_maximum,l_maximum
integer::c_index
contains
procedure::InitRSumm,UpdateRSumm,FuseRSumm,CopyFromDonor
end type
contains
integer function fates_log()
fates_log=6
end function
function errMsg(file,line)result(msg)
character(*)::file
integer::line
character(80)::msg
msg=file
end function
subroutine endrun(msg)
character(*)::msg
error stop 'native EMA failure'
end subroutine
'''+ '\n'.join(procedures)+'''
end module
program fixture
use native
implicit none
type(rsumm_def_type),target::def
class(rsumm_type),pointer::self,other
allocate(self,other)
nan=ieee_value(0._r8,ieee_quiet_nan)
def%mem_period=10800._r8;def%up_period=3600._r8;def%n_mem=3
'''
    def init(key,value,offset=None):
        args='def'
        if value is not None:args+=f',init_value={float(value)}_r8'
        if offset is not None:args+=f',init_offset={float(offset)}_r8'
        return f'call {key}%InitRSumm({args})\n'
    emit="write(*,'(7(ES26.17E3,1X))')self%c_mean,self%l_mean,self%c_minimum,self%l_minimum,self%c_maximum,self%l_maximum,real(self%c_index,r8)\n"
    sequences=[]
    for value,offset in ((None,None),(20.,None),(20.,0.),(20.,7200.),(20.,999999.)):
        case=dict(initial=value,offset=offset,values=[10.,30.,-5.,25.,50.]);sequences.append(case)
        code+=init('self',value,offset)+emit
        for v in case['values']:code+=f'call self%UpdateRSumm({v}_r8)\n'+emit
    fusions=[]
    for ri,di,w in [(a,b,.3) for a in range(4) for b in range(4)]+[(1,3,0.),(2,1,1.)]:
        c=dict(recipient_index=ri,donor_index=di,weight=w);fusions.append(c)
        code+=init('self',10. if ri else None,ri*3600. if ri else None)
        code+=init('other',100. if di else None,di*3600. if di else None)
        code+=f'call self%FuseRSumm(other,{w}_r8)\n'+emit
    copies=[]
    for ri,di in ((0,0),(0,2),(3,0),(1,3)):
        c=dict(recipient_index=ri,donor_index=di);copies.append(c)
        code+=init('self',10. if ri else None,ri*3600. if ri else None)
        code+=init('other',100. if di else None,di*3600. if di else None)
        code+='call self%CopyFromDonor(other)\n'+emit
    code+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-ema-summary-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    cursor=0
    for case in sequences:
        count=1+len(case['values']);case['expected']=rows[cursor:cursor+count];cursor+=count
    for case in fusions+copies:case['expected']=rows[cursor];cursor+=1
    assert cursor==len(rows) and all(len(row)==7 for row in rows)
    def sanitize(value):
        if isinstance(value,float) and not math.isfinite(value):return None
        if isinstance(value,list):return [sanitize(x) for x in value]
        if isinstance(value,dict):return {k:sanitize(v) for k,v in value.items()}
        return value
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),
        period=10800.,update_period=3600.,sequences=sequences,fusions=fusions,copies=copies)
    path=ROOT/'gpu_ctsm/fixtures/exponential_summary_reference.json'
    path.write_text(json.dumps(sanitize(result),indent=2,allow_nan=False)+'\n');print(path)


if __name__=='__main__':main()
