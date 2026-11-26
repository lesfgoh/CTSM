"""Compile complete original FuseRSumm in fixed-window mode."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/main/FatesRunningSummMod.F90'


def main():
    source=SOURCE.read_text();a=source.index('  subroutine FuseRSumm(')
    b=source.index('  end subroutine FuseRSumm',a)+len('  end subroutine FuseRSumm')
    module='''module native
implicit none
integer,parameter::r8=kind(1.d0),fixed_window=1
character(*),parameter::sourcefile='summary_fusion'
type definition
integer::method=fixed_window
end type
type rsumm_type
type(definition),pointer::def_type
real(r8)::c_mean,l_mean,c_minimum,l_minimum,c_maximum,l_maximum
integer::c_index
contains
procedure::FuseRSumm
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
error stop 'native fixed-window clock mismatch'
end subroutine
'''+source[a:b]+'''\nend module
'''
    cases=[dict(recipient_index=a,donor_index=b,weight=w) for a,b,w in ((3,3,.4),(0,0,.4),(0,3,.4),(3,0,.4),(23,23,0.),(23,23,1.))]
    recipient=[10.,20.,30.,40.,50.,60.];donor=[101.,102.,103.,104.,105.,106.]
    with tempfile.TemporaryDirectory(prefix='ctsm-summary-fusion-') as directory:
        build=Path(directory);(build/'native.F90').write_text(module)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','-c','native.F90'],cwd=build,check=True)
        for case in cases:
            program='''program fixture
use native
implicit none
type(definition),target::def
type(rsumm_type)::self
class(rsumm_type),pointer::other
allocate(other);self%def_type=>def;other%def_type=>def
'''
            for key,values in (('self',recipient),('other',donor)):
                for field,value in zip(('c_mean','l_mean','c_minimum','l_minimum','c_maximum','l_maximum'),values):
                    program+=f'{key}%{field}={value}_r8\n'
            program+=f"self%c_index={case['recipient_index']}\nother%c_index={case['donor_index']}\ncall self%FuseRSumm(other,{case['weight']}_r8)\n"
            program+="write(*,'(7(ES26.17E3,1X))')self%c_mean,self%l_mean,self%c_minimum,self%l_minimum,self%c_maximum,self%l_maximum,real(self%c_index,r8)\nend program\n"
            (build/'test.F90').write_text(program)
            subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','test.F90','native.o','-o','test'],cwd=build,check=True)
            result=subprocess.run([str(build/'test')],text=True,capture_output=True)
            case['valid']=result.returncode==0
            assert case['valid']==(case['recipient_index']==case['donor_index'])
            if case['valid']:case['expected']=[float(x) for x in result.stdout.split()]
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    path=ROOT/'gpu_ctsm/fixtures/summary_fusion_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,recipient=recipient,donor=donor,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
