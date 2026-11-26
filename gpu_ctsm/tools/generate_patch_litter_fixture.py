"""Compile complete original C12 FuseLitter procedure, all stocks and receipts."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/FatesLitterMod.F90'
FIELDS=[('ag_cwd',(4,)),('bg_cwd',(4,2)),('leaf_fines',(3,)),('root_fines',(3,2)),
    ('ag_cwd_in',(4,)),('bg_cwd_in',(4,2)),('leaf_fines_in',(3,)),('root_fines_in',(3,2)),
    ('ag_cwd_frag',(4,)),('bg_cwd_frag',(4,2)),('leaf_fines_frag',(3,)),('root_fines_frag',(3,2)),
    ('seed',(3,)),('seed_germ',(3,)),('seed_in_local',(3,)),('seed_in_extern',(3,)),
    ('seed_decay',(3,)),('seed_germ_decay',(3,)),('seed_germ_in',(3,))]


def main():
    source=SOURCE.read_text();a=source.index('  subroutine FuseLitter(')
    b=source.index('  end subroutine FuseLitter',a)+len('  end subroutine FuseLitter')
    declarations=[];assign=[];output=[];inputs=[[],[]]
    for k,(name,shape) in enumerate(FIELDS):
        n=shape[0]*(shape[1] if len(shape)==2 else 1)
        declarations.append('real(r8)::'+name+'('+','.join(map(str,shape))+')')
        for side in range(2):
            values=[(k*10+i+1)/100. if side==0 else ((30-k)*10-i)/70. for i in range(n)]
            if k==7:values=[-x for x in values]  # signed pending root input receipt
            inputs[side].extend(values)
            literal='['+','.join(str(x)+'_r8' for x in values)+']'
            expression=literal if len(shape)==1 else 'transpose(reshape('+literal+',['+str(shape[1])+','+str(shape[0])+']))'
            assign.append(('self' if side==0 else 'donor')+'%'+name+'='+expression)
        output.append('self%'+name if len(shape)==1 else 'reshape(transpose(self%'+name+'),['+str(n)+'])')
    areas=[(2.,3.),(.001,10000.),(1e8,1e-6),(1.,1.),(.7,.3)]
    program='''module native
implicit none
integer,parameter::r8=kind(1.d0),ncwd=4,ndcmpy=3
type litter_type
'''+ '\n'.join(declarations)+'''
contains
procedure::FuseLitter
end type
contains
'''+source[a:b]+'''
end module
program fixture
use native
implicit none
type(litter_type)::self,donor
integer::c
real(r8)::self_area(5)=[2._r8,.001_r8,1.e8_r8,1._r8,.7_r8]
real(r8)::donor_area(5)=[3._r8,10000._r8,1.e-6_r8,1._r8,.3_r8]
do c=1,5
'''+ '\n'.join(assign)+'''
call self%FuseLitter(self_area(c),donor_area(c),donor)
write(*,'(84(ES26.17E3,1X))')'''+ ', &\n'.join(output)+'''
enddo
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-patch-litter-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==5 and all(len(row)==84 for row in rows)
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    result=dict(metadata=metadata,fields=FIELDS,recipient=inputs[0],donor=inputs[1],
        cases=[dict(areas=list(area),expected=row) for area,row in zip(areas,rows)])
    path=ROOT/'gpu_ctsm/fixtures/patch_litter_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
