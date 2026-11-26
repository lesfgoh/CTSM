"""Compile complete native FATES height-to-diameter procedures."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/FatesAllometryMod.F90'


def main():
    source=SOURCE.read_text()
    names=['h2d_obrien','h2d_poorter2006','h2d_2pwr','h2d_chave2014','h2d_martcano']
    procedures=[]
    for name in names:
        a=source.index('  subroutine '+name+'(')
        b=source.index('  end subroutine '+name,a)+len('  end subroutine '+name)
        procedures.append(source[a:b])
    cases=[]
    params=[(.7,.5,1.),(40.,-.04,.7),(2.,.6,1.),(.8,.9,-.02),(40.,.8,30.)]
    for mode,p in enumerate(params,1):
        for height in (1.,10.,30.):cases.append(dict(mode=mode,height=height,p=list(p)))
    code='module native\ninteger,parameter::r8=kind(1.d0)\ncontains\n'+'\n'.join(procedures)+'''
end module
program fixture
use native
implicit none
integer::mode,ios
real(r8)::h,p1,p2,p3,d,slope
do
read(*,*,iostat=ios)mode,h,p1,p2,p3
if(ios/=0)exit
select case(mode)
case(1)
call h2d_obrien(h,p1,p2,d,slope)
case(2)
call h2d_poorter2006(h,p1,p2,p3,d,slope)
case(3)
call h2d_2pwr(h,p1,p2,d,slope)
case(4)
call h2d_chave2014(h,p1,p2,p3,d,slope)
case(5)
call h2d_martcano(h,p1,p2,p3,d,slope)
end select
write(*,'(2(ES26.17E3,1X))')d,slope
enddo
end program
'''
    inputs='\n'.join(' '.join(str(x) for x in [c['mode'],c['height'],*c['p']]) for c in cases)+'\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-inverse-height-') as directory:
        path=Path(directory);(path/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=path,check=True)
        rows=subprocess.check_output([str(path/'fixture')],input=inputs,text=True).splitlines()
    assert len(rows)==len(cases)
    for case,row in zip(cases,rows):case['expected']=[float(x) for x in row.split()]
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    output=ROOT/'gpu_ctsm/fixtures/inverse_height_reference.json';output.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(output)


if __name__=='__main__':main()
