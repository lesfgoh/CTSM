"""Compile original crown inverse, height functions and complete size2dbh."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/FatesAllometryMod.F90'


def main():
    source=SOURCE.read_text()
    names=['h_allom','d2h_obrien','d2h_poorter2006','d2h_2pwr','d2h_chave2014','d2h_martcano',
        'carea_allom','carea_2pwr','carea_3pwr','size2dbh']
    procedures=[]
    for name in names:
        a=source.index('subroutine '+name+'(')
        b=source.index('end subroutine '+name,a)+len('end subroutine '+name)
        procedure=source[a:b]
        if name=='h_allom':procedure=procedure.replace('    associate( dbh_maxh','    eval_calls=eval_calls+1\n    associate( dbh_maxh',1)
        procedures.append(procedure)
    code='''module native
implicit none
integer,parameter::r8=kind(1.d0),i4=kind(1)
real(r8),parameter::nearzero=1.e-30_r8,fates_unset_r8=-1.e36_r8
character(*),parameter::sourcefile='native_crown'
integer::eval_calls=0
real(r8)::damage_reduction
type parameters
integer::allom_hmode(1),allom_lmode(1)
real(r8)::allom_d2h1(1),allom_d2h2(1),allom_d2h3(1),allom_dbh_maxheight(1)
real(r8)::allom_d2bl2(1),allom_blca_expnt_diff(1),allom_d2ca_coefficient_min(1),allom_d2ca_coefficient_max(1)
end type
type(parameters)::prt_params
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
error stop 'native failure'
end subroutine
subroutine GetCrownReduction(damage,reduction)
integer::damage
real(r8)::reduction
reduction=damage_reduction
end subroutine
'''+ '\n'.join(procedures)+'''
end module
program fixture
use native
implicit none
integer::leaf_mode,height_mode,damage
real(r8)::target,guess,factor,number,p1,p2,p3,cap,dbh,area,original
read(*,*)leaf_mode,height_mode,target,guess,factor,number,p1,p2,p3,cap,damage,damage_reduction
prt_params%allom_hmode=height_mode;prt_params%allom_lmode=leaf_mode
prt_params%allom_d2h1=p1;prt_params%allom_d2h2=p2;prt_params%allom_d2h3=p3
prt_params%allom_dbh_maxheight=cap;prt_params%allom_d2bl2=1.8_r8;prt_params%allom_blca_expnt_diff=.2_r8
prt_params%allom_d2ca_coefficient_min=.2_r8;prt_params%allom_d2ca_coefficient_max=.4_r8
dbh=target;area=0._r8
call carea_allom(dbh,number,.3_r8,1,damage,area,inverse=.false.)
area=area*factor;original=area;dbh=guess;eval_calls=0
write(*,'(ES26.17E3)')original
call carea_allom(dbh,number,.3_r8,1,damage,area,inverse=.true.)
write(*,'(5(ES26.17E3,1X))')original,dbh,area,real(merge(1,0,dbh==fates_unset_r8),r8),real(eval_calls,r8)
end program
'''
    hp=[(.7,.5,1.),(40.,-.04,.7),(2.,.6,1.),(.8,.9,-.02),(40.,.8,30.)]
    cases=[]
    def add(leaf,height,target,guess=1.,factor=1.,damage=1):
        cases.append(dict(leaf_mode=leaf,height_mode=height,target=target,guess=guess,factor=factor,
            number=3.,parameters=list(hp[height-1]),cap=50.,damage=damage,reduction=0. if damage==1 else .25))
    for leaf in range(1,6):
        for target,factor in [(5.,1.),(50.,1.),(50.,1.1)]:add(leaf,3,target,factor=factor)
    for height in range(1,6):
        add(4,height,10.);add(4,height,20.,guess=.01)
    add(2,3,8.,damage=2);add(4,3,8.,damage=2)
    with tempfile.TemporaryDirectory(prefix='ctsm-crown-inverse-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        for case in cases:
            values=[case['leaf_mode'],case['height_mode'],case['target'],case['guess'],case['factor'],
                case['number'],*case['parameters'],case['cap'],case['damage'],case['reduction']]
            out=subprocess.run([str(build/'fixture')],input=' '.join(str(x) for x in values)+'\n',text=True,capture_output=True)
            case['area']=float(out.stdout.splitlines()[0])
            case['valid']=out.returncode==0
            if case['valid']:
                case['expected']=[float(x) for x in out.stdout.splitlines()[-1].split()]
                assert len(case['expected'])==5
            else:case['failure']=out.stdout.strip().splitlines()[-1] if out.stdout.strip() else 'native endrun'
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        damage_policy='explicit test boundary GetCrownReduction = input reduction')
    path=ROOT/'gpu_ctsm/fixtures/crown_inverse_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n')
    print(path);print('valid native cases:',sum(c['valid'] for c in cases),'/',len(cases))


if __name__=='__main__':main()
