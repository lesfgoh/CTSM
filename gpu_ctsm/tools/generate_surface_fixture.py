"""Compile extracted CTSM similarity profiles, initialization and feedback.

Data/type adapters replace bound-method calls with identical extracted free
functions. Scientific expressions remain unchanged. Temporary builds only.
"""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/FrictionVelocityMod.F90'
CANOPY=ROOT/'src/biogeophys/CanopyFluxesMod.F90'


def main():
    source=SOURCE.read_text();canopy=CANOPY.read_text()
    funcs='\n'.join(re.search(r'  real\(r8\) function '+name+r'\(.*?  end function '+name,source,re.S).group() for name in ['StabilityFunc1','StabilityFunc2'])
    init=re.search(r'  subroutine MoninObukIni \(.*?  end subroutine MoninObukIni',source,re.S).group()
    init=init.replace('use clm_varcon, only : grav','use shr_const_mod, only : grav => SHR_CONST_G')
    wind=source[source.index('         zeta(n) = zldis(n)/obu(n)'):source.index('         if (zeta(n) < 0._r8) then')]
    start=source.index('         zeta(n) = zldis(n)/obu(n)',source.index('         ! Temperature profile'))
    scalar=source[start:source.index('         ! Humidity profile',start)]
    wind=wind.replace('this%StabilityFunc1','StabilityFunc1')
    scalar=scalar.replace('this%StabilityFunc2','StabilityFunc2')
    start=canopy.index('            dth(p) = thm(p)-taf(p)',canopy.index('            ! Update vegetation/ground'))
    target=canopy[start:canopy.index('            if (obuold(p)*obu(p)',start)]
    arrays=set(re.findall(r'\b([A-Za-z]\w*)\((?:p|c)\)',target))
    arrays.update(['zldis','temp1','temp2','ustar','forc_th','forc_q','thm','taf','qaf','thv'])
    rough=canopy[canopy.index('            lt = min(elai(p)+esai(p), tlsai_crit)'):canopy.index("         case ('Meier2022')")]
    declarations='real(r8) :: '+','.join(sorted(a+'(1)' for a in arrays))+'\n'
    wrapper='''module surface_ref
use shr_kind_mod, only:r8=>shr_kind_r8
use shr_const_mod, only:vkc=>SHR_CONST_KARMAN,grav=>SHR_CONST_G,SHR_CONST_PI
implicit none
type frictionvel_type
real(r8)::zetamaxstable=.5_r8
end type
contains
'''+funcs+'\n'+init+'''
subroutine profiles(wind_in,zeta_in,us,heat,vapor)
real(r8),intent(in)::wind_in,zeta_in
real(r8),intent(out)::us,heat,vapor
integer,parameter::n=1
real(r8),parameter::zetam=1.574_r8,zetat=.465_r8
real(r8)::um(1),zeta(1),zldis(1),obu(1),z0m(1),z0h(1),z0q(1),ustar(1),temp1(1),temp2(1)
um=wind_in
obu=30._r8/zeta_in
z0m=1.5_r8
z0h=.7_r8
z0q=.4_r8
zldis=30._r8
'''+wind+'''
zldis=35._r8
'''+scalar+'''
zldis=40._r8
'''+scalar.replace('temp1','temp2').replace('z0h','z0q')+'''
us=ustar(1)
heat=temp1(1)
vapor=temp2(1)
end subroutine
subroutine feedback(ta,qa,tcan,qcan,us,h,q,zt,wind)
real(r8),intent(in)::ta,qa,tcan,qcan,us,h,q
real(r8),intent(out)::zt,wind
integer,parameter::p=1,c=1,above_canopy=1,below_canopy=2,iulog=6
real(r8),parameter::zetamax=.5_r8,zii=1000._r8,beta=1._r8
real(r8)::tstar,qstar,thvstar,wc,rah(1,2)=0._r8
'''+declarations+'''
thm=ta
forc_th=ta
forc_q=qa
taf=tcan
qaf=qcan
thv=ta*(1._r8+.61_r8*qa)
temp1=h
temp2=q
ustar=us
ur=3._r8
zldis=30._r8
'''+target+'''
zt=zeta(1)
wind=um(1)
end subroutine
subroutine blend(area,d,z)
real(r8),intent(in)::area
real(r8),intent(out)::d,z
integer,parameter::p=1,c=1
real(r8),parameter::tlsai_crit=2._r8,alpha_aero=1._r8
real(r8)::elai(1),esai(1),displa(1),z0mv(1),z0mg(1),lt,egvf
elai=area
esai=0._r8
displa=13._r8
z0mv=2._r8
z0mg=.01_r8
'''+rough+'''
d=displa(1)
z=z0mv(1)
end subroutine
end module
program fixture
use surface_ref
implicit none
type(frictionvel_type)::model
real(r8)::us,h,q,z,u,L,initial,zt,wind,difference
integer::i
real(r8),parameter::values(6)=[-10._r8,-1._r8,-.1_r8,.1_r8,.5_r8,2._r8]
do i=1,6
z=values(i)
call profiles(3._r8,z,us,h,q)
call feedback(298.15_r8,.012_r8,merge(300._r8,295._r8,z<0._r8), &
merge(.016_r8,.010_r8,z<0._r8),us,h,q,zt,wind)
write(*,'(5(ES26.17E3,1X))')us,h,q,zt,wind
enddo
do i=1,2
difference=merge(-2._r8,2._r8,i==1)
call MoninObukIni(model,3._r8,300._r8,difference,30._r8,1.5_r8,u,L)
write(*,'(2(ES26.17E3,1X))')u,L
enddo
do i=1,4
z=real(i-1,r8)*.6_r8
call blend(z,u,L)
write(*,'(2(ES26.17E3,1X))')u,L
enddo
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-surface-') as directory:
        build=Path(directory)
        files=[ROOT/'tools/mksurfdata_esmf/src/shr_kind_mod.F90',ROOT/'tools/mksurfdata_esmf/src/shr_const_mod.F90']
        for file in files:(build/file.name).write_text(file.read_text())
        (build/'fixture.F90').write_text(wrapper)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',*[p.name for p in files],'fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    path=ROOT/'gpu_ctsm/fixtures/surface_reference.json'
    path.write_text(json.dumps(dict(metadata=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),canopy_source_sha256=hashlib.sha256(canopy.encode()).hexdigest(),ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),profiles=[dict(zeta=z,expected=row) for z,row in zip([-10.,-1.,-.1,.1,.5,2.],rows[:6])],initialization=rows[6:8],roughness=rows[8:]),indent=2)+'\n')
    print(path)


if __name__=='__main__':main()
