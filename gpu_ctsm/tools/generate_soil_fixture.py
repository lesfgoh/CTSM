"""Compile local grid, CH, root, thermal-property and soil heat expressions.

Scientific source expressions are extracted unchanged into minimal wrappers.
The heat matrix/RHS are the original nonurban, snow-free CTSM blocks. Physical
surface capacity uses capr=.6 for the four-layer fixture; a second case uses the host's capr=.34 tuning.
No original model file is modified. Builds use a temporary directory.
"""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SOURCES={name:ROOT/path for name,path in dict(grid='src/main/initVerticalMod.F90',
 thermal='src/biogeophys/SoilTemperatureMod.F90',hydraulics='src/biogeophys/SoilWaterRetentionCurveClappHornberg1978Mod.F90',
 roots='src/fates/biogeochem/FatesAllometryMod.F90',
 surface='src/biogeophys/SurfaceHumidityMod.F90',stress='src/fates/biogeophys/EDBtranMod.F90').items()}


def main():
    def do_block(source,start):
        lines=source[start:].splitlines(keepends=True);depth=0;out=[]
        for line in lines:
            if re.match(r'\s*end\s*do\b',line,re.I):depth-=1
            elif re.match(r'\s*do\b',line,re.I):depth+=1
            out.append(line)
            if depth==0:return ''.join(out)
        raise ValueError('unclosed source loop')
    text={name:path.read_text() for name,path in SOURCES.items()}
    grid=text['grid'];thermal=text['thermal'];hydro=text['hydraulics']
    nodes=re.search(r'       do j = 1, nlevgrnd\n          zsoi\(j\) = scalez.*?       enddo',grid,re.S).group()
    start=grid.index('       dzsoi(1) =')
    thickness=grid[start:grid.index("    else if (calc_method == 'thickness-based')",start)]
    start=thermal.index('                  satw = (h2osoi_liq(c,j)/denh2o')
    conductivity=thermal[start:thermal.index('                  if (j > nbedrock(c))',start)]
    capacity=re.search(r'               cv\(c,j\) = csol\(c,j\).*?excess_ice\(c,j\)\*cpice',thermal,re.S).group()
    interface=re.search(r'                  tk\(c,j\) = thk\(c,j\)\*thk\(c,j\+1\).*?\n[^\n]+',thermal).group()
    root=re.search(r'  subroutine exponential_2p_root_profile\(.*?  end subroutine exponential_2p_root_profile',text['roots'],re.S).group()
    hk=re.search(r'    hk=imped\*hksat.*',hydro).group()
    dhk=re.search(r'       dhkds=\(2.*',hydro).group()
    suction=re.search(r'    smp = -sucsat.*',hydro).group()
    dpsi=re.search(r'       dsmpds=-bsw.*',hydro).group()
    start=thermal.index('  subroutine SetMatrix_Soil')
    start=thermal.index('      do j = 1,nlevgrnd',thermal.index('      ! non-urban columns',start))
    matrix=do_block(thermal,start)
    start=thermal.index('  subroutine SetRHSVec_Soil')
    start=thermal.index('      do j = 1,nlevgrnd',thermal.index('      ! non-urban and urban road column',start))
    rhs=do_block(thermal,start)
    start=thermal.index('                     fact(c,j) = dtime/cv(c,j) * dz(c,j)')
    factors=thermal[start:thermal.index('               end if',start)]
    surface=text['surface'];stress=text['stress']
    start=surface.index('               wx   = (h2osoi_liq(c,1)')
    kelvin=surface[start:surface.index('               ! modify qred',start)]
    kelvin+=re.search(r'               hr   = exp\(psit/roverg/t_soisno\(c,1\)\)',surface).group()+'\n'
    start=surface.index('            call QSat(t_soisno(c,1), forc_pbot(c)')
    humidity=surface[start:surface.index('            if (snl(c) < 0)',start)]
    start=stress.index('                      smp_node = max(smpsc(ft)')
    resistance=stress[start:stress.index('                      ! root water uptake',start)]
    # The extracted factor body starts after the first if; retain source branches.
    factors='                  if (j == col%snl(c)+1) then\n'+factors+'               end if\n'
    wrapper='''module fixture_mod
use shr_kind_mod, only:r8=>shr_kind_r8
use shr_const_mod, only: denh2o=>SHR_CONST_RHOFW,denice=>SHR_CONST_RHOICE, &
cpliq=>SHR_CONST_CPFW,cpice=>SHR_CONST_CPICE,tfrz=>SHR_CONST_TKFRZ
use QSatMod
use shr_const_mod, only:SHR_CONST_RWV,SHR_CONST_G
implicit none
integer::nlevgrnd=15
integer::c=1
integer,parameter::num_nolakec=1,nband=5,icol_road_imperv=9,icol_road_perv=10
integer::filter_nolakec(1)=[1]
real(r8),parameter::scalez=.025_r8,tkwat=.57_r8,tkice=2.29_r8,cnfac=.5_r8
real(r8)::zsoi(15),dzsoi(15),zisoi(0:15),capr,dtime=1800._r8
type column_type
integer::snl(1)=0,itype(1)=0,landunit(1)=1
end type
type land_type
logical::urbpoi(1)=.false.
end type
type(column_type)::col
type(land_type)::lun
contains
'''+root+'''
subroutine reference_grid()
integer::j
'''+nodes+'\n'+thickness+'''
end subroutine
subroutine reference_hydraulics(s,hk,smp,dhkds,dsmpds)
real(r8),intent(in)::s
real(r8),intent(out)::hk,smp,dhkds,dsmpds
real(r8)::imped=.7_r8,hksat=.002_r8,sucsat=120._r8,bsw=4._r8
'''+('\n'.join((hk,dhk,suction,dpsi)))+'''
end subroutine
subroutine reference_heat(tuning)
real(r8),intent(in)::tuning
integer::j,fc,l
real(r8)::z(1,4),zi(1,0:4),dz(1,4),h2osoi_liq(1,4),h2osoi_ice(1,4),excess_ice(1,4)
real(r8)::watsat(1,4),t_soisno(1,4),tkmg(1,4),tkdry(1,4),csol(1,4),cv(1,4),thk(1,4),tk(1,4)
real(r8)::satw,dke,fl,dksat,fact(1,4),fn(1,4),eflx_bot(1)=0._r8,dzm
real(r8)::dhsdT(1)=0._r8,bmatrix_soil(1,5,4),bmatrix_soil_snow(1,5,1),dzp
real(r8)::rt(1,4),hs_top_snow(1)=30._r8,hs_soil(1)=30._r8,frac_sno_fluxes(1)=0._r8
real(r8)::sabg_lyr_col(1,1)=0._r8,a(4),b(4),d(4),r(4),t(4),mult
nlevgrnd=4
zi(1,:)=[0._r8,.05_r8,.2_r8,.5_r8,1._r8]
do j=1,4
z(1,j)=.5_r8*(zi(1,j-1)+zi(1,j))
dz(1,j)=zi(1,j)-zi(1,j-1)
enddo
h2osoi_liq(1,:)=[12._r8,42._r8,84._r8,140._r8]
h2osoi_ice=0._r8
excess_ice=0._r8
watsat=.45_r8
t_soisno(1,:)=[300._r8,299._r8,298._r8,298._r8]
tkmg=2._r8
tkdry=.25_r8
csol=2.e6_r8
capr=tuning
do j=1,4
'''+conductivity+'\n'+capacity+'''
enddo
do j=1,3
'''+interface+'''
enddo
tk(1,4)=0._r8
do j=1,4
'''+factors+'''
enddo
bmatrix_soil=0._r8
bmatrix_soil_snow=0._r8
'''+matrix+rhs+'''
a=bmatrix_soil(1,4,:)
b=bmatrix_soil(1,3,:)
d=bmatrix_soil(1,2,:)
r=rt(1,:)
do j=2,4
mult=a(j)/b(j-1)
b(j)=b(j)-mult*d(j-1)
r(j)=r(j)-mult*r(j-1)
enddo
t(4)=r(4)/b(4)
do j=3,1,-1
t(j)=(r(j)-d(j)*t(j+1))/b(j)
enddo
write(*,'(4(ES26.17E3,1X))')cv(1,:)
write(*,'(4(ES26.17E3,1X))')thk(1,:)
write(*,'(3(ES26.17E3,1X))')(tk(1,j)/(z(1,j+1)-z(1,j)),j=1,3)
write(*,'(4(ES26.17E3,1X))')t
end subroutine

subroutine water_residual(w,f,q)
real(r8),intent(in)::w(4)
real(r8),intent(out)::f(4),q(5)
real(r8)::theta(4),psi(4),s,k,dz(4),z(4),old(4),sink(4)
integer::i
dz=[.05_r8,.15_r8,.3_r8,.5_r8]
z=[.025_r8,.125_r8,.35_r8,.75_r8]
old=[12._r8,42._r8,84._r8,140._r8]
sink=[.00001_r8,.000006_r8,.000003_r8,.000001_r8]
theta=w/(1000._r8*dz)
psi=max(-1e8_r8,-120._r8*max(.01_r8,min(1._r8,theta/.45_r8))**(-4._r8))
q(1)=.00009_r8
do i=1,3
s=min(1._r8,max(0._r8,(theta(i)+theta(i+1))/.9_r8))
k=.002_r8*s**11
q(i+1)=k*(1._r8-(psi(i+1)-psi(i))/(1000._r8*(z(i+1)-z(i))))
enddo
q(5)=.002_r8*min(1._r8,max(0._r8,theta(4)/.45_r8))**11
f=w-old-1800._r8*(q(1:4)-q(2:5)-sink)
end subroutine
subroutine water_reference()
real(r8)::w(4),p(4),m(4),fp(4),fm(4),f(4),q(5),matrix(4,4),rhs(4),delta(4),factor
integer::iteration,i,j,k
w=[12._r8,42._r8,84._r8,140._r8]
call water_residual(w,f,q)
write(*,'(5(ES26.17E3,1X))')q
do iteration=1,40
call water_residual(w,f,q)
if(maxval(abs(f))<1e-11_r8)exit
do j=1,4
p=w
m=w
p(j)=p(j)+1e-5_r8
m(j)=m(j)-1e-5_r8
call water_residual(p,fp,q)
call water_residual(m,fm,q)
matrix(:,j)=(fp-fm)/2e-5_r8
enddo
rhs=-f
do i=1,3
do j=i+1,4
factor=matrix(j,i)/matrix(i,i)
matrix(j,:)=matrix(j,:)-factor*matrix(i,:)
rhs(j)=rhs(j)-factor*rhs(i)
enddo
enddo
delta=0._r8
do i=4,1,-1
delta(i)=(rhs(i)-sum(matrix(i,:)*delta))/matrix(i,i)
enddo
w=w+delta
enddo
call water_residual(w,f,q)
write(*,'(4(ES26.17E3,1X))')w
write(*,'(5(ES26.17E3,1X))')q
end subroutine

subroutine humidity_reference()
integer,parameter::c=1
integer::i
real(r8)::h2osoi_liq(1,1),h2osoi_ice(1,1),dz(1,1),watsat(1,1),sucsat(1,1),bsw(1,1),t_soisno(1,1),smpmin(1)
real(r8)::wx,fac,psit,hr,roverg,qsatg,qsatgdT_soil,forc_pbot(1),forc_q(1),qg_soil(1),initial_q
h2osoi_liq=12._r8
h2osoi_ice=0._r8
dz=.05_r8
watsat=.45_r8
sucsat=120._r8
bsw=4._r8
t_soisno=300._r8
smpmin=-1e8_r8
roverg=SHR_CONST_RWV/SHR_CONST_G*1000._r8
forc_pbot=101325._r8
'''+kelvin+'''
call QSat(300._r8,101325._r8,initial_q)
do i=1,3
if(i==1)forc_q=.01_r8
if(i==2)forc_q=(hr+1._r8)*.5_r8*initial_q
if(i==3)forc_q=.03_r8
'''+humidity+'''
write(*,'(3(ES26.17E3,1X))')forc_q(1),qg_soil(1),hr
enddo
end subroutine
subroutine root_stress_reference()
type bc_type
real(r8)::eff_porosity_sl(4),watsat_sl(4),smp_sl(4)
end type
type site_type
real(r8)::rootfrac_scr(4)
end type
type(bc_type)::bc_in(1)
type(site_type)::sites(1)
integer,parameter::s=1,ft=1
integer::j
real(r8)::smpsc(1),smpso(1),smp_node,rresis,root_resis(1,4),edges(0:4),btran
edges=[0._r8,.05_r8,.2_r8,.5_r8,1._r8]
call exponential_2p_root_profile(sites(1)%rootfrac_scr,edges,7._r8,1._r8)
bc_in(1)%watsat_sl=.45_r8
bc_in(1)%eff_porosity_sl=[.45_r8,.36_r8,.225_r8,.45_r8]
bc_in(1)%smp_sl=[-100._r8,-1000._r8,-100000._r8,-200000._r8]
smpsc=-150000._r8
smpso=-500._r8
do j=1,4
'''+resistance+'''
enddo
btran=sum(root_resis)
root_resis=root_resis/btran
write(*,'(5(ES26.17E3,1X))')btran,root_resis(1,:)
end subroutine
end module
program fixtures
use fixture_mod
implicit none
integer::j
real(r8)::s,hk,smp,dk,dp,roots(4),edges(0:4)
call reference_grid()
write(*,'(15(ES26.17E3,1X))')zsoi
write(*,'(15(ES26.17E3,1X))')dzsoi
write(*,'(16(ES26.17E3,1X))')zisoi
do j=1,3
s=real(j,r8)*.3_r8
call reference_hydraulics(s,hk,smp,dk,dp)
write(*,'(4(ES26.17E3,1X))')hk,smp,dk,dp
enddo
edges=[0._r8,.05_r8,.2_r8,.5_r8,1._r8]
call exponential_2p_root_profile(roots,edges,7._r8,1._r8)
write(*,'(4(ES26.17E3,1X))')roots
call reference_heat(.6_r8)
call reference_heat(.34_r8)
call water_reference()
call humidity_reference()
call root_stress_reference()
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-soil-') as directory:
        build=Path(directory)
        files=[ROOT/'tools/mksurfdata_esmf/src/shr_kind_mod.F90',ROOT/'tools/mksurfdata_esmf/src/shr_const_mod.F90',ROOT/'src/biogeophys/QSatMod.F90']
        for path in files:(build/path.name).write_text(path.read_text())
        (build/'fixture.F90').write_text(wrapper)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',*[p.name for p in files],'fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    metadata=dict(source_sha256={name:hashlib.sha256(s.encode()).hexdigest() for name,s in text.items()},
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    payload=dict(metadata=metadata,grid=dict(centers=rows[0],thickness=rows[1],interfaces=rows[2]),
                 hydraulics=rows[3:6],roots=rows[6],
                 heat=[dict(capr=capr,capacity=rows[i],conductivity=rows[i+1],conductance=rows[i+2],temperature=rows[i+3])
                       for capr,i in [(.6,7),(.34,11)]],
                 water=dict(initial_flux=rows[15],liquid=rows[16],final_flux=rows[17],
                            reference="independent finite-difference Newton for the new Darcy discretization"),
                 surface=rows[18:21],root_stress=rows[21])
    path=ROOT/'gpu_ctsm/fixtures/soil_reference.json';path.write_text(json.dumps(payload,indent=2)+'\n');print(path)


if __name__=='__main__':main()
