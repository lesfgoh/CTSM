"""Compile source root profiles and EDBtran nonhydraulic PFT loops."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
from generate_woody_fixture import routine,ROOT


def main():
    files=dict(allometry=ROOT/'src/fates/biogeochem/FatesAllometryMod.F90',btran=ROOT/'src/fates/biogeophys/EDBtranMod.F90')
    src={k:p.read_text() for k,p in files.items()}
    routines='\n'.join(routine(src['allometry'],n) for n in ['set_root_fraction','jackson_beta_root_profile','exponential_1p_root_profile','exponential_2p_root_profile'])
    b=src['btran'];start=b.index('             do ft = 1,numpft',b.index('  subroutine btran_ed('))
    loop=b[start:b.index('             ! PFT-averaged',start)]
    start=b.index('             sum_pftgs = sum(pftgs(1:numpft))',start)
    aggregate=b[start:b.index('          endif if_bare',start)]
    replacements={'sites(s)%rootfrac_scr':'rootfrac','sites(s)%zi_soil':'zi',
        'bc_in(s)%max_rooting_depth_index_col':'nlevsoil','bc_in(s)%nlevsoil':'nlevsoil',
        'bc_in(s)%h2o_liqvol_sl':'liq','bc_in(s)%tempk_sl':'temp','bc_in(s)%smp_sl':'psi',
        'bc_in(s)%eff_porosity_sl':'eff','bc_in(s)%watsat_sl':'porosity',
        'cpatch%btran_ft':'btran','bc_out(s)%rootr_pasl(ifp,j)':'rootr(j)',
        'bc_out(s)%rootr_pasl(ifp,1:bc_in(s)%nlevsoil)':'rootr',
        'bc_out(s)%btran_pa(ifp)':'diagnostic'}
    # Longest substitutions first preserve array slices before replacing nlevsoil.
    for old in sorted(replacements,key=len,reverse=True):
        loop=loop.replace(old,replacements[old]);aggregate=aggregate.replace(old,replacements[old])
    a=b.index('  logical function check_layer_water(');z=b.index('  end function check_layer_water',a)+len('  end function check_layer_water')
    check=b[a:z]
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),numpft=3,maxpft=3,nlevsoil=4,ifalse=0,hlm_use_planthydro=0
real(r8),parameter::nearzero=1e-30_r8,tfrz=273.15_r8,soil_tfrz_thresh=-2._r8
logical,parameter::debug=.false.
character(len=*),parameter::sourcefile='fixture'
type parameters
real(r8)::fnrt_prof_mode(3),fnrt_prof_a(3),fnrt_prof_b(3)
end type
type(parameters)::prt_params
real(r8)::zi(0:4)=[0._r8,.05_r8,.2_r8,.5_r8,1._r8],profile(4),rootfrac(4)
real(r8)::btran(3),root_resis(3,4),psi(4),temp(4),liq(4),eff(4),porosity(4),pftgs(3),rootr(4),diagnostic
real(r8)::smpsc(3),smpso(3),smp_node,rresis,sum_pftgs,temprootr,g(4)
integer::i,j,k,ft,nmax,ids(4)=[1,2,2,3]
prt_params%fnrt_prof_mode=[1._r8,2._r8,3._r8]
prt_params%fnrt_prof_a=[.976_r8,3._r8,7._r8];prt_params%fnrt_prof_b=1._r8
do k=1,12
 ft=(k-1)/3+1;nmax=1
 if(mod(k-1,3)==1)nmax=2
 if(mod(k-1,3)==2)nmax=4
 if(k==10)then
 ft=2;nmax=4;prt_params%fnrt_prof_a(ft)=0._r8
 endif
 if(k==11)then
 ft=3;nmax=4;prt_params%fnrt_prof_a(ft)=0._r8
 endif
 if(k==12)then
 ft=3;nmax=8;prt_params%fnrt_prof_a=[.976_r8,3._r8,7._r8]
 endif
 call set_root_fraction(profile,ft,zi,nmax)
 write(*,'(4(ES26.17E3,1X))')profile
enddo
prt_params%fnrt_prof_a=[.976_r8,3._r8,7._r8]
do k=1,6
 psi=[-100._r8,-2000._r8,-15000._r8,-50000._r8]
 temp=[298._r8,270._r8,280._r8,285._r8];liq=[.2_r8,.2_r8,.1_r8,.05_r8]
 eff=[.45_r8,.4_r8,.3_r8,.45_r8];porosity=.45_r8
 smpsc=[-150000._r8,-80000._r8,-100000._r8];smpso=[-500._r8,-1000._r8,-500._r8]
 g=[2._r8,1._r8,3._r8,4._r8]
 if(k==2)g=0._r8
 if(k==3)temp=270._r8
 if(k==4)then
 smpsc(1)=-1000._r8;smpso(1)=-100._r8;psi=-2000._r8
 endif
 if(k==5)g=[2._r8,0._r8,0._r8,4._r8]
 if(k==6)then
 temp(1)=271.15_r8;liq(3)=0._r8
 endif
'''+loop+'''
pftgs=0._r8
do i=1,4
 pftgs(ids(i))=pftgs(ids(i))+g(i)
enddo
'''+aggregate+'''
write(*,'(23(ES26.17E3,1X))')btran,root_resis(1,:),root_resis(2,:),root_resis(3,:),rootr,diagnostic,pftgs
enddo
contains
integer function fates_log()
fates_log=6
end function
function errMsg(file,line)result(message)
character(len=*),intent(in)::file
integer,intent(in)::line
character(len=80)::message
message=file
end function
subroutine endrun(msg)
character(len=*),intent(in)::msg
error stop 1
end subroutine
'''+routines+'\n'+check+'\nend program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-roots-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        result=subprocess.run([str(build/'fixture')],capture_output=True,text=True)
        if result.returncode:print(result.stdout);print(result.stderr);result.check_returncode()
        rows=[[float(v) for v in line.split()] for line in result.stdout.splitlines() if line.strip()]
    assert len(rows)==18
    metadata=dict(source_sha256={str(files[k].relative_to(ROOT)):hashlib.sha256(v.encode()).hexdigest() for k,v in src.items()},
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary_assumptions=dict(nonhydraulic=True,freeze_threshold_K=271.15,cohort_pft_zero_based=[0,1,1,2]))
    path=ROOT/'gpu_ctsm/fixtures/root_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,profiles=rows[:12],btran=rows[12:]),indent=2)+'\n');print(path)
if __name__=='__main__':main()
