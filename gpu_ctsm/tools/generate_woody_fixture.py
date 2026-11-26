"""Compile pinned woody wrappers and phase-two allocation, without rewriting formulas."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
from generate_vegetation_fixture import ROOT,FILES,make_program


def routine(source,name):
    start=re.search(r'^ *subroutine '+name+r'\(',source,re.M).start()
    end=re.search(r'^ *end subroutine '+name+r'\b',source[start:],re.M).end()+start
    return source[start:end]


def make_woody_program(src):
    names=['bagw_allom','bbgw_allom','bsap_allom','bdead_allom','bbgw_const',
        'bsap_ltarg_slatop','SapwoodAreaGrass','dh2bagw_salda','d2bagw_2pwr',
        'dh2bagw_chave2014','dh2bagw_3pwr','dh2bagw_3pwr_grass','ForceDBH']
    routines='\n'.join(routine(src['allometry'],n) for n in names)
    alloc=src['allocation'];start=alloc.index('      case (2)',alloc.index('select_phase:'))
    block=alloc[start+len('      case (2)'):alloc.index('      case (3)',start)]
    modules='''module FatesConstantsMod
implicit none
real(kind(1.d0)),parameter::calloc_abs_error=1.d-9
end module
module FatesParameterDerivedMod
implicit none
type derived_type
real(kind(1.d0))::branch_frac(1)=.3d0
end type
type(derived_type)::param_derived
end module
'''
    types='''integer::allom_amode(1),allom_smode(1),allom_cmode(1),woody(1)
real(r8)::allom_agb1(1),allom_agb2(1),allom_agb3(1),allom_agb4(1),allom_agb_frac(1)
real(r8)::allom_la_per_sa_int(1),allom_la_per_sa_slp(1)'''
    declarations='''real(r8),parameter::pi_const=acos(-1._r8),g_per_kg=1000._r8,kg_per_Megag=1000._r8,cm2_per_m2=10000._r8
real(r8)::ag,dag,bg,dbg,sap,dsap,struct,dstruct,area,elong
real(r8)::sapw_c,struct_c,target_leaf_c,target_fnrt_c,target_sapw_c,target_struct_c
real(r8)::leaf_below_target,fnrt_below_target,sapw_below_target,struct_below_target,total_below_target
real(r8)::sapw_c_flux,struct_c_flux
integer,parameter::itrue=1
integer::damage,k
real(r8)::actual,eleaf,corrected_height
character(len=128)::warn_msg'''
    body='''prt_params%allom_hmode=3;prt_params%allom_lmode=2
prt_params%allom_d2h1=1.1_r8;prt_params%allom_d2h2=.6_r8;prt_params%allom_d2h3=0._r8
prt_params%allom_agb1=.07_r8;prt_params%allom_agb2=.98_r8
prt_params%allom_agb3=.5_r8;prt_params%allom_agb4=.93_r8;prt_params%allom_agb_frac=.7_r8
prt_params%allom_cmode=1
d=10._r8
do k=1,21
 i=(k-1)/4+1;j=mod(k-1,4)+1
 if(k==21)then
 i=2;j=1
 endif
 prt_params%allom_amode=i;prt_params%allom_smode=1
 damage=1;elong=1._r8
 if(j==2)then
 damage=2;elong=.5_r8
 endif
 if(j>=3)prt_params%allom_smode=2
 if(j==4)elong=.5_r8
 prt_params%allom_la_per_sa_int=10._r8;prt_params%allom_la_per_sa_slp=.1_r8
 if(k==21)then
 prt_params%allom_la_per_sa_int=.0001_r8;prt_params%allom_la_per_sa_slp=0._r8
 endif
 call bagw_allom(d,ipft,damage,elong,ag,dag)
 call bbgw_allom(d,ipft,elong,bg,dbg)
 call bsap_allom(d,ipft,damage,canopy_trim,elong,area,sap,dsap)
 call bdead_allom(ag,bg,sap,ipft,struct,dag,dbg,dsap,dstruct)
 write(*,'(9(ES26.17E3,1X))')ag,dag,bg,dbg,sap,dsap,struct,dstruct,area
enddo
do i=1,8
 leaf_c=[.1_r8,.2_r8,.3_r8];fnrt_c=.4_r8;sapw_c=2._r8;struct_c=3._r8;store_c=.2_r8
 target_leaf_c=1.2_r8;target_fnrt_c=.8_r8;target_sapw_c=3._r8;target_struct_c=5._r8;target_store_c=1._r8
 select case(i)
 case(1)
 carbon_balance=0._r8
 case(2)
 carbon_balance=.05_r8
 case(3)
 carbon_balance=2._r8
 case(4)
 carbon_balance=10._r8
 case(5)
 carbon_balance=1._r8;leaf_c=1._r8;fnrt_c=1._r8;sapw_c=4._r8;struct_c=7._r8;store_c=2._r8
 case(6)
 carbon_balance=.5_r8;target_leaf_c=0._r8;target_fnrt_c=0._r8;target_sapw_c=0._r8;target_struct_c=0._r8
 target_store_c=target_store_c+carbon_balance
 case(7)
 carbon_balance=-.1_r8
 case(8)
 carbon_balance=1._r8
 end select
'''+block+'''
 write(*,'(7(ES26.17E3,1X))')leaf_c(1),sum(leaf_c),fnrt_c,sapw_c,struct_c,store_c,carbon_balance
enddo
'''
    body+='''
prt_params%allom_amode=3;prt_params%allom_smode=1
prt_params%allom_la_per_sa_int=10._r8;prt_params%allom_la_per_sa_slp=.1_r8
do k=1,8
 d=10._r8;damage=1;elong=1._r8;eleaf=1._r8;prt_params%woody=1;prt_params%allom_lmode=2
 if(k==3)then
 damage=2;elong=.5_r8
 endif
 if(k==4.or.k==5.or.k==6)prt_params%woody=0
 if(k==5)then
 eleaf=.8_r8;elong=.4_r8
 endif
 if(k==6)then
 d=40._r8;prt_params%allom_lmode=3
 endif
 if(k==8)elong=0._r8
 if(prt_params%woody(1)==1)then
 call bagw_allom(d,ipft,damage,elong,ag,dag)
 call bbgw_allom(d,ipft,elong,bg,dbg)
 call bsap_allom(d,ipft,damage,canopy_trim,elong,area,sap,dsap)
 call bdead_allom(ag,bg,sap,ipft,struct,dag,dbg,dsap,dstruct)
 actual=struct*1.5_r8
 if(k==2)actual=struct*100._r8
 if(k==7)actual=struct*.5_r8
 if(k==8)actual=1._r8
 call ForceDBH(ipft,damage,canopy_trim,eleaf,elong,d,corrected_height,bdead=actual)
 else
 call bleaf(d,ipft,damage,canopy_trim,eleaf,bl)
 actual=bl*1.5_r8
 call ForceDBH(ipft,damage,canopy_trim,eleaf,elong,d,corrected_height,bl=actual)
 endif
 write(*,'(3(ES26.17E3,1X))')d,corrected_height,actual
enddo
'''
    routines+='''
function I2S(i)result(s)
integer,intent(in)::i
character(len=32)::s
write(s,'(I0)')i
end function
subroutine FatesWarn(message,index)
character(len=*),intent(in)::message
integer,intent(in)::index
end subroutine
'''
    code=make_program(src,extra_modules=modules,extra_types=types,extra_declarations=declarations,
        extra_body=body,extra_routines=routines)
    return code


def main():
    src={k:p.read_text() for k,p in FILES.items()}
    code=make_woody_program(src)
    with tempfile.TemporaryDirectory(prefix='ctsm-woody-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[]
        for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines():
            if not line.strip():continue
            if 'dbh counter:' in line:continue
            rows.append([float(v) for v in line.split()])
    assert len(rows)==72
    metadata=dict(source_sha256={str(FILES[k].relative_to(ROOT)):hashlib.sha256(v.encode()).hexdigest() for k,v in src.items()},
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary_assumptions=dict(crown_reduction_for_class_2=.25,branch_fraction=.3,
            phase_two_negative_balance_case='precondition violation, retained for rejection check'))
    result=dict(metadata=metadata,woody=rows[35:56],phase_two=rows[56:64],diameter=rows[64:])
    path=ROOT/'gpu_ctsm/fixtures/woody_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)
if __name__=='__main__':main()
