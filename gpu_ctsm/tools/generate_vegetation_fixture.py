"""Compile source allometry wrappers, carbon turnover/aging and phase-1 repair."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
FILES={k:ROOT/'src/fates'/p for k,p in dict(allometry='biogeochem/FatesAllometryMod.F90',
    turnover='parteh/PRTLossFluxesMod.F90',aging='parteh/PRTGenericMod.F90',allocation='parteh/PRTAllometricCarbonMod.F90').items()}

def routine(text,name):
    a=text.index('  subroutine '+name+'(');b=text.index('  end subroutine '+name,a)+len('  end subroutine '+name)
    return text[a:b]

def make_program(src,*,extra_modules='',extra_use='',extra_types='',extra_declarations='',extra_body='',extra_routines=''):
    allom=src['allometry']
    names=['h_allom','blmax_allom','bleaf','bfineroot','bstore_allom','bstore_blcushion',
        'd2h_obrien','d2h_poorter2006','d2h_2pwr','d2h_chave2014','d2h_martcano',
        'd2blmax_salda','d2blmax_2pwr','dh2blmax_2pwr','dh2blmax_3pwr','dh2blmax_3pwr_grass']
    blocks='\n'.join(routine(allom,n) for n in names)
    turn=src['turnover'];a=turn.index('      if ( prt_params%branch_long(ipft) > nearzero ) then');b=turn.index('      do i_var =',a)
    rates=turn[a:b]
    a=turn.index('            turnover_mass = (1.0_r8 - retrans_frac)')
    carbon=turn[a:turn.index('         end do',a)]
    for old,new in [('prt%variables(i_var)%val(i_pos)','mass'),('prt%variables(i_var)%turnover(i_pos)','litter'),
        ('prt%variables(i_var)%net_alloc(i_pos)','net_alloc'),('prt%variables(store_var_id)%net_alloc(i_store_pos)','stored_net'),
        ('prt%variables(store_var_id)%val(i_store_pos)','stored'),('base_turnover(organ_id)','rate')]:
        carbon=carbon.replace(old,new)
    carbon='\n'.join(['subroutine carbon_loss(mass,rate,litter)',
        'real(r8),intent(inout)::mass','real(r8),intent(in)::rate','real(r8),intent(out)::litter',
        'real(r8)::turnover_mass,retrans_mass,retrans_frac,net_alloc,stored_net,stored',
        'retrans_frac=0._r8;litter=0._r8;net_alloc=0._r8;stored_net=0._r8;stored=0._r8',carbon,'end subroutine'])
    age=src['aging'];a=age.index('          if(nleafage>1) then',age.index('   subroutine AgeLeaves('));b=age.index('          ! Update the diagnostic',a)
    aging=age[a:b].replace('leaf_m0(i_age)','leaf_m0(i_age)')
    alloc=src['allocation'];a=alloc.index('         if ( is_hydecid_dormant ) then',alloc.index('      case(1)'));b=alloc.index('      case (2)',a)
    allocation=alloc[a:b].replace('this%variables(fnrt_c_id)%turnover(icd)','root_loss').replace('sum(this%variables(leaf_c_id)%turnover(:))','leaf_loss')
    code='''module DamageMainMod
implicit none
contains
subroutine GetCrownReduction(index,reduction)
integer,intent(in)::index
real(kind(1.d0)),intent(out)::reduction
reduction=0.25d0
end subroutine
end module
program fixture
implicit none
integer,parameter::r8=kind(1.d0),i4=kind(1),ievergreen=1,nleafage=3
integer,parameter::leaf_organ=1,fnrt_organ=2,sapw_organ=3,struct_organ=4,store_organ=5,repro_organ=6,num_organ_types=6
real(r8),parameter::nearzero=1e-30_r8,un_initialized=-999._r8,years_per_day=1._r8/365._r8,days_per_sec=1._r8/86400._r8
character(len=*),parameter::sourcefile='fixture'
type params_type
integer::allom_hmode(1),allom_lmode(1),allom_fmode(1),allom_stmode(1),phen_leaf_habit(1)
real(r8)::allom_d2h1(1),allom_d2h2(1),allom_d2h3(1),allom_dbh_maxheight(1)
real(r8)::allom_d2bl1(1),allom_d2bl2(1),allom_d2bl3(1),wood_density(1),slatop(1),c2b(1),cushion(1)
real(r8)::branch_long(1),root_long(1),leaf_long(1,nleafage),leaf_long_ustory(1,nleafage),senleaf_long_fdrought(1),leaf_stor_priority(1)
end type
type(params_type)::prt_params
integer::i,j,ipft=1,icanlayer,aclass_sen_id,i_age,iexp_leaf=1
real(r8)::d,h,dh,bl,dbl,leaf_target,root_target,storage_target,deriv,canopy_trim=.6_r8,l2fr=1.2_r8
real(r8)::base_turnover(num_organ_types),leaf_long,old(num_organ_types),new(num_organ_types),loss(num_organ_types)
real(r8)::leaf_m(nleafage),leaf_m0(nleafage),leaf_age_flux_frac,period_sec=86400._r8
real(r8)::leaf_c(nleafage),fnrt_c,store_c,carbon_balance,leaf_loss,root_loss,leaf_c_demand,fnrt_c_demand,total_c_demand,allocation_factor,leaf_c_flux,fnrt_c_flux
real(r8)::store_c_flux,target_store_c,store_below_target,store_target_fraction
logical::is_drought,is_hydecid_dormant,is_deciduous
prt_params%allom_dbh_maxheight=30._r8
prt_params%allom_d2bl1=.1_r8;prt_params%allom_d2bl2=.8_r8;prt_params%allom_d2bl3=.2_r8
prt_params%wood_density=.6_r8;prt_params%slatop=.02_r8;prt_params%c2b=2._r8;prt_params%cushion=.5_r8
do i=1,5
prt_params%allom_hmode=i;prt_params%allom_lmode=i
prt_params%allom_d2h1=.64_r8;prt_params%allom_d2h2=.37_r8;prt_params%allom_d2h3=0._r8
select case(i)
case(2)
prt_params%allom_d2h1=40._r8;prt_params%allom_d2h2=-.05_r8;prt_params%allom_d2h3=.7_r8
case(3)
prt_params%allom_d2h1=1.1_r8;prt_params%allom_d2h2=.6_r8
case(4)
prt_params%allom_d2h1=.8_r8;prt_params%allom_d2h2=.7_r8;prt_params%allom_d2h3=-.03_r8
case(5)
prt_params%allom_d2h1=40._r8;prt_params%allom_d2h2=.8_r8;prt_params%allom_d2h3=10._r8
end select
do j=1,3
d=10._r8;if(j==2)d=30._r8
if(j==3)d=40._r8
call h_allom(d,ipft,h,dh)
call blmax_allom(d,ipft,bl,dbl)
write(*,'(4(ES26.17E3,1X))')h,dh,bl,dbl
enddo
enddo
prt_params%allom_lmode=2;d=10._r8
do i=1,2
do j=1,2
prt_params%allom_fmode=i;prt_params%allom_stmode=j
call bleaf(d,ipft,2,canopy_trim,.8_r8,leaf_target,deriv)
call bfineroot(d,ipft,canopy_trim,l2fr,.4_r8,root_target,deriv)
call bstore_allom(d,ipft,2,canopy_trim,storage_target,deriv)
write(*,'(3(ES26.17E3,1X))')leaf_target,root_target,storage_target
enddo
enddo
prt_params%branch_long=10._r8;prt_params%root_long=2._r8
prt_params%leaf_long(1,:)=[.1_r8,.5_r8,2._r8];prt_params%leaf_long_ustory(1,:)=[.2_r8,1._r8,4._r8]
prt_params%senleaf_long_fdrought=.5_r8
old=[3._r8,2._r8,5._r8,10._r8,1._r8,.4_r8]
do i=1,4
icanlayer=1;if(i==2)icanlayer=2
is_drought=(i==3);prt_params%phen_leaf_habit=ievergreen
if(i==4)prt_params%phen_leaf_habit=2
'''+rates+'''
new=old
do j=1,num_organ_types
call carbon_loss(new(j),base_turnover(j),loss(j))
enddo
write(*,'(6(ES26.17E3,1X))')loss
leaf_m0=[1._r8,2._r8,3._r8];leaf_m=leaf_m0
'''+aging+'''
write(*,'(3(ES26.17E3,1X))')leaf_m
enddo
prt_params%leaf_stor_priority=1._r8
do i=1,8
leaf_c=[.1_r8,.2_r8,.3_r8];fnrt_c=.4_r8;store_c=.2_r8;carbon_balance=.1_r8
leaf_loss=.1_r8;root_loss=.05_r8;target_store_c=1._r8
is_hydecid_dormant=(i==4);is_deciduous=(i==3.or.i==4)
if(i==2)then
store_c=.05_r8;carbon_balance=0._r8
endif
if(i==4)carbon_balance=.3_r8
if(i==7)store_c=.05_r8
if(i==8)then
target_store_c=0._r8;carbon_balance=-.01_r8
endif
if(i==5)then
carbon_balance=-1._r8
endif
if(i==6)then
leaf_loss=0._r8;root_loss=0._r8
endif
! Source target override precedes the phase switch.
if(is_hydecid_dormant)target_store_c=target_store_c+max(0._r8,carbon_balance)
'''+allocation+'''
write(*,'(6(ES26.17E3,1X))')leaf_c(1),sum(leaf_c),fnrt_c,store_c,carbon_balance,total_c_demand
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
'''+carbon+'\n'+blocks+'\nend program\n'
    code=code.replace('program fixture\nimplicit none',extra_modules+'program fixture\n'+extra_use+'\nimplicit none')
    code=code.replace('type params_type\n','type params_type\n'+extra_types+'\n')
    code=code.replace('prt_params%allom_dbh_maxheight=30._r8\n',extra_declarations+'\nprt_params%allom_dbh_maxheight=30._r8\n',1)
    code=code.replace('contains\ninteger function fates_log()',extra_body+'\ncontains\ninteger function fates_log()')
    code=code.replace('\nend program\n','\n'+extra_routines+'\nend program\n')
    return code


def main():
    src={k:p.read_text() for k,p in FILES.items()}
    code=make_program(src)
    with tempfile.TemporaryDirectory(prefix='ctsm-vegetation-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(v) for v in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    metadata=dict(source_sha256={str(FILES[k].relative_to(ROOT)):hashlib.sha256(v.encode()).hexdigest() for k,v in src.items()},
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary_assumptions=dict(crown_reduction_for_class_2=.25,carbon_retranslocation=0.,years_per_day=1./365.))
    result=dict(metadata=metadata,allometry=rows[:15],targets=rows[15:19],turnover=rows[19:27:2],aging=rows[20:27:2],phase_one=rows[27:])
    path=ROOT/'gpu_ctsm/fixtures/vegetation_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)
if __name__=='__main__':main()
