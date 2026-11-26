"""Compile original complete treefall count/survivorship branch and cap blocks."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDPatchDynamicsMod.F90'
MORTALITY=ROOT/'src/fates/biogeochem/EDMortalityFunctionsMod.F90'


def statement(source,field):
    lines=source.splitlines();a=next(i for i,l in enumerate(lines) if l.strip().startswith(field+' ='));b=a
    while lines[b].rstrip().endswith('&'):b+=1
    return '\n'.join(lines[a:b+1])


def main():
    source=SOURCE.read_text();mort=MORTALITY.read_text()
    a=source.index('                                  in_canopy_if_falldtype: if(')
    b=source.index('                                  endif in_canopy_if_falldtype',a)+len('                                  endif in_canopy_if_falldtype')
    counts=source[a:b]
    sub=source[source.index('  subroutine mortality_litter_fluxes('):]
    a=sub.index('          if(currentCohort%canopy_layer == 1)then');b=sub.index('          ! Update water balance',a)
    deaths=sub[a:b]
    rates=source[source.index('    ! Calculate Disturbance Rates based'):]
    rates=rates[rates.index('             if ( .not. ExemptTreefallDist'): ]
    add=statement(rates,'currentPatch%disturbance_rates(dtype_ifall)')
    a=mort.index(' function ExemptTreefallDist(');b=mort.index(' end function ExemptTreefallDist',a)+len(' end function ExemptTreefallDist')
    exempt=mort[a:b]
    region=source[source.index('  subroutine disturbance_rates('):source.index('  end subroutine disturbance_rates')]
    a=region.index('       if ( (sum(currentPatch%disturbance_rates(:))');b=region.index('       currentPatch => currentPatch%younger',a)
    cap=region[a:b]
    program='''module PRTParametersMod
type params
integer::woody(1)
real(kind(1.d0))::allom_agb_frac(1)=[.7d0]
end type
type(params)::prt_params
end module
module native
use PRTParametersMod,only:prt_params
use,intrinsic::ieee_arithmetic
implicit none
integer,parameter::r8=kind(1.d0),itrue=1,ifalse=0,dtype_ifall=1,N_DIST_TYPES=4,n_landuse_cats=2
real(r8),parameter::g_per_kg=1000._r8,days_per_sec=1._r8/86400._r8,years_per_day=1._r8/365._r8,ha_per_m2=1.e-4_r8
real(r8)::nan,mortality_disturbance_fraction,hlm_freq_day,ED_val_understorey_death
type fates_cohort_type
real(r8)::n,dmort,c_area,cmort,hmort,bmort,frmort,smort,asmort,dgmort,lmort_direct,lmort_collateral,lmort_infra,l_degrad
integer::canopy_layer,pft=1,size_class=1
end type
type fates_patch_type
real(r8)::area,disturbance_rates(4),landuse_transition_rates(2)
end type
type ed_site_type
real(r8)::imort_rate(1,1)=0.,imort_carbonflux(1)=0.,imort_abg_flux(1,1)=0.
end type
contains
'''+exempt+'''
end module
program fixture
use native
implicit none
type(fates_cohort_type)::currentCohort,nc
type(fates_patch_type)::currentPatch
type(ed_site_type)::currentSite
real(r8)::n,rate,donation,patch_site_areadis,num_dead,old_area,new_area,total_c,sapw_c,struct_c,store_c,leaf_c,temptotal
real(r8)::tempsum,max_daily_disturbance_rate=.999_r8
integer::layer,woody,ios,i_dist,c,pft
nan=ieee_value(0._r8,ieee_quiet_nan)
leaf_c=.3_r8;store_c=.5_r8;sapw_c=.1_r8;struct_c=.4_r8;total_c=1.5_r8
pft=1
'''
    cases=[]
    def case(layer,woody,rate=.1,frac=.8,death=.3,n=10.,frequency=1./365.,donation=20.):
        cases.append(dict(layer=layer,woody=woody,rate=rate,fraction=frac,understory=death,number=n,frequency=frequency,donation=donation,area=100.,crown_area=2.))
    for layer in (1,2):
        for woody in (0,1):case(layer,woody)
    case(1,1,rate=2.)
    case(1,1,rate=365.)
    case(1,1,rate=730.)
    case(1,1,rate=730.,frac=1.)
    case(1,1,frac=0.)
    case(2,1,death=0.)
    case(2,1,death=1.)
    case(2,1,n=0.)
    for index,c in enumerate(cases):
        branch=counts.replace('in_canopy_if_falldtype','in_canopy_if_falldtype_'+str(index)).replace('woody_if_falldtype','woody_if_falldtype_'+str(index))
        program+=f'''currentCohort%n={c['number']}_r8;currentCohort%dmort={c['rate']}_r8
currentCohort%canopy_layer={c['layer']};prt_params%woody(1)={c['woody']}
currentCohort%cmort=0._r8;currentCohort%hmort=0._r8;currentCohort%bmort=0._r8;currentCohort%frmort=0._r8
currentCohort%smort=0._r8;currentCohort%asmort=0._r8;currentCohort%dgmort=0._r8
currentCohort%lmort_direct=0._r8;currentCohort%lmort_collateral=0._r8;currentCohort%lmort_infra=0._r8;currentCohort%l_degrad=0._r8
nc=currentCohort
currentCohort%c_area=2._r8;currentPatch%area=100._r8;currentPatch%disturbance_rates=0._r8
mortality_disturbance_fraction={c['fraction']}_r8;ED_val_understorey_death={c['understory']}_r8
hlm_freq_day={c['frequency']}_r8;patch_site_areadis={c['donation']}_r8
currentSite%imort_rate=0._r8;currentSite%imort_carbonflux=0._r8;currentSite%imort_abg_flux=0._r8
if(currentCohort%canopy_layer==1.and..not.ExemptTreefallDist(currentCohort))then
'''+add+'\nendif\n'+deaths+'\n'+branch+'''
write(*,'(7(ES26.17E3,1X))')currentCohort%n,nc%n,num_dead,currentSite%imort_rate,currentPatch%disturbance_rates(1), &
currentSite%imort_carbonflux,currentSite%imort_abg_flux
'''
    caps=[([.2,.3,.1,0.],[.1,0.]),([.8,.5,.2,.1],[.3,.4]),([.999,0.,0.,0.],[0.,0.])]
    for r,l in caps:
        program+='currentPatch%disturbance_rates=['+','.join(str(x)+'_r8' for x in r)+']\n'
        program+='currentPatch%landuse_transition_rates=['+','.join(str(x)+'_r8' for x in l)+']\n'+cap+'''
write(*,'(6(ES26.17E3,1X))')currentPatch%disturbance_rates,currentPatch%landuse_transition_rates
'''
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-treefall-counts-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    for c,row in zip(cases,rows):c['expected']=row
    for index,((r,l),row) in enumerate(zip(caps,rows[len(cases):])):caps[index]=dict(rates=r,landuse=l,expected=row)
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,MORTALITY)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    path=ROOT/'gpu_ctsm/fixtures/treefall_counts_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=cases,caps=caps),indent=2)+'\n');print(path)


if __name__=='__main__':main()
