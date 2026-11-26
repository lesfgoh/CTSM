"""Compile the unmodified environmental phenology control flow with test state."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
FILES=[ROOT/'src/fates/biogeochem/EDPhysiologyMod.F90',ROOT/'src/fates/main/EDTypesMod.F90',
    ROOT/'src/fates/main/FatesConstantsMod.F90',ROOT/'src/fates/main/EDParamsMod.F90']


def main():
    source,types,constants,_=[p.read_text() for p in FILES]
    start=source.index('  subroutine phenology(')
    a=source.index('    integer  :: model_day_int',start)
    decl=source[a:source.index('    ! This is the elapsed number',a)]
    a=source.index('    model_day_int = currentSite%phen_model_date',start)
    body=source[a:source.index('    call phenology_leafonoff(currentSite)',a)]
    body=body.replace('currentSite%','site%')
    body=re.sub(r'(?mi)^.*if\s*\(\s*debug\s*\).*\n','',body)
    names=['ievergreen','ihard_season_decid','ihard_stress_decid','isemi_stress_decid',
        'phen_cstat_nevercold','phen_cstat_iscold','phen_cstat_notcold',
        'phen_dstat_timeoff','phen_dstat_moistoff','phen_dstat_moiston','phen_dstat_timeon','phen_dstat_pshed']
    enums='\n'.join('integer,parameter::'+name+'='+re.search(r'\b'+name+r'\s*=\s*(\d+)',types+'\n'+constants).group(1) for name in names)
    cases=[]
    def case(name,**changes):
        c=dict(name=name,date=200,doy=100,latitude=10.,temperature=[20.]*10,liquid=.3,suction=-1000.,
            chilling=2,gdd=20.,cold_status=2,cold_on=50,cold_off=100,cold_day_field=7,
            habit=1,drought_status=2,drought_on=50,drought_off=150,elongation=1.,
            dry=.15,wet=.4,minimum_off=30.,leaf_lifetime=[1.,0.,0.],
            a=10.,b=0.,c=-.01,chilling_temperature=10.,cold_temperature=5.,minimum_on=30.,cold_limit=2.)
        c.update(changes);cases.append(c)
    case('evergreen')
    case('cold_habit_warm',habit=2)
    case('cold_flush',habit=2,cold_status=1)
    case('cold_no_chilling',habit=2,cold_status=1,chilling=0)
    case('cold_chill_temperature_equal',habit=2,cold_status=1,chilling=0,temperature=[10.]*10)
    case('cold_chill_below',habit=2,cold_status=1,chilling=0,temperature=[9.999]*10)
    case('cold_gdd_equal',habit=2,cold_status=1,gdd=0.,temperature=[10.]*10)
    case('cold_off_period_equal',habit=2,cold_status=1,cold_off=170)
    case('cold_future_dates',habit=2,cold_status=1,cold_on=300,cold_off=300)
    case('cold_drop',habit=2,temperature=[-1.]*10)
    case('cold_memory_gate_day_ten',habit=2,date=10,cold_on=-100,temperature=[-1.]*10)
    case('cold_day_count_equal',habit=2,temperature=[-1.,-1.]+[20.]*8)
    case('cold_on_period_equal',habit=2,cold_on=170,temperature=[-1.]*10)
    case('cold_lifespan_off_counter',habit=2,cold_off=-201)
    case('cold_lifespan_equal',habit=2,cold_off=-200)
    case('cold_sequential_flush_then_nevercold',habit=2,cold_status=1,cold_off=-201)
    case('gdd_reset_north',habit=2,date=366,doy=1,cold_status=1,gdd=50.,chilling=0,cold_off=350)
    case('gdd_reset_south',habit=2,date=400,doy=181,latitude=-10.,cold_status=1,gdd=50.,chilling=0,cold_off=350)
    case('equator_uses_south',habit=2,date=400,doy=181,latitude=0.,cold_status=1,gdd=50.,chilling=0,cold_off=350)
    case('gdd_autumn_north',habit=2,date=400,doy=181,cold_status=1,gdd=50.,chilling=0,cold_off=350)
    case('gdd_autumn_south',habit=2,date=400,doy=180,latitude=-10.,cold_status=1,gdd=50.,chilling=0,cold_off=350)
    case('gdd_first_year_gate',habit=2,date=365,doy=200,cold_status=1,gdd=50.,chilling=0,cold_off=350)
    case('chilling_reset_north',doy=270,chilling=8,temperature=[9.]*10)
    case('chilling_reset_south',doy=120,latitude=-10.,chilling=8,temperature=[9.]*10)
    case('chilling_not_reset_wrong_hemisphere',doy=270,latitude=-10.,chilling=8,temperature=[9.]*10)
    case('gdd_exponential_threshold',habit=2,cold_status=1,gdd=1000.,chilling=12,a=-68.,b=638.)
    case('hard_dry',habit=3,liquid=.1)
    case('hard_on_minimum_equal',habit=3,liquid=.1,drought_on=100)
    case('hard_lifespan_precedes_dry',habit=3,liquid=.1,drought_on=-166)
    case('hard_timeoff_flush',habit=3,drought_status=0,drought_off=169,elongation=0.)
    case('hard_timeoff_equal_holds',habit=3,drought_status=0,drought_off=170,elongation=0.)
    case('hard_annual_wet',habit=3,drought_status=1,drought_on=-165,elongation=0.)
    case('hard_annual_dry_holds',habit=3,drought_status=1,drought_on=-165,elongation=0.,liquid=.1)
    case('hard_overdue_dry_flush',habit=3,drought_status=1,drought_on=-196,elongation=0.,liquid=.1)
    case('hard_wet_annual_priority',habit=3,drought_status=0,drought_on=-165,drought_off=100,elongation=0.)
    case('hard_spinup_day_ten',habit=3,date=10,drought_on=-200,liquid=.1)
    case('hard_spinup_day_eleven',habit=3,date=11,drought_on=-200,liquid=.1)
    case('hard_suction_dry',habit=3,dry=-10000.,suction=-20000.)
    case('hard_suction_wet',habit=3,dry=-10000.,suction=-5000.)
    case('hard_moisture_equal',habit=3,liquid=.15)
    case('hard_exact_moisture_equal',habit=3,liquid=.15,liquid_history=[.75,.75]+[0.]*8)
    case('hard_lifespan_equal',habit=3,leaf_lifetime=[.3,0.,0.],drought_on=90)
    case('hard_lifespan_above',habit=3,leaf_lifetime=[.3,0.,0.],drought_on=89)
    case('semi_partial',habit=4,elongation=.8,dry=.1,liquid=.25)
    case('semi_recovery_holds_status',habit=4,elongation=.2,drought_status=4,dry=.1,liquid=.25)
    case('semi_minimum_elongation_equal',habit=4,elongation=.2,dry=.1,liquid=.1)
    case('semi_exact_minimum_elongation',habit=4,elongation=.2,dry=.1,liquid=.1,liquid_history=[1.]+[0.]*9)
    case('semi_full_abscission',habit=4,elongation=.8,dry=.1,liquid=0.)
    case('semi_recent_flush_equal',habit=4,elongation=.8,drought_on=100,dry=.1,liquid=0.)
    case('semi_recent_flush_elapsed',habit=4,elongation=.8,drought_on=99,dry=.1,liquid=0.)
    case('semi_recent_abscission_equal',habit=4,elongation=0.,drought_status=1,drought_off=170,dry=.1,liquid=.3)
    case('semi_abscission_elapsed',habit=4,elongation=0.,drought_status=1,drought_off=169,dry=.1,liquid=.3)
    case('semi_forced_lifespan',habit=4,elongation=.8,dry=.1,liquid=.25,leaf_lifetime=[.1,0.,0.])
    case('semi_overdue_minimum_flush',habit=4,elongation=0.,drought_status=1,drought_on=-196,dry=.1,liquid=0.)
    case('semi_spinup',habit=4,date=10,drought_on=-140,elongation=.8,dry=.1,liquid=.25)
    case('semi_suction_partial',habit=4,elongation=.8,dry=-20000.,wet=-5000.,suction=-15000.)
    case('semi_nint_half_lifespan',habit=4,elongation=.8,dry=.1,liquid=.25,
        leaf_lifetime=[.5/365.,0.,0.],drought_on=199)
    case('semi_nint_below_half_lifespan',habit=4,elongation=.8,dry=.1,liquid=.25,
        leaf_lifetime=[float.fromhex('0x1.fffffffffffffp-2')/365.,0.,0.],drought_on=199)
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),numWaterMem=10,num_vegtemp_mem=10,numpft=1,ndays_per_year=365
integer,parameter::dleafon_drycheck=100,min_daysoff_dforcedflush=30,dd_offon_toler=30
real(r8),parameter::decid_leaf_long_max=1._r8,elongf_min=.05_r8
'''+enums+'''
type site_type
 integer::phen_model_date,nchilldays,ncolddays,cstatus,cleafondate,cleafoffdate,cndaysleafon,cndaysleafoff
 integer::dstatus(numpft),dleafondate(numpft),dleafoffdate(numpft),dndaysleafon(numpft),dndaysleafoff(numpft)
 real(r8)::lat,grow_deg_days,vegtemp_memory(10),liqvol_memory(10,numpft),smp_memory(10,numpft),elong_factor(numpft)
end type
type params_type
 integer::phen_leaf_habit(numpft)
 real(r8)::phen_drought_threshold(numpft),phen_moist_threshold(numpft),phen_doff_time(numpft),leaf_long(numpft,3)
end type
type(site_type)::site
type(params_type)::prt_params
integer::hlm_day_of_year,ncold_out,life_out
real(r8)::ED_val_phen_a,ED_val_phen_b,ED_val_phen_c,ED_val_phen_chiltemp,ED_val_phen_coldtemp
real(r8)::ED_val_phen_mindayson,ED_val_phen_ncolddayslim,gdd_out
'''
    real=lambda x:f'{float(x):.17e}_r8'
    for c in cases:
        ints=dict(phen_model_date=c['date'],nchilldays=c['chilling'],ncolddays=c['cold_day_field'],cstatus=c['cold_status'],
            cleafondate=c['cold_on'],cleafoffdate=c['cold_off'],cndaysleafon=999,cndaysleafoff=999,
            dstatus=c['drought_status'],dleafondate=c['drought_on'],dleafoffdate=c['drought_off'],dndaysleafon=999,dndaysleafoff=999)
        code+='\n'.join(f'site%{key}={value}' for key,value in ints.items())+'\n'
        values=dict(lat=c['latitude'],grow_deg_days=c['gdd'],liqvol_memory=c['liquid'],smp_memory=c['suction'],elong_factor=c['elongation'])
        code+='\n'.join(f'site%{key}={real(value)}' for key,value in values.items())+'\n'
        if 'liquid_history' in c:code+='site%liqvol_memory(:,1)=['+','.join(real(x) for x in c['liquid_history'])+']\n'
        code+='site%vegtemp_memory=['+','.join(real(x) for x in c['temperature'])+']\n'
        code+=f"hlm_day_of_year={c['doy']}\nprt_params%phen_leaf_habit={c['habit']}\n"
        code+=f"prt_params%phen_drought_threshold={real(c['dry'])}\nprt_params%phen_moist_threshold={real(c['wet'])}\nprt_params%phen_doff_time={real(c['minimum_off'])}\n"
        code+='prt_params%leaf_long(1,:)=['+','.join(real(x) for x in c['leaf_lifetime'])+']\n'
        for key,name in [('a','a'),('b','b'),('c','c'),('chilling_temperature','chiltemp'),('cold_temperature','coldtemp'),('minimum_on','mindayson'),('cold_limit','ncolddayslim')]:
            code+=f'ED_val_phen_{name}={real(c[key])}\n'
        code+='call source_phenology(site,gdd_out,ncold_out,life_out)\n'
        code+="write(*,'(18(ES26.17E3,1X))')real(site%phen_model_date,r8),site%grow_deg_days, &\n"
        code+='real(site%cstatus,r8),real(site%cleafondate,r8),real(site%cleafoffdate,r8), &\n'
        code+='real(site%nchilldays,r8),real(site%ncolddays,r8),real(site%cndaysleafon,r8),real(site%cndaysleafoff,r8), &\n'
        code+='real(site%dstatus,r8),real(site%dleafondate,r8),real(site%dleafoffdate,r8), &\n'
        code+='real(site%dndaysleafon,r8),real(site%dndaysleafoff,r8),site%elong_factor,gdd_out,real(ncold_out,r8),real(life_out,r8)\n'
    code+='''contains
subroutine source_phenology(site,gdd_out,ncold_out,life_out)
type(site_type),intent(inout)::site
real(r8),intent(out)::gdd_out
integer,intent(out)::ncold_out,life_out
'''+decl+body+'''gdd_out=gdd_threshold
ncold_out=ncolddays
life_out=ndays_pft_leaf_lifespan
end subroutine
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-site-phenology-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==len(cases) and all(len(row)==18 for row in rows)
    for c,row in zip(cases,rows):c['expected']=row
    output=ROOT/'gpu_ctsm/fixtures/site_phenology_reference.json'
    output.write_text(json.dumps(dict(scope='Complete extracted environmental phenology before cohort pool calls; supplied updated daily histories/state/parameters, one PFT per case; debug writes removed, no physical formulas replaced',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled site-phenology cases to {output}')


if __name__=='__main__':main()
