"""Compile pinned cold phenology defaults and cumulative memory statements."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
FILES=[ROOT/'src/fates/main/FatesCumulativeMemoryMod.F90',ROOT/'src/fates/main/EDInitMod.F90',
    ROOT/'src/fates/biogeophys/EDBtranMod.F90',ROOT/'src/fates/main/EDParamsMod.F90']


def main():
    memory,init,btran,_=[p.read_text() for p in FILES]
    a=init.index('       GDD      = 30.0_r8')
    defaults=init[a:init.index('       do s = 1,nsites',a)]
    a=init.index('          sites(s)%nchilldays',a)
    cold=init[a:init.index('          sites(s)%NF ',a)].replace('sites(s)%','site%')
    a=memory.index('      temp_in_C = 0._r8',memory.index('   subroutine UpdateCumulativeThermal'))
    thermal=memory[a:memory.index('      return',a)]
    thermal=thermal.replace('cpatch => CurrentSite%oldest_patch','do ipatch=1,npatch').replace('do while( associated(cpatch) )','')
    thermal=thermal.replace('cpatch => cpatch%younger','').replace('cpatch%tveg24%GetMean()','patch_temp(ipatch)').replace('cpatch%total_canopy_area','patch_area(ipatch)')
    thermal=thermal.replace('CurrentSite%oldest_patch%tveg24%GetMean()','patch_temp(1)')
    thermal=re.sub(r'currentSite%','site%',thermal,flags=re.I)
    a=memory.index('      pft_memory_loop: do',memory.index('   subroutine UpdateMemoryMoisture'))
    moisture=memory[a:memory.index('      return',a)]
    moisture=re.sub(r'call set_root_fraction\(.*?\)', 'site%rootfrac_scr = roots(:,ipft)',moisture,flags=re.S)
    moisture=re.sub(r'currentSite%','site%',moisture,flags=re.I)
    moisture=moisture.replace('         end do root_loop','         end do root_loop\nroots_after(:,ipft)=site%rootfrac_scr')
    a=btran.index('  logical function check_layer_water(')
    check=btran[a:btran.index('  end function check_layer_water',a)+len('  end function check_layer_water')]
    cases=[]
    def case(name,**changes):
        c=dict(name=name,start_day=1,model_date=0,temperature=[280.,300.],area=[1.,3.],
            liquid=[.9,.1,.2,.3],soil_temperature=[300.,271.15,271.150001,270.],suction=[-10.,-100.,-300.,-900.],
            roots=[[.1,.2,.3,.4],[1.,0.,0.,0.]],root_index=4)
        c.update(changes);cases.append(c)
    case('weighted_canopy_frozen_and_root_fallback')
    case('bare_first_patch_temperature',area=[0.,0.])
    case('tiny_area_uses_first_patch',area=[1e-30,0.])
    case('above_area_threshold_is_weighted',area=[1e-30,1e-30])
    case('root_index_one_still_two_layers',root_index=1)
    case('root_index_three',root_index=3)
    case('root_index_clamps_to_soil',root_index=9)
    case('dry_layer_overrides_suction',liquid=[.9,0.,.2,.3],soil_temperature=[300.,300.,300.,300.])
    case('exact_temperature_threshold',soil_temperature=[300.,271.15,271.15,271.15])
    case('tiny_remaining_roots_preserved',roots=[[1.,1e-32,2e-32,0.],[1.,0.,0.,0.]])
    case('calendar_offset_and_existing_history',start_day=32,model_date=42,custom_history=True)
    case('last_day_calendar_offset',start_day=365)
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),numWaterMem=10,num_vegtemp_mem=10,numpft=2,nsoil=4,npatch=2
integer,parameter::phen_cstat_notcold=2,phen_dstat_moiston=2
real(r8),parameter::nearzero=1e-30_r8,tfrz=273.15_r8,soil_tfrz_thresh=-2._r8,smp_lwr_bound=-1000000._r8
type site_type
 integer::phen_model_date,nchilldays,ncolddays,cstatus,cleafondate,cleafoffdate,cndaysleafon,cndaysleafoff
 integer::dstatus(numpft),dleafondate(numpft),dleafoffdate(numpft),dndaysleafon(numpft),dndaysleafoff(numpft)
 real(r8)::grow_deg_days,vegtemp_memory(10),liqvol_memory(10,numpft),smp_memory(10,numpft),elong_factor(numpft)
 real(r8)::rootfrac_scr(nsoil),zi_soil(0:nsoil)
end type
type boundary_type
 real(r8)::h2o_liqvol_sl(nsoil),tempk_sl(nsoil),smp_sl(nsoil)
 integer::max_rooting_depth_index_col
end type
type(site_type)::site
type(boundary_type)::bc_in
integer::cleafon,cleafoff,cndleafon,cndleafoff,cstat,dstat,dleafoff,dleafon,dndleafon,dndleafoff,hlm_day_of_year
integer::ipft,i_wmem,j,nlevroot,ipatch,k
real(r8)::GDD,liqvolmem,smpmem,elong_factor,temp_in_C,temp_wgt,rootfrac_notop
real(r8)::patch_temp(npatch),patch_area(npatch),roots(nsoil,numpft),roots_after(nsoil,numpft)
'''
    real=lambda x:f'{float(x):.17e}_r8'
    array=lambda values:'['+','.join(real(x) for x in values)+']'
    for idx,c in enumerate(cases):
        code+=f"hlm_day_of_year={c['start_day']}\n"+defaults+cold
        code+="write(*,'(71(ES26.17E3,1X))') real(site%phen_model_date,r8),site%grow_deg_days, &\n"
        code+='real(site%cstatus,r8),real(site%cleafondate,r8),real(site%cleafoffdate,r8), &\n'
        code+='real(site%nchilldays,r8),real(site%ncolddays,r8),real(site%cndaysleafon,r8),real(site%cndaysleafoff,r8), &\n'
        code+='real(site%dstatus,r8),real(site%dleafondate,r8),real(site%dleafoffdate,r8), &\n'
        code+='real(site%dndaysleafon,r8),real(site%dndaysleafoff,r8),site%elong_factor, &\n'
        code+='site%vegtemp_memory,site%liqvol_memory,site%smp_memory\n'
        code+=f"site%phen_model_date={c['model_date']}\n"
        if c.get('custom_history'):
            code+='''do k=1,10
site%vegtemp_memory(k)=real(k-6,r8)
site%liqvol_memory(k,:)=real(k,r8)/20._r8
site%smp_memory(k,:)=-real(k,r8)*100._r8
enddo
'''
        for name,values in [('patch_temp',c['temperature']),('patch_area',c['area']),
                ('bc_in%h2o_liqvol_sl',c['liquid']),('bc_in%tempk_sl',c['soil_temperature']),('bc_in%smp_sl',c['suction'])]:
            code+=name+'='+array(values)+'\n'
        for i,row in enumerate(c['roots'],1):code+=f'roots(:,{i})='+array(row)+'\n'
        code+=f"bc_in%max_rooting_depth_index_col={c['root_index']}\n"
        code+='site%phen_model_date=site%phen_model_date+1\n'+thermal
        fragment=moisture
        for name in ('pft_memory_loop','root_loop'):fragment=fragment.replace(name,f'{name}_{idx}')
        code+=fragment
        code+="write(*,'(64(ES26.17E3,1X))')temp_in_C,site%liqvol_memory(1,:),site%smp_memory(1,:), &\n"
        code+='roots_after,real(site%phen_model_date,r8),site%vegtemp_memory,site%liqvol_memory,site%smp_memory\n'
    code+='contains\n'+check+'\nend program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-phenology-memory-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==2*len(cases)
    for i,c in enumerate(cases):
        assert len(rows[2*i])==71 and len(rows[2*i+1])==64
        c.update(expected_cold=rows[2*i],expected_memory=rows[2*i+1])
    output=ROOT/'gpu_ctsm/fixtures/phenology_memory_reference.json'
    output.write_text(json.dumps(dict(scope='Extracted non-restart phenology defaults, thermal shift/weighting and moisture shift/check_layer_water; supplied patch running means and root profiles, not compiled root allometry or environmental transition rules',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled cold/memory cases to {output}')


if __name__=='__main__':main()
