"""Compile extracted cohort phenology decisions and C12 pool operations."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
FILES=[ROOT/'src/fates/biogeochem/EDPhysiologyMod.F90',ROOT/'src/fates/parteh/PRTLossFluxesMod.F90',
    ROOT/'src/fates/main/EDTypesMod.F90',ROOT/'src/fates/main/FatesConstantsMod.F90']


def main():
    physiology,loss,types,constants=[p.read_text() for p in FILES]
    start=physiology.index('  subroutine phenology_leafonoff(')
    a=physiology.index('          is_time_block: select case',start)
    decision=physiology[a:physiology.index('          end select is_time_block',a)+len('          end select is_time_block')]
    a=physiology.index('          currentCohort%efleaf_coh =',start)
    elong=physiology[a:physiology.index('          ! Find the target biomass',a)]
    a=physiology.index('          flush_block: if',start)
    operations=physiology[a:physiology.index('          end if shed_block',a)+len('          end if shed_block')]
    replacements={'prt_params%phen_leaf_habit(ipft)':'habit','currentSite%cstatus':'cold_status',
        'currentSite%dstatus(ipft)':'drought_status','currentCohort%status_coh':'status',
        'currentCohort%dbh':'diameter','EDPftvarcon_inst%phen_cold_size_threshold(ipft)':'cold_size',
        'prt_params%woody(ipft)':'woody','currentSite%elong_factor(ipft)':'elongation',
        'currentCohort%efleaf_coh':'efleaf','currentCohort%effnrt_coh':'effnrt','currentCohort%efstem_coh':'efstem',
        'EDPftvarcon_inst%phenflush_fraction(ipft)':'flush_param'}
    for old,new in replacements.items():
        decision=decision.replace(old,new);elong=elong.replace(old,new);operations=operations.replace(old,new)
    operations=re.sub(r'call PRTPhenologyFlush\(currentCohort%prt,\s*ipft,\s*','call flush_source(prt,',operations)
    operations=re.sub(r'call PRTDeciduousTurnover\(currentCohort%prt,\s*ipft,\s*','call drop_source(prt,',operations)
    a=loss.index('                mass_transfer = prt%variables(i_store)%val',loss.index('  subroutine PRTPhenologyFlush'))
    flush=loss[a:loss.index('             end do',a)]
    a=loss.index('             turnover_mass =',loss.index('   subroutine DeciduousTurnoverSimpleRetranslocation'))
    drop=loss[a:loss.index('          end do',a)]
    names=['leaves_on','leaves_off','leaves_shedding','ievergreen','ihard_season_decid',
        'ihard_stress_decid','isemi_stress_decid','phen_cstat_nevercold','phen_cstat_iscold','phen_cstat_notcold',
        'phen_dstat_timeoff','phen_dstat_moistoff','phen_dstat_moiston','phen_dstat_timeon','phen_dstat_pshed']
    declarations=[]
    for name in names:
        value=re.search(r'\b'+name+r'\s*=\s*(\d+)',types+'\n'+constants).group(1)
        declarations.append(f'integer,parameter::{name}={value}')
    cases=[]
    def case(name,**changes):
        c=dict(name=name,habit=2,status=1,cold_status=2,drought_status=2,elongation=1.,
            woody=True,diameter=10.,cold_size=.5,root_drop=.5,stem_drop=.8,flush_param=1.,
            leaf=[1.,2.,3.],root=2.,sapwood=5.,structural=10.,storage=4.,targets=[8.,3.,7.,12.])
        c.update(changes);cases.append(c)
    case('cold_woody_flush_with_stem_deficits')
    case('cold_grass_flush',woody=False)
    case('no_storage_still_on',storage=0.)
    case('nearzero_storage_gate',storage=1e-30)
    case('zero_deficits_still_on',targets=[1.,1.,1.,1.])
    case('partial_flush_parameter',flush_param=.2)
    case('cold_full_drop',status=2,cold_status=1,elongation=0.,targets=[0.,1.,5.,10.])
    case('cold_nevercold_drop',status=2,cold_status=0,elongation=0.,targets=[0.,1.,5.,10.])
    case('cold_partial_drop',status=2,cold_status=1,elongation=.5,targets=[3.,1.5,5.,10.])
    case('cold_grass_at_size_holds',status=2,cold_status=1,woody=False,diameter=.5,elongation=0.,targets=[0.,0.,0.,0.])
    case('cold_grass_above_size_drops',status=2,cold_status=1,woody=False,diameter=.5001,elongation=0.,targets=[0.,0.,0.,0.])
    case('cold_already_off',status=1,cold_status=1,elongation=0.,targets=[0.,0.,0.,0.])
    case('cold_already_on',status=2)
    case('evergreen_holds',habit=1,status=2)
    case('evergreen_updates_elongation_only',habit=1,status=1,elongation=.6)
    case('drought_moist_flush',habit=3,drought_status=2,cold_status=-99)
    case('drought_time_flush',habit=3,drought_status=3)
    case('semi_flush_from_shedding',habit=4,status=3,drought_status=3,elongation=.8)
    case('drought_moist_drop',habit=3,status=2,drought_status=1,elongation=0.,targets=[0.,1.,5.,10.])
    case('drought_time_drop',habit=3,status=2,drought_status=0,elongation=0.,targets=[0.,1.,5.,10.])
    case('semi_partial_drop',habit=4,status=2,drought_status=4,elongation=.5,targets=[3.,1.5,5.,10.])
    case('semi_shedding_repeats_zero_loss',habit=4,status=3,drought_status=4,elongation=.5,
        leaf=[.5,1.,1.5],root=1.5,targets=[3.,1.5,5.,10.])
    case('grass_all_organs_drop',habit=3,status=2,drought_status=1,woody=False,elongation=0.,targets=[0.,.5,2.,3.])
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),itrue=1,ifalse=0,leaf_organ=1,fnrt_organ=2,sapw_organ=3,struct_organ=4
real(r8),parameter::nearzero=1e-30_r8,carbon_store_buffer=.10_r8
'''+ '\n'.join(declarations)+'''
type variable
 real(r8)::val(3),turnover(3),net_alloc(3)
end type
type prt_type
 type(variable)::variables(5)
end type
type(prt_type)::prt
integer::j,habit,status,cold_status,drought_status,woody
logical::is_flushing_time,is_shedding_time
real(r8)::diameter,cold_size,elongation,fnrt_drop_fraction,stem_drop_fraction,flush_param
real(r8)::efleaf,effnrt,efstem,leaf_c,fnrt_c,sapw_c,struct_c,store_c
real(r8)::target_leaf_c,target_fnrt_c,target_sapw_c,target_struct_c
real(r8)::leaf_deficit_c,fnrt_deficit_c,sapw_deficit_c,struct_deficit_c,total_deficit_c,store_c_transfer_frac
real(r8)::eff_leaf_drop_fraction,eff_fnrt_drop_fraction,eff_sapw_drop_fraction,eff_struct_drop_fraction
'''
    real=lambda x:f'{float(x):.17e}_r8'
    for index,c in enumerate(cases):
        for name in ('habit','status','cold_status','drought_status'):code+=f'{name}={c[name]}\n'
        code+=f"woody={int(c['woody'])}\n"
        values=dict(diameter=c['diameter'],cold_size=c['cold_size'],elongation=c['elongation'],
            fnrt_drop_fraction=c['root_drop'],stem_drop_fraction=c['stem_drop'],flush_param=c['flush_param'],
            leaf_c=sum(c['leaf']),fnrt_c=c['root'],sapw_c=c['sapwood'],struct_c=c['structural'],store_c=c['storage'])
        values.update(zip(('target_leaf_c','target_fnrt_c','target_sapw_c','target_struct_c'),c['targets']))
        code+='\n'.join(f'{key}={real(value)}' for key,value in values.items())+'\n'
        code+='''do j=1,5
prt%variables(j)%val=0._r8;prt%variables(j)%turnover=0._r8;prt%variables(j)%net_alloc=0._r8
enddo
leaf_deficit_c=0._r8;fnrt_deficit_c=0._r8;sapw_deficit_c=0._r8;struct_deficit_c=0._r8
store_c_transfer_frac=0._r8
eff_leaf_drop_fraction=0._r8;eff_fnrt_drop_fraction=0._r8;eff_sapw_drop_fraction=0._r8;eff_struct_drop_fraction=0._r8
'''
        code+='prt%variables(1)%val=['+','.join(real(x) for x in c['leaf'])+']\n'
        for i,key in enumerate(('root','sapwood','structural','storage'),2):code+=f'prt%variables({i})%val(1)={real(c[key])}\n'
        fragment=decision+'\n'+elong+'\n'+operations+'\n'
        # Repeated harness cases share a program unit; Fortran construct
        # names must be unique even though the source has one cohort loop.
        for name in ('is_time_block','flush_block','transf_block','shed_block'):
            fragment=fragment.replace(name,f'{name}_{index}')
        code+=fragment
        code+="write(*,'(36(ES26.17E3,1X))')real(status,r8),efleaf,effnrt,efstem, &\n"
        code+='real(merge(1,0,is_flushing_time),r8),real(merge(1,0,is_shedding_time),r8),store_c_transfer_frac, &\n'
        code+='leaf_deficit_c,fnrt_deficit_c,sapw_deficit_c,struct_deficit_c, &\n'
        code+='eff_leaf_drop_fraction,eff_fnrt_drop_fraction,eff_sapw_drop_fraction,eff_struct_drop_fraction, &\n'
        for field in ('val','turnover','net_alloc'):
            code+=f'prt%variables(1)%{field},(prt%variables(j)%{field}(1),j=2,5)'+(', &\n' if field!='net_alloc' else '\n')
    code+='''contains
subroutine flush_source(prt,i_var,c_store_transfer_frac)
type(prt_type),intent(inout)::prt
integer,intent(in)::i_var
real(r8),intent(in)::c_store_transfer_frac
integer,parameter::i_store=5,i_store_pos=1
integer::i_pos
real(r8)::mass_transfer
do i_pos=1,1
'''+flush+'''enddo
end subroutine
subroutine drop_source(prt,i_var,mass_fraction)
type(prt_type),intent(inout)::prt
integer,intent(in)::i_var
real(r8),intent(in)::mass_fraction
integer,parameter::store_var_id=5,i_store_pos=1
integer::i_pos,npos
real(r8)::retrans,turnover_mass,retranslocated_mass
retrans=0._r8;npos=1
if(i_var==1)npos=3
do i_pos=1,npos
'''+drop+'''enddo
end subroutine
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-leaf-onoff-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==len(cases) and all(len(row)==36 for row in rows)
    for c,row in zip(cases,rows):c['expected']=row
    result=dict(scope='Source cohort decision/elongation/deficit/call order with extracted C12 pool operations; controlled supplied allometric targets, not compiled target allometry or environmental site phenology',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES},
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases)
    output=ROOT/'gpu_ctsm/fixtures/leaf_onoff_reference.json';output.write_text(json.dumps(result,indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled leaf-on/off cases to {output}')


if __name__=='__main__':main()
