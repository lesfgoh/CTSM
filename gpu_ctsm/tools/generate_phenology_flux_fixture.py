"""Compile source C12 deciduous drop/flush with additive PARTEH flux arrays."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/parteh/PRTLossFluxesMod.F90'


def main():
    source=SOURCE.read_text()
    a=source.index('                mass_transfer = prt%variables(i_store)%val',source.index('  subroutine PRTPhenologyFlush'))
    flush=source[a:source.index('             end do',a)]
    a=source.index('             turnover_mass =',source.index('   subroutine DeciduousTurnoverSimpleRetranslocation'))
    drop=source[a:source.index('          end do',a)]
    cases=[]
    def case(name,events,woody=True):cases.append(dict(name=name,events=events,woody=woody))
    for organ in ('leaf','fine_root','sapwood','structural'):
        for fraction in (0.,.25,1.):
            case(f'drop_{organ}_{fraction}',[dict(action='drop',organ=organ,fraction=fraction)],organ in ('leaf','fine_root'))
        case(f'flush_{organ}',[dict(action='flush',organ=organ,fraction=.25)],organ in ('leaf','fine_root'))
    case('sequential_storage',[dict(action='flush',organ='leaf',fraction=.25),dict(action='flush',organ='fine_root',fraction=.5)])
    case('drop_then_flush',[dict(action='drop',organ='leaf',fraction=.5),dict(action='flush',organ='leaf',fraction=.25)])
    case('flush_then_drop',[dict(action='flush',organ='leaf',fraction=.25),dict(action='drop',organ='leaf',fraction=.5)])
    case('excess_flush',[dict(action='flush',organ='leaf',fraction=1.2)])
    case('excess_drop',[dict(action='drop',organ='leaf',fraction=1.2)])
    organs=dict(leaf=1,fine_root=2,sapwood=3,structural=4)
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0)
type variable
 real(r8)::val(3),turnover(3),net_alloc(3)
end type
type prt_type
 type(variable)::variables(5)
end type
type(prt_type)::prt
real(r8)::prior_turn(5,3),prior_alloc(5,3)
integer::j,k
'''
    for case in cases:
        code+='''do j=1,5
prt%variables(j)%val=0._r8
prt%variables(j)%turnover=[.01_r8,.02_r8,.03_r8]*real(j,r8)
prt%variables(j)%net_alloc=[.1_r8,.2_r8,.3_r8]*real(j,r8)
prior_turn(j,:)=prt%variables(j)%turnover
prior_alloc(j,:)=prt%variables(j)%net_alloc
enddo
prt%variables(1)%val=[1._r8,2._r8,3._r8]
prt%variables(2)%val(1)=2._r8
prt%variables(3)%val(1)=5._r8
prt%variables(4)%val(1)=10._r8
prt%variables(5)%val(1)=4._r8
'''
        for event in case['events']:
            fraction=f"{event['fraction']:.17f}_r8"
            code+=f"call {event['action']}_source(prt,{organs[event['organ']]},{fraction})\n"
        code+="write(*,'(21(ES26.17E3,1X))')prt%variables(1)%val, &\n"
        code+='(prt%variables(j)%val(1),j=2,5), &\n'
        code+='prt%variables(1)%turnover-prior_turn(1,:), &\n'
        code+='(prt%variables(j)%turnover(1)-prior_turn(j,1),j=2,5), &\n'
        code+='prt%variables(1)%net_alloc-prior_alloc(1,:), &\n'
        code+='(prt%variables(j)%net_alloc(1)-prior_alloc(j,1),j=2,5)\n'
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
retrans=0._r8
npos=1
if(i_var==1)npos=3
do i_pos=1,npos
'''+drop+'''enddo
end subroutine
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-phenology-flux-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==len(cases) and all(len(row)==21 for row in rows)
    for case,row in zip(cases,rows):case['expected']=row
    result=dict(scope='Extracted C12 pool and additive turnover/net-allocation statements; one storage slot, leaf three age slots, scalar root/stems; supplied decisions, no phenology environmental state machine',
        source_sha256={str(SOURCE.relative_to(ROOT)):hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases)
    output=ROOT/'gpu_ctsm/fixtures/phenology_flux_reference.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled phenology-flux cases to {output}')


if __name__=='__main__':main()
