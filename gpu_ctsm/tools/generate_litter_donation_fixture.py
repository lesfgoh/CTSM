"""Compile complete original TransLitterNewPatch in non-burning mode."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
from generate_patch_litter_fixture import FIELDS,ROOT
SOURCE=ROOT/'src/fates/biogeochem/EDPatchDynamicsMod.F90'
LITTER=ROOT/'src/fates/biogeochem/FatesLitterMod.F90'


def build_native_module():
    source=SOURCE.read_text();litter=LITTER.read_text()
    a=source.index('  subroutine TransLitterNewPatch(');b=source.index('  end subroutine TransLitterNewPatch',a)+len('  end subroutine TransLitterNewPatch')
    transfer=source[a:b]
    a=litter.index('  function GetTotalLitterMass(');b=litter.index('  end function GetTotalLitterMass',a)+len('  end function GetTotalLitterMass')
    total=litter[a:b]
    declarations=['real(r8)::'+name+'('+','.join(map(str,shape))+')' for name,shape in FIELDS]
    return '''module native
implicit none
integer,parameter::r8=kind(1.d0),num_elements=1,ncwd=4,ndcmpy=3,numpft=3,dtype_ifire=2
logical,parameter::debug=.false.
real(r8),parameter::rsnbl_math_prec=1.d-12
real(r8)::existing_litt_localization
character(*),parameter::sourcefile='litter_donation'
type litter_type
'''+ '\n'.join(declarations)+'''
contains
procedure::GetTotalLitterMass
end type
type site_massbal_type
real(r8)::burn_flux_to_atm(4)=0.
end type
type fuel_type
real(r8)::frac_burnt(4)=0.
end type
type fuel_class_type
contains
procedure::dead_leaves
end type
type(fuel_class_type)::fuel_classes
type fates_patch_type
real(r8)::area
integer::fire=0
type(litter_type),pointer::litter(:)
type(fuel_type)::fuel
end type
type ed_site_type
integer::nlevsoil=2
type(site_massbal_type),pointer::mass_balance(:)
end type
contains
integer function dead_leaves(this)
class(fuel_class_type)::this
dead_leaves=1
end function
integer function fates_log()
fates_log=6
end function
function errMsg(file,line)result(msg)
character(*)::file
integer::line
character(80)::msg
msg=file
end function
subroutine endrun(msg)
character(*)::msg
error stop 'native litter donation failure'
end subroutine
'''+total+'\n'+transfer+'\nend module\n'


def assignment(key,flat):
    result=[];offset=0
    for name,shape in FIELDS:
        size=shape[0]*(shape[1] if len(shape)==2 else 1)
        values=flat[offset:offset+size];offset+=size
        literal='['+','.join(str(x)+'_r8' for x in values)+']'
        expression=literal if len(shape)==1 else 'transpose(reshape('+literal+',['+str(shape[1])+','+str(shape[0])+']))'
        result.append(key+'%litter(1)%'+name+'='+expression)
    return '\n'.join(result)


def output(key):
    values=[]
    for name,shape in FIELDS:
        size=shape[0]*(shape[1] if len(shape)==2 else 1)
        x=key+'%litter(1)%'+name
        values.append(x if len(shape)==1 else 'reshape(transpose('+x+'),['+str(size)+'])')
    return ', &\n'.join(values)


def main():
    inputs=json.loads((ROOT/'gpu_ctsm/fixtures/patch_litter_reference.json').read_text())
    cases=[dict(area=100.,donation=20.,receiver_area=20.,localization=1.,empty=True),
        dict(area=100.,donation=20.,receiver_area=50.,localization=1.,empty=False),
        dict(area=100.,donation=20.,receiver_area=50.,localization=.3,empty=False),
        dict(area=100.,donation=20.,receiver_area=50.,localization=0.,empty=False),
        dict(area=20.0000000000001,donation=20.,receiver_area=50.,localization=0.,empty=False),
        dict(area=20.,donation=20.,receiver_area=20.,localization=0.,empty=True)]
    program=build_native_module()+'''program fixture
use native
implicit none
type(ed_site_type)::site
type(fates_patch_type)::current,new
allocate(site%mass_balance(1));allocate(current%litter(1));allocate(new%litter(1))
'''
    for case in cases:
        receiver=[0.]*84 if case['empty'] else inputs['recipient']
        program+=assignment('current',inputs['donor'])+'\n'+assignment('new',receiver)+'\n'
        program+=f"current%area={case['area']}_r8;new%area={case['receiver_area']}_r8;existing_litt_localization={case['localization']}_r8\n"
        program+=f"call TransLitterNewPatch(site,current,new,{case['donation']}_r8,1)\n"
        program+="write(*,'(168(ES26.17E3,1X))')"+output('current')+', &\n'+output('new')+'\n'
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-litter-donation-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==len(cases) and all(len(row)==168 for row in rows)
    for c,row in zip(cases,rows):c['donor']=row[:84];c['receiver']=row[84:]
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,LITTER)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundaries='non-burning mode; existing litter localization parameterized outside unchanged procedure; fuel getter not entered')
    path=ROOT/'gpu_ctsm/fixtures/litter_donation_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
