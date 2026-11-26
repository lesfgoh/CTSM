"""Compile complete original mortality_litter_fluxes with explicit root/chemistry inputs."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
from generate_litter_donation_fixture import build_native_module,assignment,output,SOURCE,LITTER,ROOT


def native_module():
    source=SOURCE.read_text();a=source.index('  subroutine mortality_litter_fluxes(')
    b=source.index('  end subroutine mortality_litter_fluxes',a)+len('  end subroutine mortality_litter_fluxes')
    procedure=source[a:b]
    litter=LITTER.read_text();a=litter.index('  subroutine adjust_SF_CWD_frac(')
    b=litter.index('  end subroutine adjust_SF_CWD_frac',a)+len('  end subroutine adjust_SF_CWD_frac')
    prefix='''module EDParamsMod
real(kind(1.d0))::ED_val_understorey_death=.3d0
end module
module SFParamsMod
real(kind(1.d0))::SF_val_cwd_frac(4)=[.1d0,.2d0,.3d0,.4d0]
end module
'''
    code=build_native_module()
    code=code.replace('logical,parameter::debug=', '''integer,parameter::itrue=1,hlm_use_planthydro=0,carbon12_element=1
integer,parameter::leaf_organ=1,fnrt_organ=2,sapw_organ=3,struct_organ=4,store_organ=5,repro_organ=6
integer,parameter::element_list(1)=[1]
real(r8)::treefall_localization=0.,hlm_freq_day=1.d0/365.d0,mortality_disturbance_fraction=.8d0
real(r8)::root_input(2)=[.4d0,.6d0],chemistry(2,3)
type prt_type
real(r8)::mass(6)
contains
procedure::GetState
end type
type fates_cohort_type
real(r8)::n,dmort,dbh
integer::pft,canopy_layer
type(prt_type)::prt
type(fates_cohort_type),pointer::taller=>null()
end type
type prt_parameters
integer::woody(3)
real(r8)::allom_agb_frac(3)
end type
type(prt_parameters)::prt_params
type ed_parameters
real(r8)::allom_frbstor_repro(3)
end type
type(ed_parameters)::EDPftvarcon_inst
type elem_diag_type
real(r8)::cwd_ag_input(4)=0.,cwd_bg_input(4)=0.,surf_fine_litter_input(3)=0.,root_litter_input(3)=0.
end type
type flux_type
type(elem_diag_type),pointer::elem(:)
end type
type bc_in_type
integer::max_rooting_depth_index_col=2
end type
logical,parameter::debug=''')
    code=code.replace('type(fuel_type)::fuel','type(fuel_type)::fuel\ntype(fates_cohort_type),pointer::shortest=>null()')
    code=code.replace('integer::nlevsoil=2','integer::nlevsoil=2\nreal(r8)::rootfrac_scr(2),zi_soil(2)\ntype(flux_type)::flux_diags')
    helpers='''
real(r8) function GetState(this,organ,element)
class(prt_type)::this
integer::organ,element
GetState=this%mass(organ)
end function
real(r8) function GetDecompyFrac(pft,organ,component)
integer::pft,organ,component
GetDecompyFrac=chemistry(organ,component)
end function
subroutine set_root_fraction(root,pft,soil,index)
real(r8)::root(:),soil(:)
integer::pft,index
root=root_input
end subroutine
subroutine AccumulateMortalityWaterStorage(site,cohort,number)
type(ed_site_type)::site
type(fates_cohort_type)::cohort
real(r8)::number
error stop 'hydraulics must not be entered'
end subroutine
'''
    return prefix+code.replace('end module\n',helpers+litter[a:b]+'\n'+procedure+'\nend module\n')


def main():
    inputs=json.loads((ROOT/'gpu_ctsm/fixtures/patch_litter_reference.json').read_text())
    cases=[]
    for woody,layer,diameter in ((1,1,10.),(1,2,2.),(0,1,.5),(0,2,.5)):
        for storage_fraction in (0.,.4,1.):
            cases.append(dict(woody=woody,layer=layer,diameter=diameter,storage_fraction=storage_fraction,
                area=100.,donation=20.,receiver_area=50.,number=10.,rate=.1))
    cases.append(dict(cases[0],area=20.,donation=20.,receiver_area=20.))
    code=native_module()+'''program fixture
use native
implicit none
type(ed_site_type)::site
type(fates_patch_type)::current,new
type(fates_cohort_type),target::cohort
type(bc_in_type)::bc
allocate(site%mass_balance(1),site%flux_diags%elem(1));allocate(current%litter(1),new%litter(1))
current%shortest=>cohort
chemistry(1,:)=[.4_r8,.35_r8,.25_r8];chemistry(2,:)=[.3_r8,.4_r8,.3_r8]
cohort%pft=2;cohort%prt%mass=[.3_r8,.2_r8,.1_r8,.4_r8,.5_r8,.6_r8]
prt_params%allom_agb_frac=.7_r8
'''
    for c in cases:
        code+=assignment('current',inputs['donor'])+'\n'+assignment('new',inputs['recipient'])+'\n'
        code+=f"current%area={c['area']}_r8;new%area={c['receiver_area']}_r8\n"
        code+=f"cohort%n={c['number']}_r8;cohort%dmort={c['rate']}_r8;cohort%dbh={c['diameter']}_r8\n"
        code+=f"cohort%canopy_layer={c['layer']};prt_params%woody={c['woody']};EDPftvarcon_inst%allom_frbstor_repro={c['storage_fraction']}_r8\n"
        code+='site%flux_diags%elem(1)=elem_diag_type()\n'
        code+=f"call mortality_litter_fluxes(site,current,new,{c['donation']}_r8,bc)\n"
        code+="write(*,'(182(ES26.17E3,1X))')"+output('current')+', &\n'+output('new')+''', &
site%flux_diags%elem(1)%cwd_ag_input,site%flux_diags%elem(1)%cwd_bg_input, &
site%flux_diags%elem(1)%surf_fine_litter_input,site%flux_diags%elem(1)%root_litter_input
'''
    code+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-treefall-litter-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==len(cases) and all(len(row)==182 for row in rows)
    for c,row in zip(cases,rows):c['donor']=row[:84];c['receiver']=row[84:168];c['diagnostics']=row[168:]
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,LITTER)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundaries='complete mortality_litter_fluxes and fuel adjustment; explicit root fractions and chemistry; carbon only; hydraulics disabled')
    path=ROOT/'gpu_ctsm/fixtures/treefall_litter_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
