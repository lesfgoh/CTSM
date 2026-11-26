"""Compiled pinned living-tissue CWDInput, CWDOut and litter integration."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PHYS=ROOT/'src/fates/biogeochem/EDPhysiologyMod.F90'
LITTER=ROOT/'src/fates/biogeochem/FatesLitterMod.F90'
FUEL=ROOT/'src/fates/fire/FatesFuelClassesMod.F90'


def procedure(text,name):
    start=text.index('  subroutine '+name+'(')
    end=text.index('  end subroutine '+name,start)+len('  end subroutine '+name)
    return text[start:end]+'\n'


def main():
    phys=PHYS.read_text();lsource=LITTER.read_text()
    start=phys.index('       store_m_turnover  =',phys.index('  subroutine CWDInput('))
    end=phys.index('       ! PART 2 Litter fluxes',start)
    route=phys[start:end]
    start=phys.index('       nlevsoil = size(litt%bg_cwd',phys.index('  subroutine PreDisturbanceIntegrateLitter('))
    end=phys.index('    end do     ! litter element loop',start)
    integrate=phys[start:end]
    cases=[]
    def case(name,dbh=10.,woody=1,depth=3,empty=False,**overrides):
        c=dict(name=name,diameter=dbh,woody=woody,max_rooting_index=depth,density=.02,
            aboveground_fraction=.7,leaf_chemistry=[.4,.35,.25],root_chemistry=[.3,.4,.3],
            fuel_fraction=[.1,.2,.3,.4],root_fraction=[.2,.3,.5],
            loss=[.3,.2,.1,.4,.5,.6],herbivory_consumed=.07,herbivory_efficiency=.6,
            temperature_scalar=[.8,1.2,-.5],moisture_scalar=[.7,1.1,.8],
            wood_rate=[.9,.5,.2,.1],fine_rate=1.7,
            initial=dict(above_wood=[1.,2.,3.,4.],below_wood=[[.1*(1+i*3+j) for j in range(3)] for i in range(4)],
                leaf=[.3,.4,.5],root=[[.05*(1+i*3+j) for j in range(3)] for i in range(3)]))
        c.update(overrides)
        if empty:c['initial']={k:[[0.]*3 for _ in v] if isinstance(v[0],list) else [0.]*len(v) for k,v in c['initial'].items()}
        cases.append(c)
    for name,dbh in [('large',10.),('nominal_7_6',7.6),('source_7_6',7.599999904632568),
            ('below_7_6',7.5999999),('branch_boundary',2.5),('above_branch',2.50000001),
            ('nominal_0_6',.6),('source_0_6',.6000000238418579),('above_twig',.60000003),('between_nominal_and_source',.60000001)]:
        case(name,dbh)
    case('grass',woody=0)
    case('top_layer_only',depth=1)
    case('two_layers',depth=2)
    case('fresh_addition_not_fragmented',empty=True)
    case('zero_input',loss=[0.]*6,herbivory_consumed=0.)
    code='''module SFParamsMod
implicit none
real(8)::SF_val_max_decomp(6)
end module
module FatesLitterMod
implicit none
integer,parameter::r8=kind(1.d0),ncwd=4,ndcmpy=3
type litter_type
real(r8)::ag_cwd(4),bg_cwd(4,3),leaf_fines(3),root_fines(3,3)
real(r8)::ag_cwd_in(4),bg_cwd_in(4,3),leaf_fines_in(3),root_fines_in(3,3)
real(r8)::ag_cwd_frag(4),bg_cwd_frag(4,3),leaf_fines_frag(3),root_fines_frag(3,3)
end type
contains
'''+procedure(lsource,'adjust_SF_CWD_frac')+'end module\n'+FUEL.read_text()+'''
module reference
use FatesLitterMod
use FatesFuelClassesMod
implicit none
real(r8),parameter::years_per_day=1._r8/365._r8
type prt_type
real(r8)::loss(6),herbivory
contains
procedure::GetTurnover,GetState,GetHerbivory
end type
contains
real(r8) function GetTurnover(this,organ,element)
class(prt_type)::this
integer::organ,element
GetTurnover=this%loss(organ)
end function
real(r8) function GetState(this,organ,element)
class(prt_type)::this
integer::organ,element
GetState=0._r8
end function
real(r8) function GetHerbivory(this,organ,element)
class(prt_type)::this
integer::organ,element
GetHerbivory=this%herbivory
end function
'''+procedure(phys,'CWDOut')+'''end module
program fixture
use reference
use SFParamsMod
implicit none
integer,parameter::leaf_organ=1,fnrt_organ=2,sapw_organ=3,struct_organ=4,store_organ=5,repro_organ=6,itrue=1
type cohort_type
integer::pft
real(r8)::n,dbh
type(prt_type)::prt
end type
type patch_type
real(r8)::area,fragmentation_scaler(3)
end type
type site_type
real(r8)::rootfrac_scr(3)
end type
type params_type
integer::woody(1)
real(r8)::allom_agb_frac(1)
end type
type diag_type
real(r8)::surf_fine_litter_input(1),root_litter_input(1),cwd_ag_input(4),cwd_bg_input(4)
end type
type mass_type
real(r8)::herbivory_flux_out
end type
type input_type
real(r8)::t_scalar_sisl(3),w_scalar_sisl(3)
end type
type(cohort_type)::currentCohort
type(patch_type)::currentPatch
type(site_type)::currentSite
type(params_type)::prt_params
type(diag_type)::elflux_diags
type(mass_type)::site_mass
type(input_type)::bc_in
type(litter_type)::litt
real(r8)::store_m_turnover,fnrt_m_turnover,repro_m_turnover,leaf_m_turnover,sapw_m_turnover,struct_m_turnover
real(r8)::store_m,fnrt_m,repro_m,leaf_m,sapw_m,struct_m,leaf_herbivory
real(r8)::herbivory_element_use_efficiency,plant_dens,root_fines_tot,bg_cwd_tot,dcmpy_frac
real(r8)::SF_val_CWD_frac(4),SF_val_CWD_frac_adj(4),chem(2,3)
integer::pft,element_id,numlevsoil,dcmpy,ilyr,c,j,nlevsoil,nlev_eff_decomp
'''
    real=lambda x:f'{float(x):.17e}_r8'
    array=lambda xs:'['+','.join(real(x) for x in xs)+']'
    names={'above_wood':'ag_cwd','below_wood':'bg_cwd','leaf':'leaf_fines','root':'root_fines'}
    def assign(field,data):
        if isinstance(data[0],list):
            return ''.join(f'{field}({i+1},:)={array(row)}\n' for i,row in enumerate(data))
        return field+'='+array(data)+'\n'
    def write(suffix=''):
        return "write(*,'(*(ES26.17E3,1X))')litt%ag_cwd"+suffix+", &\n"+\
            '((litt%bg_cwd'+suffix+'(c,j),j=1,3),c=1,4),litt%leaf_fines'+suffix+', &\n'+\
            '((litt%root_fines'+suffix+'(c,j),j=1,3),c=1,3)\n'
    for cse in cases:
        code+='currentCohort%pft=1\npft=1\ncurrentPatch%area=10._r8\nelement_id=1\nnumlevsoil=3\n'
        code+=f'currentCohort%n={real(cse["density"]*10.)}\ncurrentCohort%dbh={real(cse["diameter"])}\n'
        code+=f'prt_params%woody={cse["woody"]}\nprt_params%allom_agb_frac={real(cse["aboveground_fraction"])}\n'
        for field,data in [('currentCohort%prt%loss',cse['loss']),('currentSite%rootfrac_scr',cse['root_fraction']),
                ('SF_val_CWD_frac',cse['fuel_fraction']),('chem(1,:)',cse['leaf_chemistry']),('chem(2,:)',cse['root_chemistry'])]:
            code+=assign(field,data)
        code+=f'currentCohort%prt%herbivory={real(cse["herbivory_consumed"])}\nherbivory_element_use_efficiency={real(cse["herbivory_efficiency"])}\n'
        for field,data in cse['initial'].items():
            code+=assign('litt%'+names[field],data)
            code+=f'litt%{names[field]}_in=0._r8\nlitt%{names[field]}_frag=0._r8\n'
        code+='elflux_diags%surf_fine_litter_input=0._r8\nelflux_diags%root_litter_input=0._r8\n'
        code+='elflux_diags%cwd_ag_input=0._r8\nelflux_diags%cwd_bg_input=0._r8\nsite_mass%herbivory_flux_out=0._r8\n'
        code+=route+"write(*,'(*(ES26.17E3,1X))')SF_val_CWD_frac_adj\n"+write('_in')
        code+=assign('bc_in%t_scalar_sisl',cse['temperature_scalar'])+assign('bc_in%w_scalar_sisl',cse['moisture_scalar'])
        code+='currentPatch%fragmentation_scaler=min(1._r8,max(0._r8,bc_in%t_scalar_sisl*bc_in%w_scalar_sisl))\n'
        code+='SF_val_max_decomp='+array(cse['wood_rate']+[cse['fine_rate'],0.])+'\n'
        code+=f'nlev_eff_decomp={cse["max_rooting_index"]}\ncall CWDOut(litt,currentPatch%fragmentation_scaler,nlev_eff_decomp)\n'
        code+=write('_frag')+integrate+write()
    code+='''contains
real(r8) function GetDecompyFrac(pft,organ,dcmpy)
integer::pft,organ,dcmpy
GetDecompyFrac=chem(merge(1,2,organ==leaf_organ),dcmpy)
end function
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-litter-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==4*len(cases)
    for i,c in enumerate(cases):
        c['expected']=dict(zip(('fuel_fraction','input','fragmented','state'),rows[4*i:4*i+4]))
    path=ROOT/'gpu_ctsm/fixtures/litter_reference.json'
    path.write_text(json.dumps(dict(scope='Carbon-only living-tissue CWDInput, exact four-class DBH adjustment, CWDOut and non-seed litter integration; no mortality/seed/decomposition',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (PHYS,LITTER,FUEL)},
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled litter cases to {path}')


if __name__=='__main__':main()
