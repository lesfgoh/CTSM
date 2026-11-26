"""Compile original termination conditions and SendCohortToLitter routing."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDCohortDynamicsMod.F90'
LITTER=ROOT/'src/fates/biogeochem/FatesLitterMod.F90'
TYPES=ROOT/'src/fates/main/EDTypesMod.F90'


def main():
    source=SOURCE.read_text();ls=LITTER.read_text()
    a=source.index('       ! Check if number density is so low')
    decision=source[a:source.index('      if (terminate == itrue)',a)]
    for old,new in {'currentcohort%n':'number','currentcohort%dbh':'dbh','currentcohort%pft':'pft',
            'currentcohort%isnew':'isnew','currentcohort%canopy_layer':'canopy_layer','currentpatch%area':'area'}.items():
        decision=re.sub(re.escape(old),new,decision,flags=re.IGNORECASE)
    func=source[source.index('  subroutine SendCohortToLitter('):]
    a=func.index('       store_m  =');b=func.index('       litt =>',a)
    pools=func[a:b]
    for name,index in [('leaf',1),('fnrt',2),('sapw',3),('struct',4),('store',5),('repro',6)]:
        pools=pools.replace(f'ccohort%prt%GetState({name}_organ, element_list(el))',f'mass({index})')
    pools=pools.replace('prt_params%woody(ccohort%pft)','woody')
    a=func.index('       do c=1,ncwd');b=func.index('       elflux_diags%surf_fine_litter_input',a)
    route=func[a:b]
    for old,new in {'litt%ag_cwd(c)':'ag(c)','litt%bg_cwd(c,sl)':'bg(c,sl)',
        'litt%leaf_fines(dcmpy)':'leaf(dcmpy)','litt%root_fines(dcmpy,sl)':'root(dcmpy,sl)',
        'prt_params%allom_agb_frac(pft)':'agb','csite%rootfrac_scr(sl)':'root_fraction(sl)',
        'csite%nlevsoil':'3','elflux_diags%cwd_ag_input(c)':'diag_ag(c)',
        'elflux_diags%cwd_bg_input(c)':'diag_bg(c)'}.items():route=route.replace(old,new)
    a=ls.index('  subroutine adjust_SF_CWD_frac(')
    b=ls.index('  end subroutine adjust_SF_CWD_frac',a)+len('  end subroutine adjust_SF_CWD_frac')
    cases=[]
    for index in range(14):
        case=dict(level=2,number=1.,isnew=False,canopy_layer=1,area=1.,diameter=10.,woody=1,
            mass=[.3,.2,.1,.4,.5,.6])
        if index==0:case.update(level=1,number=.5e-12,isnew=True)
        if index==1:case.update(level=1,number=1e-12,isnew=True)
        if index==2:case.update(number=1e-7)
        if index==3:case.update(number=1e-9,area=.01)
        if index==4:case['mass'][4]=1e-10
        if index==5:case['mass'][4]=.5e-10
        if index==6:case['mass'][:3]=[0.,0.,0.]
        if index==7:case.update(number=1e-10,isnew=True);case['mass'][4]=0.
        if index==8:case.update(level=3,isnew=True,canopy_layer=3)
        if index==9:case.update(level=3,canopy_layer=2)
        if index==10:case.update(number=0.);case['mass'][4]=0.
        if index==11:case['mass'][4]=-.3
        if index==12:case.update(woody=0,diameter=.6);case['mass'][4]=0.
        if index==13:case.update(number=.01);case['mass'][3]=-2.
        cases.append(case)
    code='''module native
implicit none
integer,parameter::r8=kind(1.d0)
real(r8)::chemistry(2,3)
contains
real(r8) function GetDecompyFrac(pft,organ,component)
integer::pft,organ,component
GetDecompyFrac=chemistry(organ,component)
end function
integer function fates_log()
fates_log=6
end function
'''+ls[a:b]+'''
end module
program fixture
use native
implicit none
integer,parameter::itrue=1,ifalse=0,ncwd=4,ndcmpy=3,leaf_organ=1,fnrt_organ=2,nclmax=2
integer,parameter::i_term_mort_type_cstarv=1,i_term_mort_type_canlev=2,i_term_mort_type_numdens=3
real(r8),parameter::min_npm2=1.e-7_r8,min_patch_area=.01_r8,min_nppatch=min_npm2*min_patch_area,min_n_safemath=1.e-12_r8
logical,parameter::debug=.false.
integer::level,canopy_layer,woody,terminate,termination_type,pft,call_index,c,sl,dcmpy,ios
logical::isnew
real(r8)::mass(6),number,area,dbh,leaf_c,store_c,sapw_c,fnrt_c,repro_c,struct_c
real(r8)::leaf_m,store_m,sapw_m,fnrt_m,repro_m,struct_m,nplant,plant_dens,dcmpy_frac,agb
real(r8)::ag(4),bg(4,3),leaf(3),root(3,3),diag_ag(4),diag_bg(4),root_fraction(3),fuel(4),SF_val_CWD_frac_adj(4)
chemistry(1,:)=[.4_r8,.35_r8,.25_r8];chemistry(2,:)=[.3_r8,.4_r8,.3_r8]
root_fraction=[.2_r8,.3_r8,.5_r8];fuel=[.1_r8,.2_r8,.3_r8,.4_r8];agb=.7_r8
pft=1;call_index=1
do
read(*,*,iostat=ios)level,number,isnew,canopy_layer,area,dbh,woody,mass
if(ios/=0)exit
leaf_c=mass(1);fnrt_c=mass(2);sapw_c=mass(3);struct_c=mass(4);store_c=mass(5);repro_c=mass(6)
terminate=ifalse;termination_type=0
'''+decision+'''
nplant=0._r8
if(terminate==itrue)nplant=number
plant_dens=nplant/area
ag=0._r8;bg=0._r8;leaf=0._r8;root=0._r8;diag_ag=0._r8;diag_bg=0._r8
'''+pools+'''
call adjust_SF_CWD_frac(dbh,ncwd,fuel,SF_val_CWD_frac_adj)
'''+route+'''
write(*,'(30(ES26.17E3,1X))')real(terminate,r8),real(termination_type,r8),ag,transpose(bg),leaf,transpose(root)
enddo
end program
'''
    lines=[]
    for case in cases:
        values=[case['level'],case['number'],'.true.' if case['isnew'] else '.false.',case['canopy_layer'],
            case['area'],case['diameter'],case['woody'],*case['mass']]
        lines.append(' '.join(str(x) for x in values))
    with tempfile.TemporaryDirectory(prefix='ctsm-termination-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'fixture')],input='\n'.join(lines)+'\n',text=True).splitlines()
    assert len(rows)==len(cases)
    for case,line in zip(cases,rows):
        case['expected']=[float(x) for x in line.split()]
        assert len(case['expected'])==30
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,LITTER,TYPES)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    output=ROOT/'gpu_ctsm/fixtures/termination_reference.json';output.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(output)


if __name__=='__main__':main()
