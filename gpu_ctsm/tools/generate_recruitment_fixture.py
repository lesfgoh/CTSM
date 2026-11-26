"""Compile native default recruit phenology, C12 budget and seed withdrawal."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDPhysiologyMod.F90'


def main():
    source=SOURCE.read_text();text=source[source.index('   subroutine recruitment('):]
    def block(start,stop):
        a=text.index(start);return text[a:text.index(stop,a)]
    phen=block('            ! default assumption is that leaves are on','            ! calculate live pools')
    demand=block('                     mass_demand = c_struct +','                  case(nitrogen_element)')
    available=block('                     mass_avail = currentPatch%area *','                     ! If TRS seedling dynamics')
    number=block('                  cohort_n = min(cohort_n','               end do do_elem')
    debit=block('                     currentPatch%litter(el)%seed_germ(ft) =                   &','                     \n                  end if')
    replacements={'prt_params%phen_leaf_habit(ft)':'habit','currentSite%cstatus':'cold',
        'currentSite%elong_factor(ft)':'elongation','currentPatch%area':'area',
        'currentPatch%litter(el)%seed_germ(ft)':'stock'}
    parts=[phen,demand,available,number,debit]
    for i,part in enumerate(parts):
        for old,new in replacements.items():part=part.replace(old,new)
        parts[i]=part
    phen,demand,available,number,debit=parts
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),ihard_season_decid=2,ihard_stress_decid=3,isemi_stress_decid=4
integer,parameter::phen_cstat_nevercold=0,phen_cstat_iscold=1,leaves_on=2,leaves_off=1
real(r8),parameter::min_n_safemath=1.e-12_r8
real(r8)::efleaf_coh,effnrt_coh,efstem_coh,fnrt_drop_fraction,stem_drop_fraction,elongation
real(r8)::c_struct,c_leaf,c_fnrt,c_sapw,c_store,m_struct,m_leaf,m_fnrt,m_sapw,m_store,m_repro
real(r8)::area,stock,cohort_n,created_n,mass_demand,mass_avail
integer::habit,cold,leaf_status,c
do c=1,8
habit=min(c,4);cold=1;elongation=.25_r8
fnrt_drop_fraction=.4_r8;stem_drop_fraction=.2_r8
area=1._r8;stock=.01_r8
c_leaf=.03125_r8;c_fnrt=.03125_r8;c_sapw=.03125_r8;c_store=.015625_r8;c_struct=.015625_r8
if(c==5)stock=1.25e-13_r8
if(c==6)stock=.625e-13_r8
if(c==7)stock=2.5e-13_r8
if(c==8)then
c_leaf=1.e-30_r8;c_fnrt=0._r8;c_sapw=0._r8;c_store=0._r8;c_struct=0._r8
endif
'''+phen+'''
cohort_n=1.e20_r8
'''+demand+'\n'+available+'\n'+number+'''
created_n=0._r8
if(cohort_n>min_n_safemath)then
created_n=cohort_n
m_leaf=c_leaf;m_fnrt=c_fnrt;m_sapw=c_sapw;m_store=c_store;m_struct=c_struct;m_repro=0._r8
'''+debit+'''
endif
write(*,'(7(ES26.17E3,1X))')real(leaf_status,r8),efleaf_coh,effnrt_coh,efstem_coh,created_n,stock,mass_demand
enddo
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-recruitment-') as directory:
        path=Path(directory);(path/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=path,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(path/'fixture')],text=True).splitlines()]
    assert len(rows)==8 and all(len(row)==7 for row in rows)
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    output=ROOT/'gpu_ctsm/fixtures/recruitment_reference.json';output.write_text(json.dumps(dict(metadata=metadata,cases=rows),indent=2)+'\n');print(output)


if __name__=='__main__':main()
