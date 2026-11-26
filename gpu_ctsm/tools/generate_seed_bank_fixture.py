"""Compile original default seed decay/germination/pool-update bodies."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDPhysiologyMod.F90'
FLUX=ROOT/'src/fates/biogeochem/FatesSoilBGCFluxMod.F90'


def main():
    source=SOURCE.read_text()
    def block(text,start,stop):
        a=text.index(start);return text[a:text.index(stop,a)]
    decay=block(source,'          litt%seed_decay(pft) = litt%seed(pft) *','       end if')
    germ_decay=block(source,'          litt%seed_germ_decay(pft) = litt%seed_germ(pft) * &\n               EDPftvarcon_inst%seed_decay_rate','       end if')
    germ=block(source,'          litt%seed_germ_in(pft) =  min(litt%seed(pft)','          ! If TRS seedling dynamics')
    func=source[source.index('  subroutine SeedGermination('):]
    gate=block(func,'       select case (prt_params%phen_leaf_habit(pft))','    end do\n\n  end subroutine SeedGermination')
    integrate=block(source,'         net_seed_available =','       enddo\n\n       ! Update the Coarse Woody')
    body='\n'.join((decay,germ_decay,germ,gate,integrate))
    flux_source=FLUX.read_text()
    a=flux_source.index('          ! decaying seeds from the litter pool')
    flux=block(flux_source[a:],'          do ipft = 1,numpft','          do j = 1, nlev_eff_soil')
    for old,new in {'litt%seed_decay(ipft)':'decay(ipft)','litt%seed_germ_decay(ipft)':'germ_decay(ipft)',
            'EDPftvarcon_inst%lf_flab(ipft)':'chem(1,ipft)','EDPftvarcon_inst%lf_fcel(ipft)':'chem(2,ipft)',
            'EDPftvarcon_inst%lf_flig(ipft)':'chem(3,ipft)','flux_lab_si(id)':'flux(1,id)',
            'flux_cel_si(id)':'flux(2,id)','flux_lig_si(id)':'flux(3,id)'}.items():flux=flux.replace(old,new)
    for old,new in {'litt%seed(pft)':'seed(pft)','litt%seed_germ(pft)':'germinated(pft)',
        'litt%seed_decay(pft)':'decay(pft)','litt%seed_germ_decay(pft)':'germ_decay(pft)',
        'litt%seed_germ_in(pft)':'germination(pft)','litt%seed_in_local(pft)':'local(pft)',
        'litt%seed_in_extern(pft)':'external(pft)',
        'EDPftvarcon_inst%seed_decay_rate(pft)':'decay_rate(pft)',
        'EDPftvarcon_inst%germination_rate(pft)':'germination_rate(pft)',
        'prt_params%phen_leaf_habit(pft)':'habit(pft)'}.items():body=body.replace(old,new)
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),ihard_season_decid=2,ihard_stress_decid=3,isemi_stress_decid=4
integer,parameter::phen_cstat_nevercold=0,phen_cstat_iscold=1,phen_dstat_timeoff=0,phen_dstat_moistoff=1,phen_dstat_pshed=4
real(r8),parameter::years_per_day=1._r8/365._r8,max_germination=1._r8
real(r8)::seed(4),germinated(4),local(4),external(4),decay_rate(4),germination_rate(4),decay(4),germ_decay(4),germination(4),net_seed_available
integer::pft,c,habit(4),cold_stat,drought_stat(4)
integer,parameter::numpft=4,nlev_eff_decomp=3
integer::ipft,id
real(r8),parameter::area_frac=1._r8
real(r8)::flux(3,3),chem(3,4),surface_prof(3)
do c=1,5
seed=[0._r8,.1_r8,2._r8,.03_r8];germinated=[.2_r8,.3_r8,.4_r8,.5_r8]
local=[.4_r8,.1_r8,.02_r8,0._r8];external=[.2_r8,.3_r8,0._r8,.01_r8]
decay_rate=[2._r8,4._r8,5._r8,6._r8];germination_rate=[10._r8,5._r8,2._r8,100._r8]
habit=[1,2,3,4];cold_stat=2;drought_stat=[2,2,4,0]
if(c==2)cold_stat=0
if(c==3)cold_stat=1
if(c==4)drought_stat=2
if(c==5)then
seed=0._r8;germinated=0._r8
endif
do pft=1,4
'''+body+'''
enddo
chem(:,1)=[.4_r8,.35_r8,.25_r8];chem(:,2)=[.3_r8,.4_r8,.3_r8]
chem(:,3)=[.2_r8,.3_r8,.5_r8];chem(:,4)=[.5_r8,.2_r8,.3_r8]
surface_prof=[.6_r8,.3_r8,.1_r8];flux=0._r8
'''+flux+'''
write(*,'(29(ES26.17E3,1X))')seed,germinated,decay,germ_decay,germination,flux
enddo
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-seed-bank-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==5 and all(len(row)==29 for row in rows)
    metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        flux_source=str(FLUX.relative_to(ROOT)),flux_sha256=hashlib.sha256(flux_source.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    output=ROOT/'gpu_ctsm/fixtures/seed_bank_reference.json';output.write_text(json.dumps(dict(metadata=metadata,cases=rows),indent=2)+'\n');print(output)


if __name__=='__main__':main()
