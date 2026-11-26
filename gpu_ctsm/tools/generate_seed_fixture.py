"""Compile pinned C12 reproductive release and seed-rain expressions."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PHYS=ROOT/'src/fates/biogeochem/EDPhysiologyMod.F90'
RELEASE=ROOT/'src/fates/parteh/PRTLossFluxesMod.F90'


def main():
    source=PHYS.read_text();release=RELEASE.read_text()
    def block(text,start,stop):
        a=text.index(start);return text[a:text.index(stop,a)]
    loss=block(release,'         mass_out = mass_out +','      end do\n       \n    end associate')
    for old,new in {'prt%variables(i_var)%val(i_pos)':'repro(i)',
            'prt%variables(i_var)%val0(i_pos)':'reference(i)',
            'prt%variables(i_var)%net_alloc(i_pos)':'net(i)','mass_out':'seed_prod'}.items():loss=loss.replace(old,new)
    storage=block(source,'             store_m_to_repro =','             ! Transfer all reproductive tissues')
    total=block(source,'             site_seed_rain(pft) =','             currentCohort => currentCohort%shorter')
    localization=block(source,'                nocomp_seed_scaling = 1._r8','                ! Seed input from local sources')
    local=block(source,'                litt%seed_in_local(pft) =','                ! If we are using the Tree Recruitment')
    external=block(source,'                seed_in_external = seed_stoich','                ! Seeds entering externally')
    export=block(source,'          currentSite%seed_out(pft) =','       end do\n\n    end do el_loop')
    body='\n'.join((storage,total,localization,local,external,export))
    replacements={'currentCohort%prt%GetState(store_organ,element_id)':'store(i)',
        'EDPftvarcon_inst%allom_frbstor_repro(pft)':'storage_fraction(i)',
        'currentCohort%dndt':'dndt(i)','currentCohort%n':'number(i)',
        'EDPftvarcon_inst%seed_suppl(pft)':'supplement(pft)',
        'currentPatch%nocomp_pft_label':'labels(p)','litt%seed_in_local(pft)':'local(p,pft)',
        'litt%seed_in_extern(pft)':'external(p,pft)','currentSite%seed_in(pft)':'incoming(pft)',
        'currentSite%seed_out(pft)':'exported(pft)'}
    pieces=[storage,total,localization,local,external,export]
    for index,piece in enumerate(pieces):
        for old,new in replacements.items():piece=piece.replace(old,new)
        pieces[index]=piece
    storage,total,localization,local,external,export=pieces
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),itrue=1
real(r8),parameter::years_per_day=1._r8/365._r8,area=100._r8,seed_stoich=1._r8
real(r8)::repro(3),reference(3),net(3),store(3),number(3),dndt(3),storage_fraction(3),released(3),dying(3)
real(r8)::site_seed_rain(2),site_disp_frac(2),supplement(2),incoming(2),local(3,2),external(3,2),exported(2)
real(r8)::patch_area(3),nocomp_patch_areas(0:2),store_m_to_repro,seed_prod,mass_fraction,nocomp_seed_scaling,seed_supply,seed_in_external
integer::i,p,pft,c,ids(3),labels(3),hlm_use_nocomp
logical,parameter::nocomp_seed_localization=.true.
do c=1,6
repro=[.02_r8,.04_r8,.1_r8];net=[.01_r8,.02_r8,.03_r8];store=[.3_r8,.5_r8,.8_r8]
number=[10._r8,20._r8,5._r8];dndt=[-.1_r8,-.2_r8,-.4_r8];storage_fraction=[.2_r8,.7_r8,1._r8]
ids=[1,2,1];labels=[1,2,0];patch_area=[50._r8,30._r8,20._r8]
supplement=[.365_r8,.73_r8];incoming=[.1_r8,.2_r8]
mass_fraction=1._r8
if(c==6)mass_fraction=.4_r8
site_disp_frac=0._r8
if(mod(c,2)==0)site_disp_frac=[.2_r8,.4_r8]
hlm_use_nocomp=0
if(c>=3)hlm_use_nocomp=1
if(c==5)then
number(3)=0._r8;dndt(3)=0._r8
endif
site_seed_rain=0._r8;local=0._r8;external=0._r8;exported=0._r8
nocomp_patch_areas=0._r8
do p=1,3
nocomp_patch_areas(labels(p))=nocomp_patch_areas(labels(p))+patch_area(p)
enddo
do i=1,3
pft=ids(i);seed_prod=0._r8
'''+loss+'\n'+storage+'''
released(i)=seed_prod;dying(i)=store_m_to_repro
'''+total+'''
enddo
do p=1,3
do pft=1,2
'''+localization+'\n'+local+'\n'+external+'''
enddo
enddo
do pft=1,2
'''+export+'''
enddo
write(*,'(28(ES26.17E3,1X))')repro,reference,released,site_seed_rain,dying,local,external,exported
enddo
end program
'''
    with tempfile.TemporaryDirectory(prefix='ctsm-seeds-') as directory:
        path=Path(directory);(path/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=path,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(path/'fixture')],text=True).splitlines()]
    assert len(rows)==6 and all(len(row)==28 for row in rows)
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (PHYS,RELEASE)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    output=ROOT/'gpu_ctsm/fixtures/seeds_reference.json';output.write_text(json.dumps(dict(metadata=metadata,cases=rows),indent=2)+'\n');print(output)


if __name__=='__main__':main()
