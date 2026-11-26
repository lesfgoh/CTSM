"""Compile pinned FatesGrazing, CrownDepth and leaf-carbon loss expressions."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
FILES=[ROOT/'src/fates/biogeochem/FatesLandUseChangeMod.F90',
    ROOT/'src/fates/parteh/PRTLossFluxesMod.F90',ROOT/'src/fates/biogeochem/FatesAllometryMod.F90',
    ROOT/'src/fates/biogeochem/EDPhysiologyMod.F90']


def main():
    land,losses,allometry,physiology=[p.read_text() for p in FILES]
    a=land.index('    grazing_rate = landuse_grazing_rate',land.index('  subroutine FatesGrazing'))
    grazing=land[a:land.index('  end subroutine FatesGrazing',a)]
    for old,new in {'landuse_grazing_rate(land_use_label)':'rate',
        'EDPftvarcon_inst%landuse_grazing_palatability(ft)':'palatability',
        'prt_params%woody(ft)':'woody',
        'call CrownDepth(height,ft,crown_depth)':'call crown_depth_source(height,mode,p1,p2,crown_depth)',
        'call PRTHerbivoryLosses(prt, leaf_organ, grazing_rate)':'call consume(leaf,consumed_by_age,grazing_rate)'}.items():
        grazing=grazing.replace(old,new)
    a=losses.index('             herbivore_consumed_mass =',losses.index('  subroutine PRTHerbivoryLosses'))
    body=losses[a:losses.index('          end do',a)]
    body=body.replace('prt%variables(i_var)%val(i_pos)','leaf(i_pos)').replace(
        'prt%variables(i_var)%herbivory(i_pos)','consumed_by_age(i_pos)')
    a=allometry.index('        select case (allom_dmode)',allometry.index('  subroutine CrownDepth'))
    crown=allometry[a:allometry.index('        case default',a)]+"        case default\nerror stop 'unsupported harness mode'\nend select\n"
    a=physiology.index('            leaf_herbivory * (1._r8 - herbivory_element_use_efficiency)')
    atmosphere=physiology[a:physiology.index('\n',a)].strip().replace('* currentCohort%n','')
    assert 'leaf_herbivory * herbivory_element_use_efficiency' in physiology
    cases=[]
    def case(name,**changes):
        row=dict(name=name,rate=.2,palatability=.5,height=10.,p1=.5,p2=.8,mode=1,
            maximum_height=7.5,npp=1.,lai=1.,land_use=1,woody=0,efficiency=.7)
        row.update(changes);cases.append(row)
    case('nonwoody')
    case('woody_partial',woody=1)
    case('woody_all',woody=1,maximum_height=20.)
    case('woody_none',woody=1,maximum_height=3.)
    case('woody_power',woody=1,mode=2,p1=.8)
    case('zero_rate',rate=0.,woody=1)
    case('zero_npp_noncrop',npp=0.)
    case('negative_npp_noncrop',npp=-1.)
    case('crop_below_lai',land_use=5,lai=.249)
    case('crop_at_lai',land_use=5,lai=.25)
    case('noncrop_low_lai',lai=.1)
    case('all_leaf',rate=2.,efficiency=0.)
    case('excess_loss_no_clipping',rate=2.4,efficiency=1.)
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),itrue=1,cropland=5
integer::woody,land_use_label,mode
real(r8)::rate,palatability,height,p1,p2,landuse_grazing_maxheight,npp_acc,lai,grazing_rate,crown_depth
real(r8)::leaf(3),consumed_by_age(3),prior(3),leaf_herbivory,herbivory_element_use_efficiency
prior=[.1_r8,.2_r8,.3_r8]
'''
    for c in cases:
        values=dict(rate=c['rate'],palatability=c['palatability'],height=c['height'],p1=c['p1'],p2=c['p2'],
            landuse_grazing_maxheight=c['maximum_height'],npp_acc=c['npp'],lai=c['lai'],
            herbivory_element_use_efficiency=c['efficiency'])
        code+='\n'.join(f'{k}={v:.17g}_r8' if '.' in f'{v:.17g}' or 'e' in f'{v:.17g}' else f'{k}={v:.1f}_r8' for k,v in values.items())+'\n'
        code+=f"woody={c['woody']};land_use_label={c['land_use']};mode={c['mode']}\n"
        code+='leaf=[1._r8,2._r8,3._r8];consumed_by_age=prior;crown_depth=-1._r8\n'+grazing
        code+='leaf_herbivory=sum(consumed_by_age-prior)\n'
        code+="write(*,'(10(ES26.17E3,1X))')grazing_rate,crown_depth,leaf,consumed_by_age, &\n"
        code+='leaf_herbivory*herbivory_element_use_efficiency, '+atmosphere+'\n'
    code+='''contains
subroutine consume(leaf,consumed_by_age,mass_fraction)
real(r8),intent(inout)::leaf(3),consumed_by_age(3)
real(r8),intent(in)::mass_fraction
real(r8)::herbivore_consumed_mass
integer::i_pos
do i_pos=1,3
'''+body+'''enddo
end subroutine
subroutine crown_depth_source(height,allom_dmode,p1,p2,crown_depth)
real(r8),intent(in)::height,p1,p2
integer,intent(in)::allom_dmode
real(r8),intent(out)::crown_depth
'''+crown+'end subroutine\nend program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-herbivory-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==len(cases) and all(len(row)==10 for row in rows)
    for c,row in zip(cases,rows):c['expected']=row
    result=dict(scope='Carbon12 leaf branch; supplied crown allometry modes 1/2; additive prior herbivory; per-individual litter/atmosphere split, no soil chemistry routing',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES},
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases)
    output=ROOT/'gpu_ctsm/fixtures/herbivory_reference.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled herbivory cases to {output}')


if __name__=='__main__':main()
