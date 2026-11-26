"""Compile selected FluxIntoLitterPools numerical blocks, seed fluxes zero."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/FatesSoilBGCFluxMod.F90'


def main():
    source=SOURCE.read_text();start=source.index('  subroutine FluxIntoLitterPools(')
    def block(a,b):
        pos=source.index(a,start);return source[pos:source.index(b,pos)]
    profile=block('    surface_prof(:) = 0._r8','    ! Loop over the different elements.')
    transfer=block('          area_frac  = currentPatch%area/area','          currentPatch => currentPatch%younger')
    units=block('       do id = 1,nlev_eff_decomp\n          flux_cel_si(id) = days_per_sec','    end do  ! do elements')
    cases=[]
    for name,nd,depth,ids,dz in [('three_layers',3,3,[0,1,2],[.05,.15,.3]),
            ('single_decomp',1,3,[0,0,0],[1.]),('two_active',3,2,[0,1,2],[.1,.2,.4]),
            ('zero_root_index',3,0,[0,1,2],[.1,.2,.4]),
            ('permuted_map',3,3,[2,0,1],[.03,.25,.5]),
            ('deep_thick_profile',3,3,[0,1,2],[.7,1.3,2.])]:
        active=max(depth,1)
        case=dict(name=name,decomp_thickness=dz,decomp_id=ids,max_rooting_index=depth,
            wood_cellulose=.7,wood_lignin=.3,patch_fraction=[.25,.75],fragmented=[])
        for factor in (1.,2.):
            case['fragmented'].append(dict(above_wood=[factor*x for x in [.01,.02,.03,.04]],
                below_wood=[[factor*.001*(1+i*3+j) if j<active else 0. for j in range(3)] for i in range(4)],
                leaf=[factor*x for x in [.003,.004,.005]],
                root=[[factor*.0005*(1+i*3+j) if j<active else 0. for j in range(3)] for i in range(3)]))
        cases.append(case)
    real=lambda x:f'{float(x):.17e}_r8'
    array=lambda x:'['+','.join(real(v) for v in x)+']'
    code='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),ncwd=4,numpft=1,ilabile=1,icellulose=2,ilignin=3
real(r8),parameter::surfprof_exp=10._r8,area=10._r8,days_per_sec=1._r8/86400._r8,g_per_kg=1000._r8
type input_type
real(r8)::dz_decomp_sisl(3)
integer::decomp_id(3)
end type
type patch_type
real(r8)::area
end type
type litter_type
real(r8)::ag_cwd_frag(4),bg_cwd_frag(4,3),leaf_fines_frag(3),root_fines_frag(3,3)
real(r8)::seed_decay(1),seed_germ_decay(1)
end type
type pft_type
real(r8)::lf_flab(1),lf_fcel(1),lf_flig(1)
end type
type(input_type)::bc_in
type(patch_type)::currentPatch
type(litter_type)::litt
type(pft_type)::EDPftvarcon_inst
real(r8)::surface_prof(3),surface_prof_tot,z_decomp,area_frac,ED_val_cwd_fcel,ED_val_cwd_flig
real(r8)::flux_lab_si(3),flux_cel_si(3),flux_lig_si(3)
integer::nlev_eff_soil,nlev_eff_decomp,ic,id,j,ipft
'''
    for c in cases:
        nd=len(c['decomp_thickness']);depth=max(c['max_rooting_index'],1);neff=min(nd,depth)
        code+=f'nlev_eff_soil={depth}\nnlev_eff_decomp={neff}\n'
        code+='bc_in%dz_decomp_sisl='+array(c['decomp_thickness']+[1.]*(3-nd))+'\n'
        code+='bc_in%decomp_id=['+','.join(str(v+1) for v in c['decomp_id'])+']\n'
        code+=profile+'flux_lab_si=0._r8\nflux_cel_si=0._r8\nflux_lig_si=0._r8\n'
        code+='ED_val_cwd_fcel='+real(c['wood_cellulose'])+'\nED_val_cwd_flig='+real(c['wood_lignin'])+'\n'
        code+='litt%seed_decay=0._r8\nlitt%seed_germ_decay=0._r8\n'
        code+='EDPftvarcon_inst%lf_flab=.4_r8\nEDPftvarcon_inst%lf_fcel=.35_r8\nEDPftvarcon_inst%lf_flig=.25_r8\n'
        for fraction,p in zip(c['patch_fraction'],c['fragmented']):
            code+='currentPatch%area='+real(fraction*10.)+'\n'
            for key,field in [('above_wood','ag_cwd_frag'),('below_wood','bg_cwd_frag'),('leaf','leaf_fines_frag'),('root','root_fines_frag')]:
                values=p[key]
                if isinstance(values[0],list):
                    code+=''.join(f'litt%{field}({i+1},:)={array(row)}\n' for i,row in enumerate(values))
                else:code+=f'litt%{field}={array(values)}\n'
            code+=transfer
        code+=units
        code+=f"write(*,'(*(ES26.17E3,1X))')surface_prof(1:{nd}),flux_lab_si(1:{nd}),flux_cel_si(1:{nd}),flux_lig_si(1:{nd})\n"
    code+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-soil-litter-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==len(cases)
    for c,row in zip(cases,rows):
        n=len(c['decomp_thickness']);assert len(row)==4*n
        c['expected']=dict(profile=row[:n],flux=[row[n:2*n],row[2*n:3*n],row[3*n:]])
    path=ROOT/'gpu_ctsm/fixtures/soil_litter_reference.json'
    path.write_text(json.dumps(dict(scope='Extracted FluxIntoLitterPools profile, CWD/fine chemical mapping, depth remap, patch area weights and units; zero seed flux, no efflux or MIMICS diagnostics',
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled soil litter cases to {path}')


if __name__=='__main__':main()
