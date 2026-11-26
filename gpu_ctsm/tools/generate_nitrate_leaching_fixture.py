"""Extract selected complete leaching body and native state update into Fortran."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/soilbiogeochem/SoilBiogeochemNLeachingMod.F90'
UPDATE=ROOT/'src/biogeochem/CNNStateUpdate3Mod.F90'


def main():
    text=SOURCE.read_text();start=text.index('      ! calculate the total soil water')
    body=text[start:text.index('    end associate',start)]
    update=UPDATE.read_text();start=update.index('      do j = 1, nlevdecomp')
    update=update[start:update.index('    end associate',start)]
    update=update.replace('num_soilc','num_bgc_soilc').replace('filter_soilc','filter_bgc_soilc')
    mapping={'ns_soil%sminn_vr_col':'sminn_vr','ns_soil%smin_no3_vr_col':'smin_no3_vr',
        'ns_soil%smin_nh4_vr_col':'smin_nh4_vr','nf_soil%sminn_leached_vr_col':'sminn_leached_vr',
        'nf_soil%smin_no3_leached_vr_col':'smin_no3_leached_vr','nf_soil%smin_no3_runoff_vr_col':'smin_no3_runoff_vr'}
    for old,new in mapping.items():update=update.replace(old,new)
    cases=[]
    def case(name,**kw):
        c=dict(name=name,nitrate=[.3,.6,.9],ammonium=[.1,.2,.3],liquid=[5.,20.,40.,100.],
            interfaces=[0.,.02,.08,.3,1.],thickness=[.02,.06,.22,.7],drainage=.002,surface_runoff=.001,
            soluble_fraction=.4,timestep=1800.,allow_roundoff=False,movement=False,movement_leaching=[0.,0.,0.]);c.update(kw);cases.append(c)
    case('ordinary')
    case('zero_outflow',drainage=0.,surface_runoff=0.)
    case('negative_drainage',drainage=-.002)
    case('negative_runoff',surface_runoff=-.001)
    case('strong_drainage',drainage=1.)
    case('strong_runoff',surface_runoff=1.)
    case('competing_capped_exports',drainage=1.,surface_runoff=1.)
    case('insoluble',soluble_fraction=0.)
    case('fully_soluble',soluble_fraction=1.)
    case('dry_partial_layer',liquid=[5.,0.,40.,100.])
    case('dry_top_layer',liquid=[0.,20.,40.,100.])
    case('surface_edge_exact_binary32',interfaces=[0.,.05000000074505806,.1,.3,1.],thickness=[.05000000074505806,.049999999254941945,.2,.7])
    case('first_layer_spans_mixing_depth',interfaces=[0.,.1,.2,.4,1.],thickness=[.1,.1,.2,.6])
    case('deep_physical_water',liquid=[5.,20.,40.,1000.])
    case('supplied_movement_flux',movement=True,movement_leaching=[0.,0.,.0001])
    case('tiny_nitrate',nitrate=[1e-20,1e-15,1e-10])
    case('tiny_negative_nitrate_roundoff',nitrate=[-1e-13,.6,.9],allow_roundoff=True)
    real=lambda x:f'{float(x):.17e}_r8'
    arr=lambda xs:'['+','.join(real(x) for x in xs)+']'
    code='''program reference
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=4,nlevdecomp=3,num_bgc_soilc=1
logical,parameter::use_nitrif_denitrif=.true.
logical::use_nvmovement
type bounds_type
integer::begc=1,endc=1
end type
type column_type
real(r8)::dz(1,4)
end type
type(bounds_type)::bounds
type(column_type)::col
integer::j,c,fc,filter_bgc_soilc(1)=[1]
real(r8)::dt,sf,sf_no3,disn_conc
real(r8),parameter::depth_runoff_Nloss=0.05
real(r8)::h2osoi_liq(1,4),zisoi(0:4),tot_water(1),surface_water(1),drain_tot(1),qflx_drain(1),qflx_surf(1)
real(r8)::sminn_vr(1,3),smin_nh4_vr(1,3),smin_no3_vr(1,3),sminn_leached_vr(1,3),smin_no3_leached_vr(1,3),smin_no3_runoff_vr(1,3)
'''
    for c in cases:
        code+=f'\n! {c["name"]}\n'
        for lhs,values in [('h2osoi_liq(1,:)',c['liquid']),('zisoi',c['interfaces']),('col%dz(1,:)',c['thickness']),
                ('smin_no3_vr(1,:)',c['nitrate']),('smin_nh4_vr(1,:)',c['ammonium']),('smin_no3_leached_vr(1,:)',c['movement_leaching'])]:
            code+=lhs+'='+arr(values)+'\n'
        code+=f'sf_no3={real(c["soluble_fraction"])}\ndt={real(c["timestep"])}\nqflx_drain={real(c["drainage"])}\nqflx_surf={real(c["surface_runoff"])}\n'
        code+='use_nvmovement='+('.true.' if c['movement'] else '.false.')+'\n'
        code+=body+'\nwrite(*,*) tot_water,surface_water\nwrite(*,*) smin_no3_leached_vr\nwrite(*,*) smin_no3_runoff_vr\n'+update+'\nwrite(*,*) smin_no3_vr\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        source=Path(td)/'reference.f90';source.write_text(code);exe=Path(td)/'reference'
        subprocess.run(['gfortran','-ffree-line-length-none','-O0',str(source),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==4*len(cases)
    for k,c in enumerate(cases):
        c['expected']={key:[float(v) for v in rows[4*k+i].split()] for i,key in enumerate(['water','drainage','runoff','nitrate'])}
    path=ROOT/'gpu_ctsm/fixtures/nitrate_leaching_reference.json'
    path.write_text(json.dumps(dict(scope='Complete split-mineral-N leaching body and native NStateUpdateLeaching with type/data adapters',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,UPDATE)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled cases to {path}')


if __name__=='__main__':main()
