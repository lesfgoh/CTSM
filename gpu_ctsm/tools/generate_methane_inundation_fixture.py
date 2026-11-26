"""Compile native runoff/snow/redox memory and physical/virtual CH4 remapping."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeochem/ch4Mod.F90'


def main():
    text=SOURCE.read_text();a=text.index('      ! Save finundated before, and calculate lagged surface runoff')
    runoff=text[a:text.index('      ! Caulculate finundated',a)]
    a=text.index('      ! Calculate finundated before snow and lagged version')
    rest=text[a:text.index('      !!!! Begin biochemistry',a)]
    cases=[]
    def case(name,**kw):
        c=dict(name=name,fraction=.2,pre_snow=.2,lagged_fraction=.1,lagged_runoff=.001,first_step=False,
            diagnosed_fraction=.6,snow_depth=0.,runoff=.002,latitude=9.,timestep=1800.,runoff_timescale=30.*86400.,
            high_latitude_factor=2.,redox_timescale=10.*86400.,unsaturated=[1.,2.,3.],saturated=[10.,20.,30.],
            dry_surface=4.,wet_surface=40.,dry_thickness=.13,wet_thickness=.02)
        c.update(kw);cases.append(c)
    case('rising_inundation')
    case('falling_inundation',fraction=.6,diagnosed_fraction=.2)
    case('unchanged',diagnosed_fraction=.2)
    case('all_inundated',diagnosed_fraction=1.)
    case('all_dry',diagnosed_fraction=0.)
    case('from_all_dry',fraction=0.,diagnosed_fraction=.4)
    case('from_all_wet',fraction=1.,diagnosed_fraction=.4)
    case('first_step_skips_mixing',first_step=True)
    case('snow_retains_last_snow_free',snow_depth=.1,pre_snow=.3)
    case('snow_free_fraction_clamped_high',diagnosed_fraction=1.2)
    case('snow_free_fraction_clamped_low',diagnosed_fraction=-.2)
    case('latitude_at_northern_threshold',latitude=45.)
    case('southern_high_latitude_uses_low_latitude_lag',latitude=-70.)
    case('instant_surface_redox',redox_timescale=0.)
    real=lambda v:f'{float(v):.17e}_r8'
    arr=lambda vs:'['+','.join(real(v) for v in vs)+']'
    code='''program reference
implicit none
integer,parameter::r8=kind(1.d0),nlevsoi=3,num_soilc=1
real(r8),parameter::secspday=86400._r8
integer::j,c,g,fc,filter_soilc(1)=[1]
type column_type
integer::gridcell(1)=[1]
end type
type grid_type
real(r8)::latdeg(1)
end type
type(column_type)::col
type(grid_type)::grc
real(r8)::finundated(1),fsat_bef(1),finundated_pre_snow(1),finundated_lag(1),qflx_surf_lag(1),qflx_surf(1),snow_depth(1)
real(r8)::qflxlagd,qflxlags,highlatfact,dtime,redoxlags,dfsat,ch4_dfsat_flux(1)
real(r8)::conc_ch4_unsat(1,3),conc_ch4_sat(1,3),surface_layer_conc_ch4_unsat(1),surface_layer_conc_ch4_sat(1)
real(r8)::surface_layer_thickness_unsat(1),surface_layer_thickness_sat(1)
logical::ch4_first_time_grc(1)
'''
    for c in cases:
        for lhs,key in [('finundated','fraction'),('finundated_pre_snow','pre_snow'),('finundated_lag','lagged_fraction'),('qflx_surf_lag','lagged_runoff'),
            ('qflx_surf','runoff'),('snow_depth','snow_depth'),('grc%latdeg','latitude'),('dtime','timestep'),('redoxlags','redox_timescale'),
            ('highlatfact','high_latitude_factor'),('surface_layer_conc_ch4_unsat','dry_surface'),('surface_layer_conc_ch4_sat','wet_surface'),
            ('surface_layer_thickness_unsat','dry_thickness'),('surface_layer_thickness_sat','wet_thickness')]:code+=lhs+'='+real(c[key])+'\n'
        code+='qflxlagd='+real(c['runoff_timescale']/86400.)+'\n'
        code+='ch4_first_time_grc='+('.true.' if c['first_step'] else '.false.')+'\n'
        code+='conc_ch4_unsat(1,:)='+arr(c['unsaturated'])+'\nconc_ch4_sat(1,:)='+arr(c['saturated'])+'\n'
        code+=runoff+'\nfinundated='+real(c['diagnosed_fraction'])+'\n'+rest+'\n'
        for name in ['finundated','finundated_pre_snow','finundated_lag','qflx_surf_lag','conc_ch4_unsat','conc_ch4_sat',
            'surface_layer_conc_ch4_unsat','surface_layer_conc_ch4_sat']:code+='write(*,*) '+name+'\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==8*len(cases)
    for i,c in enumerate(cases):c['expected']={key:[float(v) for v in rows[8*i+k].split()] for k,key in enumerate([
        'fraction','pre_snow','lagged_fraction','lagged_runoff','unsaturated','saturated','dry_surface','wet_surface'])}
    path=ROOT/'gpu_ctsm/fixtures/methane_inundation_reference.json'
    path.write_text(json.dumps(dict(scope='Native runoff/snow/redox memory and physical/unequal-virtual-layer CH4 remapping; inundation diagnosis producer explicit boundary',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(SOURCE.relative_to(ROOT)):hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled inundation cases to {path}')


if __name__=='__main__':main()
