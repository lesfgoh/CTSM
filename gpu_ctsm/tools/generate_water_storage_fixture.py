"""Compile original selected nonurban water-mass and TWS accumulation blocks."""
import hashlib,json,re,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/TotalWaterAndHeatMod.F90'
LND=ROOT/'src/main/lnd2atmMod.F90'
COLD=ROOT/'src/biogeophys/WaterDiagnosticType.F90'


def main():
    text=SOURCE.read_text();a=text.index('    do fc = 1, num_nolakec',text.index('subroutine ComputeLiqIceMassNonLake'))
    initial=text[a:text.index('    call p2c',a)]
    a=text.index('    do fc = 1, num_nolakec',text.index('snocan_col(bounds%begc:bounds%endc))',a))
    stores=text[a:text.index('    ! Soil water content',a)]
    a=text.index('    do j = 1, nlevmaxurbgrnd',text.index('subroutine AccumulateSoilLiqIceMassNonLake'))
    soil=text[a:text.index('    end associate',a)]
    lnd=LND.read_text();a=re.search(r'    do g = bounds%begg,\s*bounds%endg',lnd[lnd.index('    ! calculate total water storage for history files'):]).start()+lnd.index('    ! calculate total water storage for history files')
    river=lnd[a:lnd.index('  end subroutine lnd2atm',a)]
    river=river.replace('water_inst%waterdiagnosticbulk_inst%tws_grc','tws').replace('water_inst%wateratm2lndbulk_inst%volr_grc','volr')
    cases=[]
    def case(name,**kw):
        c=dict(name=name,canopy_liquid=.4,canopy_snow=.2,plant_water=.3,unresolved_snow=.1,
            snow_liquid=[1.,2.],snow_ice=[3.,4.],snow_layers=2,aquifer=5100.,aquifer_baseline=5000.,hydrologically_active=True,
            surface_water=5.,soil_liquid=[10.,20.,30.],soil_ice=[1.,2.,3.],excess_ice=[.1,.2,.3],river_volume=2000.,grid_area_km2=2.)
        c.update(kw);cases.append(c)
    case('all_soil_stores')
    case('fixed_aquifer_baseline_cancels',aquifer=5000.)
    case('negative_net_aquifer',aquifer=0.)
    case('inactive_aquifer_ignored',aquifer=4000.,hydrologically_active=False)
    case('no_resolved_snow',snow_layers=0,unresolved_snow=10.)
    case('one_resolved_snow_layer',snow_layers=1)
    case('plant_water_disabled',plant_water=0.)
    case('deep_soil_excess_ice',excess_ice=[0.,0.,100.])
    case('no_river',river_volume=0.)
    real=lambda v:f'{float(v):.17e}_r8'
    arr=lambda vs:'['+','.join(real(v) for v in vs)+']'
    code='''program ref
implicit none
integer,parameter::r8=kind(1.d0),num_nolakec=1,num_c=1,nlevgrnd=3,nlevmaxurbgrnd=3,nlevurb=2
integer,parameter::icol_sunwall=1,icol_shadewall=2,icol_roof=3,icol_road_imperv=4
integer::c,j,g,fc,filter_nolakec(1)=[1],filter_c(1)=[1]
logical::has_h2o
type column_type
integer::itype(1)=[9]
logical::hydrologically_active(1)
end type
type grid_type
real(r8)::area(1)
end type
type bounds_type
integer::begg=1,endg=1
end type
type(column_type)::col
type(grid_type)::grc
type(bounds_type)::bounds
integer::snl(1)
real(r8)::liquid_mass(1),ice_mass(1),liqcan_col(1),snocan_col(1),total_plant_stored_h2o(1),h2osno_no_layers(1),wa(1),aquifer_water_baseline,h2osfc(1)
type diagnostic_type
real(r8)::tws_grc(1)
end type
type(diagnostic_type)::this
integer,parameter::begg=1,endg=1
real(r8),parameter::spval=1.e36_r8
real(r8)::h2osoi_liq(1,-1:3),h2osoi_ice(1,-1:3),excess_ice(1,3),tws(1),volr(1)
'''
    cold_line=next(line for line in COLD.read_text().splitlines() if 'this%tws_grc(begg:endg) = spval' in line)
    code+=cold_line+'\nwrite(*,*) this%tws_grc\n'
    for c in cases:
        for lhs,key in [('liqcan_col','canopy_liquid'),('snocan_col','canopy_snow'),('total_plant_stored_h2o','plant_water'),('h2osno_no_layers','unresolved_snow'),
            ('wa','aquifer'),('aquifer_water_baseline','aquifer_baseline'),('h2osfc','surface_water'),('volr','river_volume'),('grc%area','grid_area_km2')]:code+=lhs+'='+real(c[key])+'\n'
        for lhs,key in [('h2osoi_liq(1,-1:0)','snow_liquid'),('h2osoi_ice(1,-1:0)','snow_ice'),('h2osoi_liq(1,1:3)','soil_liquid'),('h2osoi_ice(1,1:3)','soil_ice'),('excess_ice(1,:)','excess_ice')]:code+=lhs+'='+arr(c[key])+'\n'
        code+=f'snl={-c["snow_layers"]}\ncol%hydrologically_active='+('.true.' if c['hydrologically_active'] else '.false.')+'\n'+initial+'\n'+stores+'\n'+soil+'\ntws=liquid_mass+ice_mass\n'+river+'\nwrite(*,*) liquid_mass,ice_mass,tws\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==len(cases)+1
    cold_tws=float(rows[0]);rows=rows[1:]
    for c,row in zip(cases,rows):c['expected']=[float(x) for x in row.split()]
    path=ROOT/'gpu_ctsm/fixtures/water_storage_reference.json'
    path.write_text(json.dumps(dict(scope='Native nonurban/nonlake source accumulation and river-volume TWS conversion; canopy column averages explicit, no dynamic-landunit baseline subtraction',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,LND,COLD)},cold_tws=cold_tws,cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled water-storage cases to {path}')


if __name__=='__main__':main()
