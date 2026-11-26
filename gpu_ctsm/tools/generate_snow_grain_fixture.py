"""Compile unchanged SnowAge_grain loop and FreshSnowRadius branches."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
import numpy as np
import xarray as xr
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SnowSnicarMod.F90'


def main():
    source=SOURCE.read_text()
    a=source.index('         cdz(snl_top:snl_btm)=')
    loop=source[a:source.index('      ! Special case: snow on ground',a)]
    # Remove only the enclosing column-loop closure; one column in harness.
    loop=loop[:loop.rindex('      enddo')]
    a=source.index('       if ( params_inst%fresh_snw_rds_max <=')
    fresh=source[a:source.index('    end associate',a)]
    cases=[]
    for radii,temps,depth,liq,ice,refreeze,snow,air,frac,dt in [
        ([54.],[260.],[.1],[0.],[20.],[0.],0.,260.,1.,1800.),
        ([100.,250.],[255.,265.],[.05,.1],[1.,3.],[9.,27.],[.001,.002],.001,268.,.5,1800.),
        ([20.],[225.5],[.2],[2.],[18.],[.02],.03,280.,1.,3600.),
        ([1499.],[273.],[.01],[.5],[.5],[0.],0.,240.,.2,86400.),
        ([80.,90.,100.],[220.,250.,270.],[.05,.1,.15],[0.,0.,0.],[2.,10.,30.],[0.,0.,0.],-.001,250.,1.,1800.)]:
        cases.append(dict(radius=radii,temperature=temps,thickness=depth,liquid=liq,ice=ice,
            refreeze_rate=refreeze,snowfall_rate=snow,air_temperature=air,snow_fraction=frac,dt=dt,
            soil_temperature=272.,soil_thickness=.02))
    params=dict(minimum=54.,fresh_maximum=100.,refrozen=1000.,growth_scale=1.,wet_coefficient=4.22e-13)
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),c_idx=1,idx_T_min=1,idx_T_max=11,idx_Tgrd_min=1,idx_Tgrd_max=31,idx_rhos_min=1,idx_rhos_max=8
real(r8),parameter::secsphr=3600._r8,SHR_CONST_PI=3.14159265358979323846_r8,snw_rds_max=1500._r8
integer::i,snl_top,snl_btm,T_idx,Tgrd_idx,rhos_idx
real(r8)::cdz(-4:0),dz(1,-4:1),t_soisno(1,-4:1),h2osoi_liq(1,-4:0),h2osoi_ice(1,-4:0),snw_rds(1,-4:0)
real(r8)::dTdz(1,-4:0),qflx_snofrz_lyr(1,-4:0),qflx_snow_grnd_col(1),frac_sno_fluxes(1)
real(r8)::snowage_tau(8,31,11),snowage_kappa(8,31,11),snowage_drdt0(8,31,11)
real(r8)::t_snotop,t_snobtm,rhos,bst_tau,bst_kappa,bst_drdt0,dr_fresh,dr,dtime,frc_liq,dr_wet,newsnow,refrzsnow,frc_refrz,frc_newsnow,frc_oldsnow,snw_rds_fresh,h2osno_lyr
real(r8)::snot_top(1),dTdz_top(1),snw_rds_top(1),sno_liq_top(1),atm2lnd_inst,air
 type parameters
 real(r8)::snw_rds_min=54._r8,fresh_snw_rds_max=100._r8,snw_rds_refrz=1000._r8,xdrdt=1._r8,C2_liq_Brun89=4.22e-13_r8
 end type
 type(parameters)::params_inst
open(10,file='tau.txt');read(10,*)snowage_tau;close(10)
open(10,file='kappa.txt');read(10,*)snowage_kappa;close(10)
open(10,file='drdsdt0.txt');read(10,*)snowage_drdt0;close(10)
'''
    for case in cases:
        n=len(case['radius']);top=1-n
        program+=f'snl_top={top}\nsnl_btm=0\ndz=1; t_soisno=260; h2osoi_liq=0;h2osoi_ice=1;snw_rds=54;qflx_snofrz_lyr=0\n'
        for key,name in [('radius','snw_rds'),('temperature','t_soisno'),('thickness','dz'),('liquid','h2osoi_liq'),('ice','h2osoi_ice'),('refreeze_rate','qflx_snofrz_lyr')]:
            program+=f'{name}(1,{top}:0)=['+','.join(f'{v:.17e}_r8' for v in case[key])+']\n'
        for key,name in [('soil_temperature','t_soisno(1,1)'),('soil_thickness','dz(1,1)'),('snow_fraction','frac_sno_fluxes(1)'),('dt','dtime'),('snowfall_rate','qflx_snow_grnd_col(1)'),('air_temperature','air')]:
            program+=f'{name}={case[key]:.17e}_r8\n'
        program+=loop+"write(*,'(*(ES26.17E3,1X))')snw_rds(1,snl_top:0),dTdz(1,snl_top:0)\n"
    program+='''contains
real(r8) function FreshSnowRadius(c_idx,atm2lnd_inst)
integer::c_idx
real(r8)::atm2lnd_inst,forc_t(1),gs_max,gs_min
real(r8),parameter::tmin=243.15_r8,tmax=273.15_r8
forc_t=air
'''+fresh+'end function\nend program\n'
    asset=ROOT/'gpu_ctsm/data/model_reference/snicardata/snicar_drdt_bst_fit_60_c070416.nc'
    with tempfile.TemporaryDirectory(prefix='ctsm-grains-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        with xr.open_dataset(asset) as ds:
            for name in ('tau','kappa','drdsdt0'):
                v=ds[name].transpose('sno_dns','dTdz','T').values.flatten(order='F')
                (build/f'{name}.txt').write_text(' '.join(f'{x:.17e}' for x in v))
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'fixture')],cwd=build,text=True).splitlines()
    for case,row in zip(cases,rows,strict=True):
        v=[float(x) for x in row.split()];n=len(case['radius'])
        case['expected']=dict(radius=v[:n],temperature_gradient=v[n:])
    out=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        aging_asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary='Unchanged resolved snow aging loop and fresh-radius branches; harness supplies one column, tables and explicit test parameters, not claimed source defaults.'),parameters=params,cases=cases)
    path=ROOT/'gpu_ctsm/fixtures/snow_grain_reference.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(path)


if __name__=='__main__':main()
