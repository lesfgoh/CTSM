"""Compile source Mie selection, shape correction and aerosol mixing loops.

Table loading and host wrappers are harness code. Successful optical equations
and constants are extracted unchanged; source fatal-error reporting is stubbed.
"""
import hashlib,json,subprocess,tempfile
from pathlib import Path
import numpy as np
import xarray as xr
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SnowSnicarMod.F90'


def main(radiative_transfer=False):
    source=SOURCE.read_text()
    a=source.index('    ! variables used for nonspherical snow grain treatment')
    declarations=source[a:source.index('    ! unit conversions',a)]
    a=source.index('                  ! Spherical snow: single-scatter')
    body=source[a:source.index('                  ! DELTA transformations',a)]
    a=source.index('    real(r8):: trndir(')
    solver_declarations=source[a:source.index('    ! variables used for nonspherical',a)]
    a=source.index('                 snl_btm_itf = snl_btm + 1')
    solver=source[a:source.index('                 ! Absorbed flux in each layer',a)]
    a=source.index('                  if (DELTA == 1) then')
    delta=source[a:source.index('                 !--------------------------- End of snow',a)]
    a=source.index('            ! Weight output NIR albedo appropriately')
    broadband=source[a:source.index('         ! If snow < minimum_snow',a)]
    interp=source[source.index('   subroutine piecewise_linear_interp1d('):source.index(' end module SnowSnicarMod')]
    species=('bc_hphil','bc_hphob','oc_hphil','oc_hphob','dst1','dst2','dst3','dst4')
    names=[]
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlevsno=5,sno_nbr_aer=8,snicar_numrad_snw=5,iulog=6
integer,parameter::snw_rds_min_tbl=30
real(r8),parameter::kg_kg_to_ppm=1.e6_r8,kg_to_ug=1.e9_r8
character(len=*),parameter::subname='fixture',sourcefile='SnowSnicarMod.F90'
integer::i,j,snl_top,snl_btm,rds_idx,flg_slr_in,bnd_idx
integer::snw_rds_lcl(-4:0)
logical::snicar_snobc_intmix,snicar_snodst_intmix
real(r8)::ss_alb_snw_lcl(-4:0),asm_prm_snw_lcl(-4:0),ext_cff_mss_snw_lcl(-4:0)
real(r8)::ss_alb_aer_lcl(8),asm_prm_aer_lcl(8),ext_cff_mss_aer_lcl(8)
real(r8)::h2osno_liq_lcl(-4:0),h2osno_ice_lcl(-4:0),mss_cnc_aer_lcl(-4:0,8)
real(r8)::L_snw(-4:0),L_aer(-4:0,8),tau_snw(-4:0),tau_aer(-4:0,8),tau(-4:0),omega(-4:0),g(-4:0)
real(r8)::tau_sum,omega_sum,g_sum
'''+declarations+'\n'
    if radiative_transfer:
        program+=solver_declarations+'''
integer,parameter::DELTA=1,c_idx=1,ivis=1,inir=2,default_number_bands=5,high_number_bands=480,nir_bnd_bgn=2,nir_bnd_end=5
real(r8)::tau_star(-4:0),omega_star(-4:0),g_star(-4:0),albsfc(1,2),mu_not,albedo,F_sfc_pls,F_abs(-4:0)
real(r8)::albout_lcl(5),flx_abs_lcl(-4:1,5),albout(1,2),flx_abs(1,-4:1,2),flx_wgt(5),flx_sum
real(r8)::flx_wgt_dir(5),flx_wgt_dif(5)
'''
        names.extend([('flx_wgt_dir','flx_wgt_dir5_mlw',False),('flx_wgt_dif','flx_wgt_dif5_mlw',False)])
    for prefix in ('ss_alb','asm_prm','ext_cff_mss'):
        for stream in ('drc','dfs'):
            name=f'{prefix}_snw_{stream}'; names.append((name,f'{prefix}_ice_pic16_{"dir" if stream=="drc" else "dif"}_mlw',True))
            program+=f'real(r8)::{name}(1471,5)\n'
        for k,speciesname in enumerate(species):
            stem=('bcphob','bcphob','ocphob','ocphob','dust01_sah','dust02_sah','dust03_sah','dust04_sah')[k]
            name=f'{prefix}_{speciesname}';names.append((name,f'{prefix}_{stem}_dif_mlw',False))
            program+=f'real(r8)::{name}(5)\n'
    program+="open(10,file='tables.txt')\n"
    for name,_,_ in names:program+=f'read(10,*){name}\n'
    program+='close(10)\nallocate(wvl_ct(5))\nwvl_ct=[.5_r8,.85_r8,1.1_r8,1.35_r8,3.25_r8]\n'
    program+='g_wvl_ct=(g_wvl(1:7)+g_wvl(2:8))*.5_r8\nbcint_wvl_ct=(bcint_wvl(1:16)+bcint_wvl(2:17))*.5_r8\ndstint_wvl_ct=(dstint_wvl(1:6)+dstint_wvl(2:7))*.5_r8\n'
    cases=[]
    for shape in ('sphere','spheroid','hexagonal_plate','koch_snowflake'):
        for bc,dust in ((False,False),(True,False),(False,True),(True,True)):
            cases.append(dict(shape=shape,bc_internal=bc,dust_internal=dust,shape_factor=0.,aspect_ratio=0.,
                radius=[100.5,1499.4],liquid=[.1,2.],ice=[9.9,18.],
                aerosol_concentration=[[1e-7,2e-8,1e-7,1e-8,2e-6,1e-6,3e-6,1e-6],
                                       [0.,0.,0.,0.,0.,0.,0.,0.]]))
    for shape in ('spheroid','hexagonal_plate','koch_snowflake'):
        cases.append(dict(shape=shape,bc_internal=True,dust_internal=True,shape_factor=.85,aspect_ratio=1.5,
            radius=[30.,1500.],liquid=[0.,0.],ice=[.1,100.],
            aerosol_concentration=[[0.]*8,[1e-5]*8]))
    if radiative_transfer:
        for k,case in enumerate(cases):
            case.update(coszen=(.7,.2,.0001)[k%3],substrate_albedo=[[.17,.29],[.19,.31]])
        cases.append(dict(shape='hexagonal_plate',bc_internal=True,dust_internal=False,
            shape_factor=0.,aspect_ratio=0.,radius=[54.,54.],liquid=[0.,0.],
            ice=[.001,1e-8],aerosol_concentration=[[0.]*8,[0.]*8],coszen=.001,
            substrate_albedo=[[.17,.29],[.19,.31]]))
    for case in cases:
        program+="snl_top=-1;snl_btm=0\nsno_shp='"+case['shape']+"'\n"
        program+=f'sno_fs={case["shape_factor"]:.17e}_r8\nsno_AR={case["aspect_ratio"]:.17e}_r8\n'
        program+=f'snicar_snobc_intmix=.{str(case["bc_internal"]).lower()}.\nsnicar_snodst_intmix=.{str(case["dust_internal"]).lower()}.\n'
        program+='snw_rds_lcl(-1:0)=['+','.join(str(int(np.floor(x+.5))) for x in case['radius'])+']\n'
        for key,name in [('liquid','h2osno_liq_lcl'),('ice','h2osno_ice_lcl')]:
            program+=name+'(-1:0)=['+','.join(f'{x:.17e}_r8' for x in case[key])+']\n'
        program+='do flg_slr_in=1,2\nmss_cnc_aer_lcl=0\n'
        for k,row in enumerate(case['aerosol_concentration']):
            program+=f'mss_cnc_aer_lcl({k-1},:)=['+','.join(f'{x:.17e}_r8' for x in row)+']\n'
        if radiative_transfer:
            program+=f'mu_not=max({case["coszen"]:.17e}_r8,.01_r8)\nexp_min=exp(-argmax)\nflx_abs_lcl=0;flx_abs=0\n'
            program+='if(flg_slr_in==1)then\nalbsfc(1,:)=[.17_r8,.29_r8];flx_wgt=flx_wgt_dir\nelse\nalbsfc(1,:)=[.19_r8,.31_r8];flx_wgt=flx_wgt_dif\nendif\n'
        program+='do bnd_idx=1,5\nif(bnd_idx>=4)mss_cnc_aer_lcl=0\n'+body
        if radiative_transfer:
            program+=delta+'\n'+solver
            program+='do i=snl_top,snl_btm\nF_abs(i)=dftmp(i)-dftmp(i+1)\nenddo\n'
            program+='albout_lcl(bnd_idx)=albedo\nflx_abs_lcl(snl_top:0,bnd_idx)=max(0._r8,F_abs(snl_top:0))\nflx_abs_lcl(1,bnd_idx)=max(0._r8,dftmp(1))\n'
            program+="write(*,'(*(ES26.17E3,1X))')albedo,flx_abs_lcl(-1:1,bnd_idx)\nenddo\n"+broadband
            program+="write(*,'(*(ES26.17E3,1X))')albout(1,:),flx_abs(1,-1:1,1),flx_abs(1,-1:1,2)\nenddo\n"
        else:
            program+="write(*,'(*(ES26.17E3,1X))')tau(-1:0),omega(-1:0),g(-1:0),ss_alb_snw_lcl(-1:0),asm_prm_snw_lcl(-1:0)\nenddo\nenddo\n"
    program+='''contains
function errmsg(file,line) result(message)
character(len=*)::file
integer::line
character(len=1)::message
message=' '
end function
subroutine endrun(msg)
character(len=*)::msg
stop 1
end subroutine
'''+interp+'end program\n'
    asset=ROOT/'gpu_ctsm/data/model_reference/snicardata/snicar_optics_5bnd_c013122.nc'
    with tempfile.TemporaryDirectory(prefix='ctsm-snow-optics-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        with xr.open_dataset(asset) as ds:
            with (build/'tables.txt').open('w') as f:
                for _,key,isice in names:
                    v=ds[key].transpose('radius_um','wvl').values if isice else ds[key].values
                    f.write(' '.join(f'{x:.17e}' for x in v.flatten(order='F'))+'\n')
        subprocess.run(['gfortran','-cpp','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'fixture')],cwd=build,text=True).splitlines()
    if radiative_transfer:
        assert len(rows)==len(cases)*12
        for k,case in enumerate(cases):
            spectra=[];broad=[]
            for stream in range(2):
                offset=k*12+stream*6
                spectra.append([[float(x) for x in row.split()] for row in rows[offset:offset+5]])
                broad.append([float(x) for x in rows[offset+5].split()])
            spectral=np.asarray(spectra);broad=np.asarray(broad)
            case['expected']=dict(spectral_albedo=spectral[:,:,0].tolist(),
                spectral_absorption=np.transpose(spectral[:,:,1:],(2,0,1)).tolist(),
                albedo=broad[:,:2].tolist(),
                absorption=np.transpose(broad[:,2:].reshape(2,2,3),(2,0,1)).tolist())
    else:
        values=np.array([[float(x) for x in row.split()] for row in rows]).reshape(len(cases),2,5,5,2)
        for case,value in zip(cases,values,strict=True):
            case['expected']={name:np.transpose(value[:,:,k,:],(2,0,1)).tolist()
                              for k,name in enumerate(('tau','omega','asymmetry','ice_ssa','ice_asymmetry'))}
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        optics_asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary='Source Mie selection, shape and aerosol mixing loops; harness supplies tables, rounded radius and nonnegative inputs; fatal error reporting stubbed; no RT or host branches.'),cases=cases)
    if radiative_transfer:
        result['metadata']['boundary']='Source optical loops, DELTA=1 solver, five-band broadband and high-SZA equations; resolved snow harness, no original host initialization.'
    path=ROOT/('gpu_ctsm/fixtures/snow_radiation_reference.json' if radiative_transfer else 'gpu_ctsm/fixtures/snow_optics_reference.json')
    path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--radiative-transfer',action='store_true')
    main(parser.parse_args().radiative_transfer)
