"""Compile source low-ice elimination and pack-collapse stages unchanged."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SnowHydrologyMod.F90'


def main():
    source=SOURCE.read_text();start=source.index('  subroutine CombineSnowLayers(')
    a=source.index('    ! The following loop is NOT VECTORIZED',start)
    body=source[a:source.index('    ! Check the snow depth - snow layers combined',a)]
    species=('mss_bcphi','mss_bcpho','mss_ocphi','mss_ocpho','mss_dst1','mss_dst2','mss_dst3','mss_dst4')
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlevsno=5,num_snowc=1,istsoil=1,istdlak=2,istcrop=4
integer::fc,c,i,j,l,wi,filter_snowc(1)=[1],snl(1),msn_old(1),ltype(1)
logical::urbpoi(1)=.false.
real(r8),target::h2osoi_liq_bulk(1,-4:1),h2osoi_ice_bulk(1,-4:1),h2osno_no_layers_bulk(1)
real(r8)::dz(1,-4:1),t_soisno(1,-4:1),snw_rds(1,-4:1),frac_sno_fluxes(1),frac_sno_albedo(1),int_snow(1)
real(r8)::snow_depth(1),h2osno_total(1),zwice(1,1),zwliq(1,1),dzmin(5),lsadz,dtime=1800._r8
type column_type
integer::landunit(1)=[1]
end type
type(column_type)::col
type state_type
real(r8),pointer::h2osoi_liq_col(:,:),h2osoi_ice_col(:,:),h2osno_no_layers_col(:)
end type
type flux_type
real(r8)::qflx_sl_top_soil_col(1)
end type
type water_element
type(state_type)::waterstate_inst
type(flux_type)::waterflux_inst
end type
type water_type
integer::bulk_and_tracers_beg=1,bulk_and_tracers_end=1,tracers_beg=2,tracers_end=1
type(water_element)::bulk_and_tracers(1)
end type
type(water_type)::water_inst
'''
    for name in species:program+=f'real(r8)::{name}(1,-4:1)\n'
    program+='water_inst%bulk_and_tracers(1)%waterstate_inst%h2osoi_liq_col=>h2osoi_liq_bulk\nwater_inst%bulk_and_tracers(1)%waterstate_inst%h2osoi_ice_col=>h2osoi_ice_bulk\nwater_inst%bulk_and_tracers(1)%waterstate_inst%h2osno_no_layers_col=>h2osno_no_layers_bulk\n'
    cases=[]
    configurations=[([.005,5.],[1.,1.],[.01,.1],True,False,0.),
        ([5.,.01,10.],[1.,2.,1.],[.02,.01,.1],True,False,0.),
        ([5.,.005],[1.,2.],[.1,.01],True,False,0.),
        ([.005,.005],[1.,1.],[.01,.01],True,False,0.),
        ([2.],[0.],[.005],True,False,0.),([2.],[0.],[.1],True,False,0.),
        ([2.],[0.],[.01],True,False,0.),([2.],[0.],[.02],False,True,.02),
        ([2.],[0.],[.1],False,True,.02),([.005],[1.],[.01],False,False,0.),
        ([.005,.005,5.],[1.,1.,1.],[.01,.01,.1],True,False,0.),
        ([0.,5.],[0.,1.],[0.,.1],True,False,0.),([0.],[0.],[0.],True,False,0.)]
    for ice,liquid,depths,receiver,lake,offset in configurations:
        n=len(depths);state=dict(depth=depths,liquid=liquid,ice=ice,
            temperature=[260.+3*k for k in range(n)],radius=[50.+200*k for k in range(n)],
            aerosol=[[1e-8*(k+1)*(s+1) for s in range(8)] for k in range(n)],active=[True]*n)
        for key in ('depth','liquid','ice','temperature','radius'):state[key]+=[0.]*(5-n)
        state['active']+=[False]*(5-n);state['aerosol']+=[[0.]*8 for _ in range(5-n)]
        case=dict(state=state,minimum_depth=.01,soil_receiver=receiver,lake=lake,lake_offset=offset);cases.append(case)
        fraction=1. if lake else .4
        program+=f'snl=-{n};msn_old=snl\nltype={1 if receiver else 2 if lake else 3}\nfrac_sno_fluxes={fraction:.17e}_r8\nfrac_sno_albedo=frac_sno_fluxes;int_snow=100;h2osno_no_layers_bulk=0\ndzmin=.01_r8\nlsadz={offset:.17e}_r8\n'
        for name,key in [('h2osoi_liq_bulk','liquid'),('h2osoi_ice_bulk','ice'),('t_soisno','temperature'),('dz','depth'),('snw_rds','radius')]:
            values=state[key][:n]
            if key=='depth':values=[v/fraction for v in values]
            fixed=[0.]*(5-n)+values+[0.]
            program+=f'{name}(1,:)=['+','.join(f'{x:.17e}_r8' for x in fixed)+']\n'
        for s,name in enumerate(species):
            fixed=[0.]*(5-n)+[row[s] for row in state['aerosol'][:n]]+[0.]
            program+=f'{name}(1,:)=['+','.join(f'{x:.17e}_r8' for x in fixed)+']\n'
        program+=body+"write(*,'(*(ES26.17E3,1X))')real(-snl(1),r8),h2osoi_liq_bulk(1,-4:0),h2osoi_ice_bulk(1,-4:0),t_soisno(1,-4:0), &\n dz(1,-4:0),snw_rds(1,-4:0), &\n"
        program+=','.join(f'{name}(1,-4:0)' for name in species)+', &\n h2osoi_liq_bulk(1,1),h2osoi_ice_bulk(1,1),h2osno_no_layers_bulk(1),snow_depth(1)\n'
    program+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-snow-remove-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'fixture')],cwd=build,text=True).splitlines()
    for case,row in zip(cases,rows,strict=True):
        v=[float(x) for x in row.split()];n=int(v[0]);values=np.asarray(v[1:]);fraction=1. if case['lake'] else .4
        def prefix(v):return (v[5-n:].tolist() if n else [])+[0.]*(5-n)
        result={key:prefix(values[5*k:5*k+5]*(fraction if key=='depth' else 1.)) for k,key in enumerate(('liquid','ice','temperature','depth','radius'))}
        aer=values[25:65].reshape(8,5).T
        result.update(aerosol=np.concatenate((aer[5-n:] if n else np.empty((0,8)),np.zeros((5-n,8))),axis=0).tolist(),active=[i<n for i in range(5)])
        case['expected']=dict(state=result,soil_liquid=values[65],soil_ice=values[66],unresolved_ice=values[67],
            unresolved_depth=values[68]*fraction if values[67]>0 else 0.)
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary='Unchanged low-ice elimination and pack-collapse source loops; bulk array aliases, explicit landunit/fraction inputs; excludes thin merging, division and receiver heat equilibration.'),cases=cases)
    path=ROOT/'gpu_ctsm/fixtures/snow_removal_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
