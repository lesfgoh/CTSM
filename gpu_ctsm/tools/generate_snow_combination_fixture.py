"""Compile source thin-layer merge stage, with bulk-array pointer aliases."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SnowHydrologyMod.F90'


def main():
    source=SOURCE.read_text();a=source.index('    ! Check the snow depth - snow layers combined')
    body=source[a:source.index('    ! Reset the node depth',a)]
    a=source.index('    dzc = dz+dz2');combo=source[a:source.index('  end subroutine Combo',a)]
    species=('mss_bcphi','mss_bcpho','mss_ocphi','mss_ocpho','mss_dst1','mss_dst2','mss_dst3','mss_dst4')
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),num_snowc=1
real(r8),parameter::tfrz=273.15_r8,cpice=2117.27_r8,cpliq=4188._r8,hfus=333700._r8
integer::fc,c,i,j,k,l,neibor,wi,filter_snowc(1)=[1],snl(1),msn_old(1),mssi(1)
real(r8),target::h2osoi_liq_bulk(1,-4:0),h2osoi_ice_bulk(1,-4:0)
real(r8)::dz(1,-4:0),t_soisno(1,-4:0),snw_rds(1,-4:0),frac_sno_fluxes(1),dzminloc(5)
type state_type
real(r8),pointer::h2osoi_liq_col(:,:),h2osoi_ice_col(:,:)
end type
type water_element
type(state_type)::waterstate_inst
end type
type water_type
integer::bulk_and_tracers_beg=1,bulk_and_tracers_end=1,tracers_beg=2,tracers_end=1
type(water_element)::bulk_and_tracers(1)
end type
type(water_type)::water_inst
'''
    for name in species:program+=f'real(r8)::{name}(1,-4:0)\n'
    program+='water_inst%bulk_and_tracers(1)%waterstate_inst%h2osoi_liq_col=>h2osoi_liq_bulk\nwater_inst%bulk_and_tracers(1)%waterstate_inst%h2osoi_ice_col=>h2osoi_ice_bulk\n'
    cases=[]
    for depths,ice,offset in [([.02,.08,.2],[5.,15.,40.],0.),([.005,.08,.2],[1.,15.,40.],0.),
        ([.02,.005,.2],[5.,1.,40.],0.),([.02,.08,.005],[5.,15.,1.],0.),
        ([.02,.2,.2],[5.,1.,40.],0.),([.005,.005,.005,.005],[1.,1.,1.,1.],0.),
        ([.04,.005,.04],[8.,1.,8.],0.),([.02,.08,.2],[5.,15.,40.],.02),
        ([.02],[5.],0.)]:
        n=len(depths);state=dict(depth=depths,liquid=[.5*(k+1) for k in range(n)],ice=ice,
            temperature=[260.+3*k for k in range(n)],radius=[50.+200*k for k in range(n)],
            aerosol=[[1e-8*(k+1)*(s+1) for s in range(8)] for k in range(n)],active=[True]*n)
        for key in ('depth','liquid','ice','temperature','radius'):state[key]+=[0.]*(5-n)
        state['active']+=[False]*(5-n);state['aerosol']+=[[0.]*8 for _ in range(5-n)]
        minimum=[.01,.02,.05,.1,.2]
        case=dict(state=state,minimum_depth=minimum,lake_offset=offset);cases.append(case)
        program+=f'snl=-{n}\nfrac_sno_fluxes=1._r8\ndzminloc=['+','.join(f'{x+offset:.17e}_r8' for x in minimum)+']\n'
        for name,key in [('h2osoi_liq_bulk','liquid'),('h2osoi_ice_bulk','ice'),('t_soisno','temperature'),('dz','depth'),('snw_rds','radius')]:
            fixed=[0.]*(5-n)+state[key][:n]
            program+=f'{name}(1,:)=['+','.join(f'{x:.17e}_r8' for x in fixed)+']\n'
        for s,name in enumerate(species):
            fixed=[0.]*(5-n)+[row[s] for row in state['aerosol'][:n]]
            program+=f'{name}(1,:)=['+','.join(f'{x:.17e}_r8' for x in fixed)+']\n'
        program+=body+"write(*,'(*(ES26.17E3,1X))')real(-snl(1),r8),h2osoi_liq_bulk(1,:),h2osoi_ice_bulk(1,:),t_soisno(1,:),dz(1,:),snw_rds(1,:), &\n"
        program+=','.join(f'{name}(1,:)' for name in species)+'\n'
    program+='''contains
subroutine Combo(dz,wliq,wice,t,dz2,wliq2,wice2,t2)
real(r8),intent(inout)::dz,wliq,wice,t
real(r8),intent(in)::dz2,wliq2,wice2,t2
real(r8)::dzc,wicec,wliqc,tc,h,h2,hc
'''+combo+'end subroutine\nend program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-snow-combine-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'fixture')],cwd=build,text=True).splitlines()
    for case,row in zip(cases,rows,strict=True):
        v=[float(x) for x in row.split()];n=int(v[0]);values=np.asarray(v[1:])
        def prefix(v):return v[5-n:].tolist()+[0.]*(5-n)
        case['expected']={key:prefix(values[5*k:5*k+5]) for k,key in enumerate(('liquid','ice','temperature','depth','radius'))}
        aer=values[25:].reshape(8,5).T
        case['expected'].update(aerosol=np.concatenate((aer[5-n:],np.zeros((5-n,8))),axis=0).tolist(),active=[i<n for i in range(5)])
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary='Unchanged thin/dilute layer merge stage and Combo; bulk pointer aliases, eight aerosols, supplied thresholds and optional lake offset; low-ice removal and pack collapse excluded.'),cases=cases)
    path=ROOT/'gpu_ctsm/fixtures/snow_combination_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
