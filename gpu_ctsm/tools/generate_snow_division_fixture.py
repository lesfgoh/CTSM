"""Compile unchanged source DivideSnowLayers loop, Combo and radius weighting."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/biogeophys/SnowHydrologyMod.F90'


def main():
    source=SOURCE.read_text();start=source.index('  subroutine DivideSnowLayers(')
    a=source.index('       k = 1',start);b=source.index('       snl(c) = -msno',a)
    body=source[a:b]
    a=source.index('    dzc = dz+dz2');combo=source[a:source.index('  end subroutine Combo',a)]
    a=source.index('    mass_weighted_snowradius = (rds2*swtot');radius=source[a:source.index('  end function MassWeightedSnowRadius',a)]
    species=('mbc_phi','mbc_pho','moc_phi','moc_pho','mdst1','mdst2','mdst3','mdst4')
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0),nlevsno=5,c=1,i_bulk=1
real(r8),parameter::tfrz=273.15_r8,cpice=2117.27_r8,cpliq=4188._r8,hfus=333700._r8,snw_rds_max=1500._r8
integer::k,msno,wi
logical::is_lake
real(r8)::offset,lsadz,drr,propor,dtdz,dzmax_l(5),dzmax_u(5)
real(r8)::dzsno(1,5),swice(1,1,5),swliq(1,1,5),tsno(1,5),rds(1,5),zwice(1),zwliq(1)
type water
integer::bulk_and_tracers_beg=1,bulk_and_tracers_end=1,tracers_beg=2,tracers_end=1
end type
type(water)::water_inst
type parameters
real(r8)::snw_rds_min=54._r8
end type
type(parameters)::params_inst
'''
    for name in species:program+=f'real(r8)::{name}(1,5),z{name}\n'
    limits=dict(bottom_maximum=[.03,.1,.2,.5,1.],upper_maximum=[.02,.05,.1,.3,1.],minimum_radius=54.)
    cases=[]
    for depths,offset in [([.02],0.),([.2],0.),([1.],0.),([.02,.3],0.),
        ([.06,.04,.6],0.),([.03,.1,.2,.5,1.],0.),([.06],.01),
        ([.02,.3],.01),([.06,.04,.6],.02),([.03],0.)]:
        n=len(depths);state=dict(depth=depths,liquid=[.5*(k+1) for k in range(n)],
            ice=[10.*(k+1) for k in range(n)],temperature=[260.+3*k for k in range(n)],
            radius=[50.+200*k for k in range(n)],
            aerosol=[[1e-8*(k+1)*(s+1) for s in range(8)] for k in range(n)],active=[True]*n)
        for key in ('depth','liquid','ice','temperature','radius'):
            state[key]+= [0.]*(5-n)
        state['active']+=[False]*(5-n);state['aerosol']+=[[0.]*8 for _ in range(5-n)]
        case=dict(state=state,lake_offset=offset,**limits);cases.append(case)
        program+=f'msno={n}\nis_lake=.{str(offset>0).lower()}.\nlsadz={offset:.17e}_r8\n'
        for name,key in [('dzmax_l','bottom_maximum'),('dzmax_u','upper_maximum')]:
            program+=f'{name}=['+','.join(f'{x:.17e}_r8' for x in limits[key])+']\n'
        for name,key in [('dzsno(1,:)','depth'),('swice(1,1,:)','ice'),('swliq(1,1,:)','liquid'),('tsno(1,:)','temperature'),('rds(1,:)','radius')]:
            program+=f'{name}=['+','.join(f'{x:.17e}_r8' for x in state[key])+']\n'
        for s,name in enumerate(species):
            program+=f'{name}(1,:)=['+','.join(f'{row[s]:.17e}_r8' for row in state['aerosol'])+']\n'
        program+=body.replace('loop_layers',f'loop_layers_{len(cases)}')+"write(*,'(*(ES26.17E3,1X))')real(msno,r8),swliq(1,1,:),swice(1,1,:),tsno(1,:),dzsno(1,:),rds(1,:), &\n"
        program+=','.join(f'{name}(1,:)' for name in species)+'\n'
    program+='''contains
subroutine Combo(dz,wliq,wice,t,dz2,wliq2,wice2,t2)
real(r8),intent(inout)::dz,wliq,wice,t
real(r8),intent(in)::dz2,wliq2,wice2,t2
real(r8)::dzc,wicec,wliqc,tc,h,h2,hc
'''+combo+'''end subroutine
function MassWeightedSnowRadius(rds1,rds2,swtot,zwtot) result(mass_weighted_snowradius)
real(r8),intent(in)::rds1,rds2,swtot,zwtot
real(r8)::mass_weighted_snowradius
'''+radius+'end function\nend program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-snow-divide-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=subprocess.check_output([str(build/'fixture')],cwd=build,text=True).splitlines()
    for case,row in zip(cases,rows,strict=True):
        v=[float(x) for x in row.split()];n=int(v[0]);values=np.asarray(v[1:])
        case['expected']={key:values[5*k:5*k+5].tolist() for k,key in enumerate(('liquid','ice','temperature','depth','radius'))}
        case['expected'].update(aerosol=values[25:].reshape(8,5).T.tolist(),active=[i<n for i in range(5)])
    result=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary='Unchanged division loop, Combo and bounded mass-weighted radius; single bulk water, eight aerosol stores, explicit test thresholds/offsets (not reconstructed site defaults); no combine/collapse/host advance.'),cases=cases)
    path=ROOT/'gpu_ctsm/fixtures/snow_division_reference.json';path.write_text(json.dumps(result,indent=2)+'\n');print(path)


if __name__=='__main__':main()
