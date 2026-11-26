"""Compile extracted leaf_area_profile accumulation/normalization statements.

VegAreaLayer itself has a separate compiled fixture. Here its four outputs
are supplied explicitly, isolating repeated-PFT column assembly.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDCanopyStructureMod.F90'


def main():
    source=SOURCE.read_text()
    start=source.index('                   cpatch%tlai_profile',source.index('             else !if_preserve_b4b'))
    stop=source.index('                end do',start)
    accumulation=source[start:stop]
    start=source.index('                   if( cpatch%canopy_area_profile',stop)
    stop=source.index('                   end if',start)+len('                   end if')
    normalization=source[start:stop]
    fields=['tlai_profile','tsai_profile','elai_profile','esai_profile','canopy_area_profile']
    cases=[]
    for k in range(5):
        ids=[0,0,1,0];strata=[0,0,0,1]
        counts=[1,3,2,2]
        crown=np.array([.1,.3,.2,.25])
        if k==3:crown*=1e-32
        if k==4:crown*=0.
        count=np.array(counts)
        layer=np.arange(3)[None,:]
        total=np.where(layer<count[:,None],np.array([.2,.7,.4,.3])[:,None],0.)
        stem=total*.2
        exposure=np.ones_like(total) if k==0 else np.clip(1.-.35*layer-.1*np.arange(4)[:,None],0.,1.)
        if k==2:exposure*=0.
        values=[total,stem,total*exposure,stem*exposure]
        case=dict(canopy_index=strata,pft_index=ids,crown=crown.tolist(),count=counts,
                  vegetated_fraction=float(sum(crown[:3])),layers=[v.tolist() for v in values])
        cases.append(case)
    def literal(a):
        return ','.join(f'{float(x):.17e}_r8' for x in np.ravel(a,order='F'))
    declarations='\n'.join(f'real(r8):: {name}(2,3,3)' for name in fields)
    body=[]
    for case in cases:
        body.extend([f'cpatch%{name}=0._r8' for name in fields])
        body.extend([f'cl_ids=[{",".join(str(x+1) for x in case["canopy_index"])}]',
            f'ft_ids=[{",".join(str(x+1) for x in case["pft_index"])}]',
            f'counts=[{",".join(map(str,case["count"]))}]',
            f'crown=[{literal(case["crown"])}]',
            f'cpatch%total_canopy_area={literal(case["vegetated_fraction"])}'])
        for name,values in zip(['tl','ts','el','es'],case['layers']):
            body.append(f'{name}=reshape([{literal(values)}],[4,3])')
        body.append('''if(cpatch%total_canopy_area>1.e-30_r8)then
do i=1,4
cl=cl_ids(i);ft=ft_ids(i);currentCohort%c_area=crown(i)
do iv=1,counts(i)
tlai_layer=tl(i,iv);tsai_layer=ts(i,iv);elai_layer=el(i,iv);esai_layer=es(i,iv)
'''+accumulation+'''
enddo
enddo
do cl=1,2
do ft=1,3
do iv=1,3
'''+normalization+'''
enddo
enddo
enddo
endif''')
        body.extend(f"write(*,'(*(ES26.17E3,1X))') cpatch%{name}" for name in fields)
    program='''program fixture
implicit none
integer,parameter::r8=kind(1.d0)
real(r8),parameter::nearzero=1.e-30_r8
type patch_type
'''+declarations+'''
real(r8)::total_canopy_area
end type
type cohort_type
real(r8)::c_area
end type
type(patch_type)::cpatch
type(cohort_type)::currentCohort
integer::i,iv,cl,ft,cl_ids(4),ft_ids(4),counts(4)
real(r8)::crown(4),tl(4,3),ts(4,3),el(4,3),es(4,3)
real(r8)::tlai_layer,tsai_layer,elai_layer,esai_layer
'''+ '\n'.join(body)+'\nend program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-canopy-aggregation-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        output=subprocess.check_output([str(build/'fixture')],text=True)
    rows=[np.array([float(v) for v in line.split()]).reshape((2,3,3),order='F').tolist() for line in output.splitlines()]
    for i,case in enumerate(cases):case['expected']=dict(zip(fields,rows[5*i:5*i+5]))
    metadata=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        source=str(SOURCE.relative_to(ROOT)),fates_revision=subprocess.check_output(
            ['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundary='Extracted non-preserve_b4b accumulation/normalization; prescribed VegAreaLayer outputs; no competition/topology.')
    path=ROOT/'gpu_ctsm/fixtures/canopy_aggregation_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n')
    print(path)


if __name__=='__main__':main()
