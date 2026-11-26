"""Compile original selected mortality Copy and mature-fusion statements."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
COHORT=ROOT/'src/fates/biogeochem/FatesCohortMod.F90'
FUSION=ROOT/'src/fates/biogeochem/EDCohortDynamicsMod.F90'
PATCH=ROOT/'src/fates/biogeochem/EDPatchDynamicsMod.F90'
FIELDS=('dmort','cmort','hmort','bmort','frmort','smort','asmort','dgmort','lmort_direct','lmort_collateral','lmort_infra','l_degrad')


def statement(source,prefix):
    lines=source.splitlines();a=next(i for i,l in enumerate(lines) if l.strip().startswith(prefix+' '));b=a
    while lines[b].rstrip().endswith('&'):b+=1
    return '\n'.join(lines[a:b+1])


def main():
    fusion=FUSION.read_text();cohort=COHORT.read_text();patch=PATCH.read_text()
    region=fusion[fusion.index('                                   if ( .not.currentCohort%isnew) then'):]
    region=region[:region.index('                                   end if !(currentCohort%isnew)')]
    fuse='\n'.join(statement(region,'currentCohort%'+f) for f in FIELDS if f!='dgmort')
    region=cohort[cohort.index('    subroutine Copy('):cohort.index('    end subroutine Copy')]
    copy='\n'.join(statement(region,'copyCohort%'+f) for f in FIELDS)
    a=patch.index('                                     nc%cmort = nan');b=patch.index('                                  else',a)
    top=patch[a:b]
    code='''module native
use,intrinsic::ieee_arithmetic
implicit none
integer,parameter::r8=kind(1.d0)
real(r8)::nan
type cohort_type
real(r8)::n
logical::isnew
'''+ '\n'.join('real(r8)::'+f for f in FIELDS)+'''
end type
contains
subroutine fuse_pair(currentCohort,nextc)
type(cohort_type)::currentCohort,nextc
real(r8)::newn
newn=currentCohort%n+nextc%n
if(.not.currentCohort%isnew)then
'''+fuse+'''
endif
end subroutine
subroutine treefall_copy(this,copyCohort,top_layer)
type(cohort_type)::this,copyCohort
logical::top_layer
type(cohort_type)::nc
'''+copy+'''
nc=copyCohort
if(top_layer)then
'''+top+'''
endif
copyCohort=nc
end subroutine
end module
program fixture
use native
implicit none
type(cohort_type)::a,b,c
nan=ieee_value(0._r8,ieee_quiet_nan)
'''
    def assign(key,values):
        return '\n'.join(f'{key}%{field}={value}_r8' for field,value in zip(FIELDS,values))+'\n'
    recipient=[float(i+1) for i in range(12)];donor=[float(i+101) for i in range(12)]
    emit="write(*,'(12(ES26.17E3,1X))')"+','.join('c%'+f for f in FIELDS)+'\n'
    fusions=[]
    for n1,n2,isnew in ((2.,3.,False),(0.,3.,False),(2.,0.,False),(1e-8,2e8,False),(2.,3.,True)):
        fusions.append(dict(recipient_number=n1,donor_number=n2,isnew=isnew))
        code+=assign('a',recipient)+assign('b',donor)
        code+=f'a%n={n1}_r8;b%n={n2}_r8;a%isnew={".true." if isnew else ".false."}\ncall fuse_pair(a,b)\nc=a\n'+emit
    copies=[]
    for top in (False,True):
        copies.append(dict(top=top));code+=assign('a',recipient)
        code+=f'call treefall_copy(a,c,{".true." if top else ".false."})\n'+emit
    code+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-mortality-memory-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[[float(x) for x in line.split()] for line in subprocess.check_output([str(build/'fixture')],text=True).splitlines()]
    assert len(rows)==len(fusions)+len(copies)
    for case,row in zip(fusions+copies,rows):case['expected']=[None if x!=x else x for x in row]
    metadata=dict(sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (COHORT,FUSION,PATCH)},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        boundaries='Original selected field statements; dgmort has no fusion assignment; represented unknown new diagnostics use explicit NaN convention')
    path=ROOT/'gpu_ctsm/fixtures/mortality_memory_reference.json'
    path.write_text(json.dumps(dict(metadata=metadata,fields=FIELDS,recipient=recipient,donor=donor,fusions=fusions,copies=copies),indent=2)+'\n');print(path)


if __name__=='__main__':main()
