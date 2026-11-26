"""Compile complete native InsertPatch and GetPseudoPatchAge procedures."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/fates/biogeochem/EDPatchDynamicsMod.F90'


def main():
    source=SOURCE.read_text();procedures=[]
    for start,end in ((' subroutine InsertPatch(','  end subroutine InsertPatch'),('  function GetPseudoPatchAge(','  end function GetPseudoPatchAge')):
        a=source.index(start);b=source.index(end,a)+len(end);procedures.append(source[a:b])
    cases=[]
    old=[[1,-9999,10.],[1,-9999,20.],[1,-9999,30.]]
    for age in (0.,10.,15.,20.,25.,30.,40.):cases.append(dict(old=old,new=[1,-9999,age]))
    cases.extend([dict(old=[[2,2,1.],[2,1,4.],[1,2,7.]],new=[2,1,0.]),
        dict(old=[[1,1,2.],[1,1,2.],[1,1,3.]],new=[1,1,2.]),
        dict(old=[[1,1,2.],[1,1,3.],[1,1,3.]],new=[1,1,3.]),
        dict(old=[[1,-9999,5.],[1,-9999,4.],[1,-9999,8.]],new=[1,-9999,4.5])])
    code='''module native
implicit none
integer,parameter::r8=kind(1.d0)
character(*),parameter::sourcefile='patch_insertion'
type fates_patch_type
integer::identity,land_use_label,nocomp_pft_label
real(r8)::age
type(fates_patch_type),pointer::older=>null(),younger=>null()
end type
type ed_site_type
type(fates_patch_type),pointer::youngest_patch=>null(),oldest_patch=>null()
end type
contains
integer function fates_log()
fates_log=6
end function
function errMsg(file,line)result(msg)
character(*)::file
integer::line
character(80)::msg
msg=file
end function
subroutine endrun(msg)
character(*)::msg
error stop 'native patch insertion failed'
end subroutine
'''+ '\n'.join(procedures)+'''
end module
program fixture
use native
implicit none
type(ed_site_type)::site
type(fates_patch_type),pointer::node,previous,new
integer::i
'''
    for case in cases:
        code+='nullify(previous,site%youngest_patch,site%oldest_patch)\n'
        for i,(land,label,age) in enumerate(case['old']):
            code+=f'allocate(node);node%identity={i};node%land_use_label={land};node%nocomp_pft_label={label};node%age={age}_r8\n'
            code+='node%younger=>previous\nif(associated(previous))then\nprevious%older=>node\nelse\nsite%youngest_patch=>node\nendif\nprevious=>node\n'
        code+='site%oldest_patch=>node\nallocate(new)\n'
        land,label,age=case['new']
        code+=f'new%identity=3;new%land_use_label={land};new%nocomp_pft_label={label};new%age={age}_r8\n'
        code+='call InsertPatch(site,new)\nnode=>site%youngest_patch\ndo i=1,4\nwrite(*,*)node%identity\nnode=>node%older\nenddo\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory(prefix='ctsm-patch-insertion-') as directory:
        build=Path(directory);(build/'fixture.F90').write_text(code)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','fixture.F90','-o','fixture'],cwd=build,check=True)
        rows=[int(x) for x in subprocess.check_output([str(build/'fixture')],text=True).split()]
    assert len(rows)==len(cases)*4
    for i,c in enumerate(cases):c['expected']=rows[4*i:4*i+4]
    metadata=dict(sources={str(SOURCE.relative_to(ROOT)):hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0])
    path=ROOT/'gpu_ctsm/fixtures/patch_insertion_reference.json';path.write_text(json.dumps(dict(metadata=metadata,cases=cases),indent=2)+'\n');print(path)


if __name__=='__main__':main()
