"""Compile complete selected precision-control body with standalone state types."""
import hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'src/soilbiogeochem/SoilBiogeochemPrecisionControlMod.F90'


def main():
    text=SOURCE.read_text();a=text.index('      ! column loop')
    body=text[a:text.index('    end associate',a)]
    cases=[]
    def case(name,**kw):
        c=dict(name=name,carbon=[[1.+i+j for i in range(6)] for j in range(3)],
            organic=[[.1*(1+i+j) for i in range(6)] for j in range(3)],
            ammonium=[1e-5,1e-8,1e-13],nitrate=[1e-3,1e-6,1e-14],carbon_truncation=[.1,.2,.3],
            nitrogen_truncation=[.01,.02,.03]);c.update(kw);cases.append(c)
    case('ordinary')
    case('linked_nitrogen',carbon=[[0.,1e-9,1e-8,2e-8,1.,10.]]*3)
    case('signed_tiny_carbon',carbon=[[-1e-9,1e-9,-9e-9,9e-9,0.,1.]]*3)
    case('strict_boundary',carbon=[[1e-8,-1e-8,9.999e-9,-9.999e-9,1.,2.]]*3)
    case('negative_mineral_roundoff',ammonium=[-1e-13,-9.99e-13,-1e-12],nitrate=[-1e-15,-1e-12,-1.01e-12])
    case('positive_minerals_retained',ammonium=[0.,1e-15,1e-13],nitrate=[0.,1e-14,1e-12])
    case('zero_pools',carbon=[[0.]*6]*3,organic=[[0.]*6]*3)
    real=lambda x:f'{float(x):.17e}_r8'
    arr=lambda xs:'['+','.join(real(x) for x in xs)+']'
    code='''program reference
implicit none
integer,parameter::r8=kind(1.d0),nlevdecomp=3,ndecomp_pools=6,num_bgc_soilc=1
logical,parameter::use_c13=.false.,use_c14=.false.,use_fun=.false.,use_nitrif_denitrif=.true.
type carbon_type
real(r8)::decomp_cpools_vr_col(1,3,6),ctrunc_vr_col(1,3)
end type
type nitrogen_type
real(r8)::decomp_npools_vr_col(1,3,6),ntrunc_vr_col(1,3),smin_nh4_vr_col(1,3),smin_no3_vr_col(1,3)
end type
type(carbon_type)::cs,c13cs,c14cs
type(nitrogen_type)::ns
integer::c,j,k,fc,filter_bgc_soilc(1)=[1]
real(r8)::cc,cn,cc13,cc14,ccrit=1.e-8_r8,ncrit=1.e-8_r8
'''
    for case in cases:
        for name,field in [('cs%decomp_cpools_vr_col(1,:,:)','carbon'),('ns%decomp_npools_vr_col(1,:,:)','organic')]:
            code+=name+'=reshape('+arr([case[field][j][k] for k in range(6) for j in range(3)])+',[3,6])\n'
        for name,field in [('cs%ctrunc_vr_col(1,:)','carbon_truncation'),('ns%ntrunc_vr_col(1,:)','nitrogen_truncation'),
                ('ns%smin_nh4_vr_col(1,:)','ammonium'),('ns%smin_no3_vr_col(1,:)','nitrate')]:code+=name+'='+arr(case[field])+'\n'
        code+=body+'\n'
        for name in ['cs%decomp_cpools_vr_col','ns%decomp_npools_vr_col','cs%ctrunc_vr_col','ns%ntrunc_vr_col','ns%smin_nh4_vr_col','ns%smin_no3_vr_col']:
            code+='write(*,*) '+name+'\n'
    code+='end program\n'
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'ref.f90';f.write_text(code);exe=Path(td)/'ref'
        subprocess.run(['gfortran','-ffree-line-length-none','-O0',str(f),'-o',str(exe)],check=True)
        rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==6*len(cases)
    for i,c in enumerate(cases):
        c['expected']={key:[float(v) for v in rows[6*i+k].split()] for k,key in enumerate(['carbon','organic','carbon_truncation','nitrogen_truncation','ammonium','nitrate'])}
        for key in ['carbon','organic']:
            flat=c['expected'][key];c['expected'][key]=[[flat[3*k+j] for k in range(6)] for j in range(3)]
    path=ROOT/'gpu_ctsm/fixtures/soil_precision_reference.json'
    path.write_text(json.dumps(dict(scope='Complete C12/non-FUN/split-N precision-control body, inactive isotope types retained',
        ctsm_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        source_sha256={str(SOURCE.relative_to(ROOT)):hashlib.sha256(SOURCE.read_bytes()).hexdigest()},cases=cases),indent=2)+'\n')
    print(f'Wrote {len(cases)} compiled cases to {path}')


if __name__=='__main__':main()
