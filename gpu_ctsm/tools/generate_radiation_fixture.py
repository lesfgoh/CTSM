"""Compile the unchanged extracted PatchNormanRadiation with minimal types.

Only the host data types, constants and logging wrapper are provided here.
Scientific statements are extracted unchanged from the checked-out FATES
routine. No source files in the submodule are modified; builds are temporary.
"""
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'src/fates/radiation/FatesNormanRadMod.F90'


def cases():
    base = dict(exposed_lai=[[[.5,.6,.4],[.4,.7,.3]]],
                exposed_sai=[[[.1,.1,.1],[.1,.1,.1]]],
                canopy_area=[[[.6,.6,.6],[.4,.4,.4]]], nrad=[[3,3]],
                leaf_reflectance=[[.1,.4],[.12,.42]],
                stem_reflectance=[[.15,.3],[.18,.32]],
                leaf_transmittance=[[.05,.3],[.06,.28]],
                stem_transmittance=[[.01,.2],[.02,.18]],
                orientation=[.1,-.1], clumping=[.8,.9],
                ground_albedo_direct=[.12,.24], ground_albedo_diffuse=[.1,.2],
                canopy_snow=0., coszen=.7)
    out = [('uniform',copy.deepcopy(base))]
    tapered = copy.deepcopy(base)
    tapered['canopy_area']=[[[.6,.5,.3],[.4,.3,.2]]]
    out.append(('tapered',tapered))
    multi = copy.deepcopy(tapered)
    multi['exposed_lai'].append([[.4,.3,0.],[.5,0.,0.]])
    multi['exposed_sai'].append([[.1,.1,0.],[.1,0.,0.]])
    multi['canopy_area'].append([[.3,.2,0.],[.2,0.,0.]])
    multi['nrad'].append([2,1])
    out.append(('understory',multi))
    snow = copy.deepcopy(base)
    snow['canopy_snow']=.65
    out.append(('snow',snow))
    horizon = copy.deepcopy(base)
    horizon['coszen']=.0001
    out.append(('horizon',horizon))
    sparse = copy.deepcopy(base)
    sparse['nrad']=[[2,0]]
    sparse['canopy_area']=[[[1.,.6,0.],[0.,0.,0.]]]
    sparse['exposed_lai']=[[[.5,.4,0.],[0.,0.,0.]]]
    sparse['exposed_sai']=[[[.1,.1,0.],[0.,0.,0.]]]
    out.append(('inactive_pft',sparse))
    buried=copy.deepcopy(sparse)
    buried['canopy_area']=[[[1.,1.,0.],[0.,0.,0.]]]
    buried['exposed_lai']=[[[.365,0.,0.],[0.,0.,0.]]]
    buried['exposed_sai']=[[[.0365,0.,0.],[0.,0.,0.]]]
    out.append(('buried_lower_bin',buried))
    return out


WRAPPER = '''module reference_mod
use FatesConstantsMod, only: r8=>fates_r8, pi_const
implicit none
integer,parameter :: nclmax=3,maxpft=2,numpft=2,nlevleaf=4,num_swb=2,num_rad_stream_types=2
integer,parameter :: idirect=1,idiffuse=2,ivis=1,inir=2,ipar=1
logical :: debug=.false.
real(r8) :: rho_snow(2)=[.8_r8,.55_r8],tau_snow(2)=[.01_r8,.01_r8]
type patch_type
integer :: ncl_p=0,patchno=1,nrad(3,2)=0,canopy_mask(3,2)=0
real(r8) :: canopy_area_profile(3,2,4)=0.,elai_profile(3,2,4)=0.,esai_profile(3,2,4)=0.
real(r8) :: f_sun(3,2,4)=0.,fabd_sun_z(3,2,4)=0.,fabd_sha_z(3,2,4)=0.
real(r8) :: fabi_sun_z(3,2,4)=0.,fabi_sha_z(3,2,4)=0.
real(r8) :: nrmlzd_parprof_pft_dir_z(3,2,4)=0.,nrmlzd_parprof_pft_dif_z(3,2,4)=0.
real(r8) :: fabd(2)=0.,fabi(2)=0.,gnd_alb_dir(2)=0.,gnd_alb_dif(2)=0.
real(r8) :: tr_soil_dir(2)=0.,tr_soil_dir_dif(2)=0.,tr_soil_dif(2)=0.
real(r8) :: sabs_dir(2)=0.,sabs_dif(2)=0.,rad_error(2)=0.
real(r8) :: fcansno=0.,area=1.,total_canopy_area=1.
end type
type,extends(patch_type) :: fates_patch_type
end type
type optics_type
real(r8) :: rhol(2,2),rhos(2,2),taul(2,2),taus(2,2),xl(2),clumping_index(2)
end type
type(optics_type) :: EDPftvarcon_inst
contains
integer function fates_log()
fates_log=6
end function
'''


def assignments(target, value, indices=()):
    if isinstance(value,list):
        return ''.join(assignments(target,v,indices+(i+1,)) for i,v in enumerate(value))
    suffix = '('+','.join(map(str,indices))+')' if indices else ''
    literal = str(value) if isinstance(value,int) else f'{value:.17e}_r8'
    return f'{target}{suffix}={literal}\n'


def main(*,output_path=None,reference_cases=None):
    selected=cases() if reference_cases is None else reference_cases
    source = SOURCE.read_text()
    routine = re.search(r'  subroutine PatchNormanRadiation \(.*?end subroutine PatchNormanRadiation',source,re.S).group()
    outputs = []
    program = '''program reference
use reference_mod
implicit none
type(fates_patch_type) :: p
real(r8) :: ad(2),ai(2),vd(2),vi(2),dd(2),di(2),ii(2)
integer :: c,f,j
'''
    mapping=dict(exposed_lai='p%elai_profile',exposed_sai='p%esai_profile',canopy_area='p%canopy_area_profile',
                 nrad='p%nrad',leaf_reflectance='EDPftvarcon_inst%rhol',stem_reflectance='EDPftvarcon_inst%rhos',
                 leaf_transmittance='EDPftvarcon_inst%taul',stem_transmittance='EDPftvarcon_inst%taus',
                 orientation='EDPftvarcon_inst%xl',clumping='EDPftvarcon_inst%clumping_index',
                 ground_albedo_direct='p%gnd_alb_dir',ground_albedo_diffuse='p%gnd_alb_dif',canopy_snow='p%fcansno')
    for name,inputs in selected:
        program += 'p=fates_patch_type()\n'
        program += f'p%ncl_p={len(inputs["exposed_lai"])}\n'
        for key,target in mapping.items():
            program += assignments(target,inputs[key])
        program += f'call PatchNormanRadiation(p,{inputs["coszen"]:.17e}_r8,ad,ai,vd,vi,dd,di,ii)\n'
        program += "write(*,'(20(ES26.17E3,1X))') ad,ai,vd,vi,p%sabs_dir,p%sabs_dif,dd,di,ii,p%rad_error\n"
        program += '''do c=1,p%ncl_p
do f=1,2
do j=1,3
write(*,'(5(ES26.17E3,1X))') p%f_sun(c,f,j),p%fabd_sun_z(c,f,j),p%fabd_sha_z(c,f,j),p%fabi_sun_z(c,f,j),p%fabi_sha_z(c,f,j)
end do
end do
end do
'''
    program += 'end program\n'
    with tempfile.TemporaryDirectory(prefix='fates-radiation-') as directory:
        build=Path(directory)
        (build/'constants.F90').write_text((ROOT/'src/fates/main/FatesConstantsMod.F90').read_text())
        (build/'reference.F90').write_text(WRAPPER+routine+'\nend module\n'+program)
        subprocess.run(['gfortran','-O0','-fcheck=all','-ffree-line-length-none','constants.F90','reference.F90','-o','reference'],cwd=build,check=True)
        lines=iter(subprocess.check_output([str(build/'reference')],text=True).splitlines())
    for name,inputs in selected:
        vals=[float(x) for x in next(lines).split()]
        expected={key:[vals[2*i:2*i+2],vals[2*i+2:2*i+4]] for key,i in [('albedo',0),('canopy_absorption',2),('ground_absorption',4)]}
        expected['ground_direct']=[vals[12:14],[0.,0.]]
        expected['ground_diffuse']=[vals[14:16],vals[16:18]]
        # rad_error is reset for each stream in the source, so it retains diffuse only.
        expected['diffuse_budget_error']=vals[18:20]
        expected['sunlit_fraction']=[]
        expected['leaf_absorption']=[]
        for c in range(len(inputs['exposed_lai'])):
            sun,absorbed=[],[]
            for f in range(2):
                rows=[[float(x) for x in next(lines).split()] for _ in range(3)]
                sun.append([r[0] for r in rows])
                absorbed.append([[r[1:3],r[3:5]] for r in rows])
            expected['sunlit_fraction'].append(sun)
            expected['leaf_absorption'].append(absorbed)
        outputs.append(dict(name=name,inputs=inputs,expected=expected,
                            expected_valid=name!='buried_lower_bin'))
    payload=dict(metadata=dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                 fates_revision=subprocess.check_output(['git','-C',str(ROOT/'src/fates'),'rev-parse','HEAD'],text=True).strip(),
                 compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),cases=outputs)
    path=ROOT/'gpu_ctsm/fixtures/radiation_reference.json' if output_path is None else Path(output_path)
    path.write_text(json.dumps(payload,indent=2)+'\n')
    print(path)


if __name__=='__main__':
    main()
