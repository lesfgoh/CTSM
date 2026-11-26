"""Compile local FATES profile/respiration routines and extracted ConvertPar.

The cumulative-LAI statement is extracted verbatim from the non-hydraulic
branch of FatesPlantRespPhotosynthMod. Small wrapper types provide its inputs.
Leaf kinetics and respiration compile from the complete scientific modules.
"""
import hashlib
import json
import re
import subprocess

from generate_leaf_fixture import FATES, ROOT, PROGRAM, run_fortran, revision


def main():
    source = FATES / 'biogeophys/FatesPlantRespPhotosynthMod.F90'
    text = source.read_text()
    cumulative = re.search(r'cumulative_lai = sum\(currentPatch%canopy_layer_tlai\(1:cl-1\)\).*?0\.5\*currentPatch%tlai_profile\(cl,ft,iv\)', text, re.S).group()
    convert = re.search(r'  real\(r8\) function ConvertPar\(.*?  end function ConvertPar', text, re.S).group()
    # Reuse the existing tested parameter setup, not the leaf driver itself.
    setup = PROGRAM[PROGRAM.index('  allocate(lb_params%vcmaxha'):PROGRAM.index('  call LeafLayerBiophysicalRates(1,50.')]
    driver = '''program profiles
use FatesConstantsMod, only: r8 => fates_r8, nearzero, wm2_to_umolm2s
use LeafBiophysicsMod, only: lb_params, DecayCoeffVcmax, &
LeafLayerMaintenanceRespiration_Ryan_1991, LeafLayerMaintenanceRespiration_Atkin_etal_2017, &
LeafLayerBiophysicalRates
implicit none
type patch_type
real(r8) :: canopy_layer_tlai(2), tlai_profile(2,1,3)
end type
type(patch_type) :: currentPatch
real(r8) :: cumulative_lai, kn, nscaler, rdark_scaler, ryan, atkin, vc,jm,kp,g0,g1,g2
integer :: cl,ft,iv
allocate(lb_params%c3psn(1))
allocate(lb_params%maintresp_leaf_ryan1991_baserate(1),lb_params%maintresp_leaf_atkin2017_baserate(1))
lb_params%maintresp_leaf_ryan1991_baserate(1)=2.525e-6_r8
lb_params%maintresp_leaf_atkin2017_baserate(1)=1.2_r8
''' + setup + '''
currentPatch%canopy_layer_tlai = [2._r8,1.75_r8]
currentPatch%tlai_profile=0._r8
currentPatch%tlai_profile(2,1,:)=[.5_r8,1._r8,.25_r8]
cl=2
ft=1
do iv=1,3
''' + cumulative + '''
kn=DecayCoeffVcmax(50._r8,.00963_r8,2.43_r8)
nscaler=exp(-kn*cumulative_lai)
rdark_scaler=exp(-DecayCoeffVcmax(50._r8,.00963_r8,2._r8)*cumulative_lai)
call LeafLayerMaintenanceRespiration_Ryan_1991(1.5_r8,nscaler,1,303.15_r8,ryan)
call LeafLayerMaintenanceRespiration_Atkin_etal_2017(1.5_r8,rdark_scaler,1,303.15_r8,298.15_r8,atkin)
call LeafLayerBiophysicalRates(1,50._r8,83.5_r8,1.e6_r8,nscaler, &
303.15_r8,.9_r8,298.15_r8,295.15_r8,.6_r8,vc,jm,kp,g0,g1,g2)
write(*,'(10(ES25.17,1X))') cumulative_lai,nscaler,ryan,atkin,vc,jm,kp,g0,g1,g2
end do
write(*,'(5(ES25.17,1X))') ConvertPar(.5_r8,20._r8), ConvertPar(0._r8,20._r8), &
ConvertPar(1e-10_r8,20._r8), ConvertPar(.5_r8,-1._r8),ConvertPar(.5_r8,0._r8)
contains
''' + convert + '\nend program profiles\n'
    rows = [[float(x) for x in line.split()] for line in run_fortran(driver).splitlines()]
    names = ['cumulative_lai','nitrogen_scaler','ryan','atkin','vcmax','jmax','kp','gs0','gs1','gs2']
    payload = dict(metadata=dict(fates_revision=revision(FATES),
                   source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                   compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0]),
                   expected={name:[row[i] for row in rows[:3]] for i,name in enumerate(names)},
                   convert_par=rows[3])
    path = ROOT / 'gpu_ctsm/fixtures/profile_reference.json'
    path.write_text(json.dumps(payload,indent=2)+'\n')
    print(path)


if __name__ == '__main__':
    main()
