"""Compile checked-out FATES leaf sources and export reference JSON.

Run from the CTSM checkout with ``python gpu_ctsm/tools/generate_leaf_fixture.py``.
Requires gfortran. Build products live in a temporary directory; the FATES
submodule is only read. The bundled FATES unit-test stub has an outdated
``fates_endrun`` signature, so the temporary copy is adjusted for the current
source. The scientific Fortran modules themselves are copied unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import sys


ROOT = Path(__file__).resolve().parents[2]
FATES = ROOT / "src/fates"

PROGRAM = r"""
program leaf_fixture
  use FatesConstantsMod, only: r8 => fates_r8
  use LeafBiophysicsMod, only: lb_params, QSat, AgrossRubiscoC3, &
       AgrossRuBPC3, AgrossRuBPC4, AgrossPEPC4, &
       StomatalCondBallBerry, StomatalCondMedlyn, LeafLayerPhotosynthesis, &
       GetCanopyGasParameters, LeafLayerBiophysicalRates, VeloToMolarCF, &
       LeafHumidityStomaResis, LowstorageMainRespReduction
  implicit none
  real(r8) :: qs, es, bb, med, gross, gs, net, c13, ci
  real(r8) :: kc, ko, cpoint, vc, jm, kp, g0, g1, g2
  integer :: solve_iter
  lb_params%electron_transport_model = 1
  lb_params%stomatal_model = 1
  lb_params%stomatal_assim_model = 1
  allocate(lb_params%c3psn(1),lb_params%fnps(1))
  lb_params%c3psn(1) = 1
  lb_params%fnps(1) = 0.1_r8
  call QSat(298.15_r8,101325._r8,qs,es)
  write(*,'(A,1X,ES24.16)') 'qs', qs
  write(*,'(A,1X,ES24.16)') 'es', es
  write(*,'(A,1X,ES24.16)') 'rubisco_c3', &
       AgrossRubiscoC3(80._r8,30._r8,21000._r8,4._r8,40._r8,30000._r8)
  write(*,'(A,1X,ES24.16)') 'rubp_c3', &
       AgrossRuBPC3(900._r8,150._r8,0.1_r8,30._r8,4._r8)
  write(*,'(A,1X,ES24.16)') 'rubp_c4', AgrossRuBPC4(900._r8)
  write(*,'(A,1X,ES24.16)') 'pep_c4', AgrossPEPC4(30._r8,20000._r8,101325._r8)
  call StomatalCondBallBerry(10._r8,10._r8,es,1000._r8,100._r8,9._r8, &
       35._r8,101325._r8,1.e6_r8,bb)
  write(*,'(A,1X,ES24.16)') 'ball_berry', bb
  call StomatalCondMedlyn(10._r8,es,1000._r8,100._r8,4._r8,1._r8, &
       35._r8,101325._r8,1.e6_r8,med)
  write(*,'(A,1X,ES24.16)') 'medlyn', med
  call LeafLayerPhotosynthesis(900._r8,1,90._r8,150._r8,0._r8, &
       100._r8,9._r8,1._r8,298.15_r8,101325._r8,40._r8, &
       21000._r8,es,1.e6_r8,1000._r8,40._r8,30000._r8,4._r8, &
       1._r8,1.e-6_r8,gross,gs,net,c13,ci,solve_iter)
  write(*,'(A,1X,ES24.16)') 'leaf_gross', gross
  write(*,'(A,1X,ES24.16)') 'leaf_gs', gs
  write(*,'(A,1X,ES24.16)') 'leaf_net', net
  write(*,'(A,1X,ES24.16)') 'leaf_ci', ci
  write(*,'(A,1X,ES24.16)') 'leaf_c13', c13
  call leaf_case('c3_medlyn',1,2,1,4._r8,0._r8)
  call leaf_case('c3_gross',1,1,2,9._r8,0._r8)
  call leaf_case('c4_ballberry',0,1,1,9._r8,20000._r8)
  lb_params%electron_transport_model = 2
  call leaf_case('c3_jb',1,1,1,9._r8,0._r8)
  lb_params%electron_transport_model = 1
  call GetCanopyGasParameters(101325._r8,21000._r8,298.15_r8,kc,ko,cpoint)
  write(*,'(A,1X,ES24.16)') 'gas_kc',kc
  write(*,'(A,1X,ES24.16)') 'gas_ko',ko
  write(*,'(A,1X,ES24.16)') 'gas_cpoint',cpoint
  allocate(lb_params%vcmaxha(1),lb_params%jmaxha(1),lb_params%vcmaxhd(1), &
       lb_params%jmaxhd(1),lb_params%vcmaxse(1),lb_params%jmaxse(1), &
       lb_params%stomatal_intercept(1),lb_params%bb_slope(1),lb_params%medlyn_slope(1), &
       lb_params%stomatal_btran_model(1),lb_params%agross_btran_model(1))
  lb_params%vcmaxha(1)=65330._r8
  lb_params%jmaxha(1)=43540._r8
  lb_params%vcmaxhd(1)=149250._r8
  lb_params%jmaxhd(1)=152040._r8
  lb_params%vcmaxse(1)=485._r8
  lb_params%jmaxse(1)=495._r8
  lb_params%stomatal_intercept(1)=10000._r8
  lb_params%bb_slope(1)=8._r8
  lb_params%medlyn_slope(1)=4.1_r8
  lb_params%stomatal_btran_model(1)=1
  lb_params%agross_btran_model(1)=1
  lb_params%dayl_switch=0
  lb_params%photo_tempsens_model=0
  lb_params%c3psn(1)=1
  lb_params%stomatal_model=1
  call LeafLayerBiophysicalRates(1,50._r8,83.5_r8,1.e6_r8,0.8_r8, &
       298.15_r8,0.9_r8,298.15_r8,295.15_r8,0.6_r8,vc,jm,kp,g0,g1,g2)
  write(*,'(A,1X,ES24.16)') 'rate_vcmax',vc
  write(*,'(A,1X,ES24.16)') 'rate_jmax',jm
  write(*,'(A,1X,ES24.16)') 'rate_kp',kp
  write(*,'(A,1X,ES24.16)') 'rate_gs0',g0
  write(*,'(A,1X,ES24.16)') 'rate_gs1',g1
  write(*,'(A,1X,ES24.16)') 'rate_gs2',g2
  write(*,'(A,1X,ES24.16)') 'molar_factor',VeloToMolarCF(101325._r8,298.15_r8)
  write(*,'(A,1X,ES24.16)') 'leaf_resistance', &
       LeafHumidityStomaResis(-1._r8,1._r8,298.15_r8,1000._r8, &
       101325._r8,50._r8,0.005_r8,1,es)
  allocate(lb_params%maintresp_reduction_curvature(1),lb_params%maintresp_reduction_intercept(1))
  lb_params%maintresp_reduction_curvature(1)=0.5_r8
  lb_params%maintresp_reduction_intercept(1)=0.8_r8
  call LowstorageMainRespReduction(0.4_r8,1,vc)
  write(*,'(A,1X,ES24.16)') 'storage_factor',vc
contains
  subroutine leaf_case(label,pathway,stomatal_model,assim_model,slope,kp_local)
    character(len=*),intent(in) :: label
    integer,intent(in) :: pathway,stomatal_model,assim_model
    real(r8),intent(in) :: slope,kp_local
    lb_params%c3psn(1)=pathway
    lb_params%stomatal_model=stomatal_model
    lb_params%stomatal_assim_model=assim_model
    call LeafLayerPhotosynthesis(900._r8,1,90._r8,150._r8,kp_local, &
         100._r8,slope,1._r8,298.15_r8,101325._r8,40._r8, &
         21000._r8,es,1.e6_r8,1000._r8,40._r8,30000._r8,4._r8, &
         1._r8,1.e-6_r8,gross,gs,net,c13,ci,solve_iter)
    write(*,'(A,1X,ES24.16)') trim(label)//'_gross',gross
    write(*,'(A,1X,ES24.16)') trim(label)//'_net',net
    write(*,'(A,1X,ES24.16)') trim(label)//'_gs',gs
    write(*,'(A,1X,ES24.16)') trim(label)//'_ci',ci
    write(*,'(A,1X,ES24.16)') trim(label)//'_c13',c13
  end subroutine leaf_case
end program leaf_fixture
"""


def revision(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def run_fortran(program: str) -> str:
    """Compile pinned leaf modules and execute a supplied Fortran driver."""
    with tempfile.TemporaryDirectory(prefix="fates-leaf-reference-") as temporary:
        work = Path(temporary)
        sources = [
            FATES / "main/FatesConstantsMod.F90",
            FATES / "functional_unit_testing/leaf_biophys/f90_src/WrapShrMod.F90",
            FATES / "main/FatesUtilsMod.F90",
            FATES / "biogeophys/LeafBiophysicsMod.F90",
        ]
        copied = []
        for source in sources:
            destination = work / source.name
            contents = source.read_text()
            if source.name == "WrapShrMod.F90":
                contents = contents.replace(
                    "subroutine fates_endrun(msg)", "subroutine fates_endrun(msg,additional_msg)"
                ).replace(
                    "character(len=*), intent(in) :: msg    ! string to be printed",
                    "character(len=*), intent(in) :: msg    ! string to be printed\n"
                    "    character(len=*), optional, intent(in) :: additional_msg",
                )
            destination.write_text(contents)
            copied.append(destination)
        objects = []
        for source in copied:
            output = source.with_suffix(".o")
            subprocess.run(
                ["gfortran", "-O0", "-ffree-line-length-none", "-c", "-J", str(work),
                 "-I", str(work), "-o", str(output), str(source)],
                cwd=work,
                check=True,
            )
            objects.append(output)
        main = work / "leaf_fixture.f90"
        main.write_text(program)
        executable = work / "leaf_fixture"
        subprocess.run(
            ["gfortran", "-O0", "-ffree-line-length-none", "-I", str(work),
             "-o", str(executable), str(main), *map(str, objects)],
            cwd=work,
            check=True,
        )
        output = subprocess.check_output([str(executable)], text=True)
    return output


def generate() -> dict:
    output = run_fortran(PROGRAM)
    values = dict(line.split() for line in output.strip().splitlines())
    values = {name: float(value.replace("D", "E")) for name, value in values.items()}
    leaf_inputs = dict(
        par=900.0, vcmax=90.0, jmax=150.0, lmr=1.0, fnps=0.1,
        gs0=100.0, gs1=9.0, gb=1e6, pressure=101325.0, co2=40.0,
        oxygen=21000.0, vapor=1000.0, leaf_temperature=298.15,
        co2_cpoint=4.0, kc=40.0, ko=30000.0,
    )
    payload = {
        "metadata": {
            "ctsm_revision": revision(ROOT),
            "fates_revision": revision(FATES),
            "compiler": subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0],
            "configuration": "C3/C4, FvCB1980/Johnson-Berry2021, Ball-Berry/Medlyn",
            "units": "FATES leaf routine units; pressures Pa, fluxes umol m-2 s-1",
        },
        "cases": [
            {"function": "saturation_specific_humidity", "inputs": {"temp_k": 298.15, "pressure_pa": 101325.0}, "expected": [values["qs"], values["es"]]},
            {"function": "rubisco_c3", "inputs": {"vcmax": 80.0, "ci_pa": 30.0, "oxygen_pa": 21000.0, "compensation_pa": 4.0, "kc_pa": 40.0, "ko_pa": 30000.0}, "expected": values["rubisco_c3"]},
            {"function": "rubp_c3", "inputs": {"absorbed_par": 900.0, "jmax": 150.0, "nonphotosynthetic_fraction": 0.1, "ci_pa": 30.0, "compensation_pa": 4.0}, "expected": values["rubp_c3"]},
            {"function": "rubp_c4", "inputs": {"absorbed_par": 900.0}, "expected": values["rubp_c4"]},
            {"function": "pep_c4", "inputs": {"ci_pa": 30.0, "kp": 20000.0, "pressure_pa": 101325.0}, "expected": values["pep_c4"]},
            {"function": "stomatal_conductance_ball_berry", "inputs": {"assimilation_for_stomata": 10.0, "net_assimilation": 10.0, "saturation_pa": values["es"], "vapor_pa": 1000.0, "intercept": 100.0, "slope": 9.0, "leaf_co2_pa": 35.0, "pressure_pa": 101325.0, "boundary_conductance": 1e6}, "expected": values["ball_berry"]},
            {"function": "stomatal_conductance_medlyn", "inputs": {"net_assimilation": 10.0, "saturation_pa": values["es"], "vapor_pa": 1000.0, "intercept": 100.0, "slope": 4.0, "stress_factor": 1.0, "leaf_co2_pa": 35.0, "pressure_pa": 101325.0, "boundary_conductance": 1e6}, "expected": values["medlyn"]},
            {"function": "solve_c3_ball_berry", "inputs": leaf_inputs, "expected": {"gross": values["leaf_gross"], "net": values["leaf_net"], "stomatal_conductance": values["leaf_gs"], "ci": values["leaf_ci"], "c13_discrimination": values["leaf_c13"]}, "rtol": 1e-7, "atol": 1e-7},
        ],
    }
    variants = (
        ("c3_medlyn", {"pathway": "c3", "stomatal": "medlyn"}, {"gs1": 4.0}),
        ("c3_gross", {"pathway": "c3", "assimilation": "gross"}, {}),
        ("c4_ballberry", {"pathway": "c4"}, {"kp": 20000.0}),
        ("c3_jb", {"pathway": "c3", "electron_transport": "jb"}, {}),
    )
    for prefix, options, changes in variants:
        payload["cases"].append({
            "function": "solve_leaf",
            "inputs": {**leaf_inputs, **changes},
            "options": options,
            "expected": {
                "gross": values[f"{prefix}_gross"],
                "net": values[f"{prefix}_net"],
                "stomatal_conductance": values[f"{prefix}_gs"],
                "ci": values[f"{prefix}_ci"],
                "c13_discrimination": values[f"{prefix}_c13"],
            },
            "rtol": 1e-7,
            "atol": 1e-7,
        })
    payload["cases"].append({
        "function": "canopy_gas_parameters",
        "inputs": {
            "pressure_pa": 101325.0, "oxygen_pa": 21000.0,
            "leaf_temperature_k": 298.15,
        },
        "expected": {
            "kc": values["gas_kc"], "ko": values["gas_ko"],
            "co2_compensation": values["gas_cpoint"],
        },
    })
    payload["cases"].append({
        "function": "leaf_biophysical_rates",
        "inputs": {
            "vcmax25top": 50.0, "jmax25top": 83.5, "kp25": 1e6,
            "nitrogen_scaler": 0.8, "leaf_temperature_k": 298.15,
            "daylength_factor": 0.9, "btran": 0.6,
            "params": {
                "vcmaxha": 65330.0, "jmaxha": 43540.0,
                "vcmaxhd": 149250.0, "jmaxhd": 152040.0,
                "vcmaxse": 485.0, "jmaxse": 495.0,
                "stomatal_intercept": 10000.0,
                "ball_berry_slope": 8.0, "medlyn_slope": 4.1,
            },
        },
        "expected": {
            "vcmax": values["rate_vcmax"], "jmax": values["rate_jmax"],
            "kp": values["rate_kp"], "gs0": values["rate_gs0"],
            "gs1": values["rate_gs1"], "gs2": values["rate_gs2"],
        },
    })
    payload["cases"].extend([
        {
            "function": "velocity_to_molar_conductance",
            "inputs": {"pressure_pa": 101325.0, "temperature_k": 298.15},
            "expected": values["molar_factor"],
        },
        {
            "function": "leaf_humidity_stomatal_resistance",
            "inputs": {
                "leaf_water_potential_mpa": -1.0, "humidity_scaler": 1.0,
                "leaf_temperature_k": 298.15, "canopy_vapor_pa": 1000.0,
                "canopy_pressure_pa": 101325.0, "boundary_resistance_s_m": 50.0,
                "stomatal_conductance_m_s": 0.005, "leaf_saturation_pa": values["es"],
            },
            "expected": values["leaf_resistance"],
        },
        {
            "function": "low_storage_respiration_factor",
            "inputs": {"storage_fraction": 0.4, "curvature": 0.5, "intercept": 0.8},
            "expected": values["storage_factor"],
        },
    ])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "gpu_ctsm/fixtures/leaf_reference.json")
    args = parser.parse_args()
    try:
        payload = generate()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Could not generate FATES leaf fixture: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
