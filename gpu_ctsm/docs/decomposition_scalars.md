# Vertical soil-decomposition environmental scalars

`biogeochem/decomposition_scalars.py` ports the HLM soil-BGC water potential
producer and selected vertical branch of
`SoilBiogeochemDecompCascadeBGCMod:decomp_rate_constants_bgc`.

`decomposition_soil_potential` follows `HydrologyNoDrainageMod`: liquid water
in kg/m2 is converted to volumetric liquid, saturation is floored at .001,
and saturated suction in mm is multiplied by -9.8e-6 and saturation raised
to minus the hydraulic exponent. Potential is bounded to [-15,0] MPa; no
liquid gives -15 MPa. Source saturation has no upper cap. This boundary is
different from the root-extraction/phenology matric suction calculation.

`vertical_decomposition_scalars` consumes Kelvin temperature, MPa potential,
and decomposition-layer midpoint depth in metres. Parameters are explicit:
warm/frozen Q10, minimum/maximum water potential, depth e-folding, minimum
oxygen, and the normalization temperature. No parameter-file values are
inferred from the test fixture.

- Source Q10 uses the warm expression at and above 273.15 K, and a separate
  frozen Q10 below that boundary.
- Default normalization scales Q10 to match the CENTURY temperature response
  at 15 C. Alternatively select the literal CENTURY arctangent response,
  with its .01 lower limit, and disable Q10 normalization.
- Water response is the source logarithmic function between the explicit
  dry and wet thresholds. At or below the dry threshold it is zero; wetter
  than the wet threshold it is one.
- Oxygen is one unless methane and anoxia are enabled. The anoxic branch
  uses max(unsaturated oxygen stress, minimum oxygen), without adding an
  upper clip absent from the source.
- Depth response is exp(-z/e-folding).

The output retains separate uncapped HLM scalars. FATES fragmentation
separately clips temperature*moisture to [0,1]. Do not substitute the combined
depth/oxygen response into that interface. Source-invalid configurations,
nonfinite state and physically invalid parameters propagate invalid flags.
CENTURY response plus Q10 normalization, or anoxia without methane/stress,
raise configuration errors.

`tools/generate_decomposition_scalars_fixture.py` compiles the extracted soil
potential and vertical scalar blocks. Its 12 cases cover normalization,
warm/frozen boundaries, dry/wet limits, alternate CENTURY response, anoxia,
the source oxygen behavior and saturation limits. **15 CPU FP64 tests pass**
(3.81 seconds), including water-to-decomposition AD versus finite differences
and independent-column batching. Source hashes and compiler are recorded in
`fixtures/decomposition_scalars_reference.json`.

The selected per-pool rates and carbon-cascade/source-increment proposals are
now available in [decomposition.md](decomposition.md). The full soil-pool and
vertical-transport transaction is unfinished. Nonvertical/root-weighted
decomposition, acceleration/spinup modes, actual parameter-file mapping,
vertical transport and host timing remain to port. The environmental example
still accepts explicit HLM scalars; audit their source call/hold order before
replacing them with fresh endpoint calculations. Pinned CTSM's FATES default
is CENTURYKoven2013, a reconstruction assumption rather than recovered proof
of the historical ELM configuration.
