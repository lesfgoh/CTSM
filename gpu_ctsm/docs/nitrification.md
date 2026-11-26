# Nitrification/denitrification potentials and soil anoxia

`biogeochem/nitrification.py` ports the numerical body of pinned
`SoilBiogeochemNitrifDenitrifMod`. Its inputs remain explicit soil, C/N and
methane-model fields; it does not synthesize methane oxygen state from
moisture or replace the methane producer/transport model.

`soil_anoxia` returns the unsaturated-oxygen anoxic fraction and field-capacity
relative diffusivity. It retains the source organic/mineral blend of
Millington–Quirk and Moldrup diffusion. Organic fraction is capped at one;
nonpositive organic_max selects one as in source. Pore radius uses the HLM
soilpsi in **MPa directly in the source expression**, with gravity from the
shared constants. Do not introduce a unit conversion absent from that code.
Oxygen consumption/concentration use mol/m3/s and mol/m3. Nonpositive
consumption gives zero anoxia while retaining field-capacity diffusivity.
Methane disabled gives zero anoxia and zero relative diffusivity. Unused
scratch diagnostics are zero in JAX; those undefined Fortran payloads are
not reference targets. Inactive oxygen concentration payloads are safely
ignored.

`nitrogen_gas_potentials` returns rates in gN/m3/s and diagnostic factors:

- Nitrification uses source pH 6.5, min(HR temperature scalar,1), the HLM
  moisture scalar and a maximum rate converted from per day to per second.
  Its NH4 decay potential is multiplied by the oxic fraction.
- Potential HR, **before nitrogen limitation**, supplies the carbon substrate
  for denitrification. Dry-soil bulk density in kg/m3 is augmented by
  liquid kg/m2 divided by layer thickness. Concentrations/rates then convert
  to ug/g-soil and ug/g-soil/day before the source power laws.
- Denitrification takes the smaller nitrate/carbon-substrate maximum,
  floors at zero and multiplies by anoxia. The optional frozen gate uses
  temperature <=273.15 K; the pinned module defaults that gate off.
- The diffusion-dependent gas-ratio factor uses unitless relative diffusivity
  **before** the source overwrites diffusivity with free-air O2 diffusion in
  m2/s. Molecular diffusion polynomials use Kelvin as written in source.
- Nitrate/CO2 falls back to 100 when mass-based potential CO2 production is
  <=1e-9. WFPS includes total soil water (including ice), while wet bulk
  density adds liquid only. WFPS is bounded to 0–100%; its ratio factor is
  floored at .1 without adding an upper cap absent from source.

At inactive zero bases, guarded nonnegative powers retain the source values
(including exponent zero) while providing finite conditional derivatives.
This does not claim global smoothness across substrate/temperature gates.
Physical/configuration-invalid inputs propagate invalid proposals rather
than repairing stocks or inventing oxygen. Methane-enabled calls require
explicit parameters and oxygen fields.

`tools/generate_nitrification_fixture.py` compiles the complete extracted
numerical body with original molecular/shared constants. The only inserted
statements copy diagnostics before overwrite; scientific expressions are
unchanged. Seventeen source cases cover mineral/organic diffusion, organic
limits, active/inactive oxygen, methane-off behavior, frozen boundaries,
substrate limits, WFPS and zero-exponent behavior. **21 CPU FP64 checks pass**
(3.96 seconds), including source diagnostics, distinct liquid/total-water
roles, conditional AD/finite differences, batching and invalid-boundary
propagation. Revision, compiler and source/shared-constant hashes are recorded
in `fixtures/nitrification_reference.json`.

Pinned defaults enable methane for non-None soil decomposition. Therefore
the methane/O2 producer, gas transport and cold initialization remain required
for that reconstructed configuration. Supplying synthetic oxygen is useful
for these isolated checks but does not complete a historical soil model.
See [soil_reactions.md](soil_reactions.md) for the assembled reaction driver
and its remaining transport/commit boundary.
