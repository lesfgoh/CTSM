# Concurrent organic C/N transport

`biogeochem/organic_transport.py` ports the selected non-matrix, non-CWD
`SoilBiogeochemLittVertTranspMod` operator. Concentrations and reaction
increments have trailing `(layer, pool)` axes. The explicit grid contains
actual nodes and interfaces, including the deeper ghost layer; midpoint
inference would change the source stencil. Mixing uses the larger of current
and prior-year active-layer depths, source bioturbation/cryoturbation branches,
bedrock limits, optional latitude-dependent acceleration and the source
positive epsilon floor. Forcing recycling does not enable acceleration.

The Patankar matrix solves old concentrations plus reaction increments
concurrently. It retains signed advection, source top/bottom ghost equations
and the original sequential fold of below-bedrock material into the last
soil layer. Positivity is tested after solving and folding. A negative
reaction-only concentration is therefore not sufficient to reject the step.
The reported source transport tendency is calculated before folding.

The shallow-bedrock source stencil can have unequal coefficients on either
side of an internal face. Its diffusion operator can therefore exchange
mass numerically. Preserve source parity and record this exchange explicitly;
do not change the stencil silently or count this term as respiration.
`advective_exchange` and `diffusion_exchange` are positive exports and close
`sum((new-old-source)*dz) + exchanges = 0` separately for every pool.
Ghost-equation residuals are checked independently. Folding conserves the
post-solve mass, rather than removing an earlier stencil imbalance.

`tools/generate_organic_transport_fixture.py` extracts the pinned source
profile, coefficients, native tridiagonal solver and bedrock fold into a
compiled Fortran harness. Eighteen cases cover both advection directions,
frozen/zero mixing, tiny signed coefficients, prior-year active layers,
cryoturbation limits, shallow bedrock with initially empty deeper layers,
acceleration, a single physical layer and negative reaction-only candidates.
Twenty-two kernel tests compare coefficients, matrix bands, RHS, solutions,
tendencies and final concentrations, and check mass, gradients and batching.

`driver/soil_transport.py:soil_reaction_transport_step` connects reaction
sources to separate C and organic-N solves from the original stocks. It
selects the entire C/N state atomically after both final positivity checks
and independent column journals. Reaction flux validity gates the solve;
reaction-only candidate positivity does not. Reaction/transport layer
thicknesses and node depths must agree. Mineral reaction candidates are
carried forward explicitly, with no invented mineral transport.

This is an intermediate stage, not a complete soil/land record transaction.
Default nitrate leaching and precision control are now assembled in the
[soil checkpoint stage](soil_biogeochemistry.md). Optional fast nitrate movement,
methane/O2 evolution, cold initialization and the host's accepted-record
ordering remain required.

Nine connected stage tests cover limited/supplemented N, deferred litter,
independent C/N receipts, bedrock folding, rollback of every C/N field on
invalid oxygen/mixing/geometry, temperature and mixing AD versus finite
differences, column batching and a valid concurrent solve with a negative
reaction-only candidate. The combined organic-transport, reaction, gas,
scalar, decomposition and nitrogen selection passes **138 CPU FP64 tests**
(29.98 seconds). This focused run is not a full historical-model validation.
