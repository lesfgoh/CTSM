# GPU port implementation decisions and source differences

This register records intentional choices that change behavior from the pinned
Fortran source, as well as known implementation differences that were not
confirmed as intentional. It complements the task-by-task [implementation
plan](implementation_plan.md) and detailed [source-order audit](source_record_order.md).

The local Fortran reference is the `src/` tree at CTSM commit
`9a8182b05348cac6a5ceb264f10cd96233d32503`, including FATES submodule
commit `c62abca2214059b2ed1710f596fb666365c63f61`. The checked-out
tracked Fortran source matches those revisions, and the CTSM `src/`
tree is identical to the one at `f302090ba`, cited by the cold-soil
initializer. Links into the FATES submodule use absolute permalinks at
that submodule commit, because the parent repository stores only the
submodule pointer and relative `src/fates` links do not resolve in the
GitHub file view. The original Cheng ELM–FATES experiment is a separate
historical reference with incomplete configuration evidence.

Read entries against the pinned Fortran branch named in each comparison.
The provisional Panama section records inputs that can change a trajectory
when the reference run uses another setting. Historical differences in
those inputs require original configuration evidence. Component fixtures
establish results only for their stated inputs, and replay acceptance
establishes behavior of the tested port configuration.

Status labels:

- **Intentional**: a documented choice was made for the GPU port.
- **Observed difference**: port behavior differs from source behavior; intent
or acceptability is not established.
- **Provisional**: a reconstruction or adapter assumption pending evidence.
- **Source parity pending**: behavior has not yet been compared from matched
native and GPU states/inputs.

Record the evidence and date for each entry. Attribute the decision to the user,
agent, or source/configuration evidence where known. Do not infer user approval
from the presence of code.

## Register

| ID | Area | Decision or difference | CTSM source behavior / reference | GPU port behavior | Reason and attribution | Evidence and status |
| --- | --- | --- | --- | --- | --- | --- |
| PHASE-001 | Frozen-soil update | General GPU phase solver uses enthalpy equilibrium; Panama example defaults to `clapp_hornberger`. | `SoilTemperatureMod.F90` first computes temperature using its thermal solve and current coefficients, then applies source melt/freeze gates. Normal soil ice melting is gated on candidate temperature above freezing; excess liquid can freeze below freezing subject to supercooling. | `decode_enthalpy(..., model='clapp_hornberger')` jointly solves phase and temperature from enthalpy. On the synthetic 272 K all-ice diagnostic it permits partial melting and a subfreezing final temperature. | Solving for liquid fraction at fixed enthalpy gives a conservative phase update with an implicit derivative on the active branch. This explains the solver's engineering tradeoff. The baseline snapshot `084469177` already documents conservation and the ordering difference. The implicit derivative is implemented in the solver. These are engineering benefits, and the original selection rationale and attribution remain unverified. GPU execution does not require the equilibrium formulation. | **Observed difference; source parity pending.** `source_record_order.md`; `phase_change.py`; `panama_replay.py` default at `build_replay_step`; isolated soil-ice diagnostic. |
| PHASE-002 | Panama source-order option | Added opt-in `--source-ordered-soil`; it is not the default. | Source applies phase gates after its sensible-temperature proposal and updates phase/temperature with source numerical coefficients. | The option holds phase masses during sensible heat, applies source-like gates, then applies a conservative temperature adjustment for updated phase heat capacity and enforces the physical energy budget. | Added after the synthetic cold-start diagnostic showed PHASE-001 behavior. This is a GPU-side adaptation, not a verbatim port of the Fortran equations. The author/agent decision is recorded as an engineering response; no evidence says the user selected it as Panama's production policy. | **Intentional adaptation; source parity pending.** `source_record_order.md`; `soil_thermal.py:143`; `soil_column.py`; CLI/config tests. A one-record Panama smoke was accepted. A matched Fortran trajectory has not been demonstrated. |
| THERMAL-001 | Energy after phase transfer | Source-ordered GPU path reports source-style heat receipt and separately checks physical enthalpy; the accepted temperature uses a conservative correction after phase transfer. | Native heat/phase update uses frozen coefficients and source `fact` expressions, with source-specific melt/freeze corrections. | GPU recalculates temperature using updated physical heat capacity to close the physical budget. A 3,000 W/m² synthetic complete-melt case leaves 64.43 W/m² physical residual under the native frozen-coefficient receipt before this correction. | Added because the physical energy acceptance gate otherwise rejects that stress case. Whether the correction matches native CTSM at production states remains unverified. | **Intentional adaptation; source parity pending.** `source_record_order.md`; `soil_thermal.py:143`; matched-state native heat/phase fixture still needed. |

| ID | Area | Decision or difference | CTSM source behavior / reference | GPU port behavior | Reason and attribution | Evidence and status |
| --- | --- | --- | --- | --- | --- | --- |
| ACCEPT-001 | Record commit | Apply atomic checkpoint acceptance and rollback. | CTSM executes the selected processes in host call order. The native call chain does not expose the port's single checkpoint acceptance interface. | One final flag selects the full proposed or previous checkpoint. The daily ledger resets only on acceptance, and the runner returns its pre-reset totals. | A failure late in the record must leave soil, vegetation, water and clocks at the same accepted time. Keeping the ledger receipt allows budget checks across daily resets. | **Intentional.** [Record runner](../src/gpu_ctsm/driver/source_record_runner.py), [rollback checks](../tests/test_source_record_runner.py), [native call order](source_record_order.md). |
| BIO-006 | Single-patch daily vegetation proposal | Reject publication when any active cohort retains pending allocation. | Native FATES runs its allocation and seed handling within the daily dynamics sequence. | The selected single-patch producer requires zero pending carbon before its candidate can be published. This guard applies to that producer. | The proposal needs a closed carbon budget before the record runner can reset daily accumulators. Rejection exposes unfinished allocation and prevents loss of pending carbon during the reset. | **Intentional scope guard.** [Daily vegetation proposal](../src/gpu_ctsm/driver/source_daily_vegetation.py), [daily vegetation tests](../tests/test_source_daily_vegetation.py). |

### Ordinary soil phase update in Fortran and JAX

The comparison below assumes ordinary soil with no snow or excess ice.

| Stage | Pinned CTSM Fortran | GPU equilibrium path |
| --- | --- | --- |
| Heat calculation | Solve the thermal matrix for a provisional temperature with the current phase masses and thermal coefficients. | Advance soil enthalpy with nonlinear backward Euler. The temperature used for conduction comes from the equilibrium phase inverse. |
| Phase decision | Enable melt only if ice is present and the provisional temperature exceeds freezing. Below freezing, allow freezing only if liquid exceeds the retention-based supercooling limit. | Use total water and enthalpy to solve for temperature, ice and liquid. The retention relation determines the equilibrium liquid amount in the mixed phase instead of acting solely as a freezing limit. |
| Phase energy and final temperature | Compute available phase energy from the temperature increment and matrix coefficient, including applicable surface-flux terms. Limit the mass transfer and convert remaining heat to temperature using the native coefficients. | Enforce the enthalpy relation directly. The incoming phase partition contributes to initial enthalpy, but there is no separate provisional-temperature gate on melting. |

This explains why equal initial water and energy do not imply equal outputs.
In the audit's isolated 272 K case, the GPU inverse creates liquid while
lowering temperature at fixed energy. The native phase rule would leave
ordinary ice unchanged if the provisional temperature stayed at 272 K.
The equilibrium formulation gives the port a common energy variable for
conduction and phase change, and a root that can be differentiated implicitly.
Those are properties of the implementation. The historical selection rationale
is unknown.

The opt-in source-ordered path restores the provisional-temperature gate.
It still uses the GPU prescribed-flux heat solve and a final temperature
correction based on updated physical heat capacity. See THERMAL-001 and
THERMAL-008 for the remaining differences.
[Fortran phase gates](../../src/biogeophys/SoilTemperatureMod.F90#L1314) ·
[Fortran phase energy](../../src/biogeophys/SoilTemperatureMod.F90#L1378) ·
[GPU phase inverse](../src/gpu_ctsm/biogeophys/phase_change.py) ·
[Isolated case and replay evidence](source_record_order.md)

### Isothermal equilibrium phase option (PHASE-004)

The optional isothermal inverse partitions enthalpy analytically. It
places mixed ice and liquid at 273.15 K and leaves no liquid in a
strictly subfreezing layer. The native ordinary-soil phase adjustment
can retain liquid below freezing according to the soil retention
relation. The GPU option therefore changes available liquid and thermal
state in cold soils. The closed-form inverse avoids the retention root
used by the Clapp–Hornberger option. This is an engineering property
of the implementation. Original selection rationale and attribution
remain unverified.
[GPU inverse](../src/gpu_ctsm/biogeophys/phase_change.py#L84) ·
[Native supercooling](../../src/biogeophys/SoilTemperatureMod.F90#L1329)

### Surface coupling in the source-ordered soil option (THERMAL-008)

The replay option in PHASE-002 passes prescribed boundary heat fluxes to
the sensible heat kernel. The wrapper leaves top-layer capacity scaling
disabled and uses the phase kernel's default zero surface flux slope.
The native top-soil phase energy includes the surface heat-flux temperature
derivative where applicable, and its thermal matrix can use `capr` scaling.
Consequently, even before the conservative temperature correction in
THERMAL-001, the option can compute a different amount of phase transfer
for the same proposed surface temperature. No matched native run has
isolated these effects. The wiring is verified from the source. The
original rationale for omitting these terms is unverified.
[GPU wrapper](../src/gpu_ctsm/biogeophys/soil_thermal.py#L143) ·
[GPU phase operator](../src/gpu_ctsm/biogeophys/phase_change.py#L41) ·
[Native phase energy](../../src/biogeophys/SoilTemperatureMod.F90#L1378)

### Phase handling outside the source-ordered soil heat step (PHASE-005)

With `source_ordered` selected, tiny-pond transfer skips the immediate
equilibrium inversion of topsoil. Groundwater drainage and excess-liquid
routing retain soil ice and reconstruct temperature from routed enthalpy
with the resulting liquid and ice masses. The equilibrium path applies
an additional phase inversion at these boundaries. The source-ordered
adapter therefore confines normal soil phase transfer to the heat step,
consistent with the pinned host's placement of thermal adjustment
before drainage. It retains GPU-specific water and heat routing. The
choice can alter subsequent temperature and ice impedance relative to
the equilibrium path. Existing production smoke evidence covers one
initial record. Matched native pond and drainage stages remain unverified.
[Topsoil transfer](../src/gpu_ctsm/driver/evolving_land.py#L99) ·
[Drainage routing](../src/gpu_ctsm/driver/groundwater.py#L112) ·
[Replay evidence](source_record_order.md)

## Integration and acceptance

### Fixed capacity for cohorts and patches (ARCH-003)

The GPU represents cohorts and patches in fixed size arrays with masks. Native
FATES links cohorts by height and patches by age. For example, restart
reconstruction allocates each cohort object before linking it, and patch
dynamics traverses older and younger neighbors through pointers. Native
population controls still apply. The port's storage limit adds a failure condition:
when a proposal exceeds available capacity, the transaction can reject and
retain the original state. This supports static array shapes for compilation.
Capacity and rollback tests cover the port behavior. The capacity at which
this affects trajectories depends on the caller and workload. Original
decision attribution is unverified.
[GPU cohort lifecycle](cohort_lifecycle.md) · [GPU patch dynamics](patch_dynamics.md) ·
[Fortran cohort allocation](https://github.com/NGEET/fates/blob/c62abca2214059b2ed1710f596fb666365c63f61/main/FatesRestartInterfaceMod.F90#L3329) ·
[Fortran patch traversal](https://github.com/NGEET/fates/blob/c62abca2214059b2ed1710f596fb666365c63f61/biogeochem/EDPatchDynamicsMod.F90#L3459)

### Adaptive physical steps and conditional gradients (PHYS-001, AD-003)

The selected GPU interval driver can subdivide a source interval and retry
a rejected physical proposal across coupled land physics. The native
adaptive soil water branch also retries substeps, but estimates error
from the change in each layer's net water flux times half the substep
length. It halves the soil substep when the maximum exceeds its upper
tolerance and the minimum step has not been reached. Thus the difference
is the scope and decision rule of adaptation. The accepted substeps can change the physical
trajectory relative to a native host step over the same interval. The
differentiable path reruns accepted physics with the selected grid held fixed.
This provides derivatives conditional on the recorded step and branch choices.
The policy serves bounded recovery and compiled differentiation. It applies
to callers of the adaptive interval driver. Caller bounds vary and the
original decision attribution is unverified.
[Interval design and verification](evolving_intervals.md) ·
[Fortran soil error estimate](../../src/biogeophys/SoilWaterMovementMod.F90#L1346)

### Panama canopy root search range (PHYS-002)

The replay sets a 230–350 K canopy search window after record 20,195 hit the
GPU solver's 340 K upper bound. The wider search allows candidates in a
previously rejected range while retaining the existing acceptance checks.
This is a numerical solver setting specific to the Panama replay. The
documented pinned replay and derivative checks establish GPU behavior.
A matched native result for the hot state remains open.
[Failure investigation and checks](implementation_plan.md) ·
[Replay binding](../examples/panama_replay.py)

### Ground temperature search range (PHYS-003)

The GPU fractional land root search ceiling increased from 330 to 350 K
after the surface root at Panama record 4,789 fell just outside its range.
This is separate from the canopy bound in PHYS-002. The expansion allows
a warmer root to be attempted under the existing convergence and budget
checks. Records 4,789–4,800 passed in the documented rerun. That evidence
addresses the GPU numerical limit. A matched Fortran comparison is pending.
[Pinned replay evidence](implementation_plan.md)

### Soil humidity branch selection (PHYS-004)

After record 2,551 failed the GPU surface temperature solve, the fractional
land solver began selecting the CTSM humidity branch from the stored soil
temperature and holding it fixed during each substep's nonlinear solve.
This changes the residual from the earlier GPU trial dependent selection.
The branch input follows the source audit. The GPU nonlinear solve remains
a separate numerical implementation. The documented rerun accepted records
2,551–2,562. Full host parity is pending.
[Pinned replay evidence](implementation_plan.md)

### Fixed aerodynamic transfer in the baseline land step (PHYS-005)

The baseline GPU land step holds supplied aerodynamic transfer coefficients
fixed during the canopy and ground solve. Native `CanopyFluxesMod` updates
Monin–Obukhov stability within its canopy iteration. With stability feedback
active in the native case, fixing transfer can change sensible heat and
evaporation even with identical initial coefficients. The GPU also offers a
surface canopy callback that solves stability alongside canopy exchange.
This entry applies to the fixed-transfer baseline, not callers that select
the coupled stability callback. The prescribed vegetation preparation also
accepts an explicit stability parameter, `zeta`, with neutral zero as its
default. Its bare and vegetated profiles both use that supplied value.
[Vegetation boundary](vegetated_land.md#source-boundary-and-area-convention)

Original attribution and matched native
trajectory evidence are unverified.
[Baseline and optional callback](coupled_land.md) ·
[Fortran stability update](../../src/biogeophys/CanopyFluxesMod.F90#L1385)

### Panama record budget acceptance (ACCEPT-002)

The replay compares the absolute record residuals against strict limits
of 1e-7 mm water, 1e-4 W/m² energy, 1e-8 gC/m² carbon and 1e-9 gN/m²
nitrogen. Reaching a limit fails the corresponding check. CTSM
`BalanceCheckMod` checks distinct diagnostics and includes startup
conditions. For example, the native column water stop check uses
a residual greater than 1e-5 mm after its skip window. These are
different acceptance contracts. The numeric limits alone cannot establish
relative strictness across diagnostics with different definitions.
The GPU choice controls replay continuation and checkpoint publication.
Original attribution for the specific numbers is unverified.
[Replay acceptance](../examples/panama_replay.py#L791) ·
[Fortran water check](../../src/biogeophys/BalanceCheckMod.F90#L609)

### Separating physical integration from ecosystem proposals (ORDER-002)

In pinned `clm_driver.F90`, `EcosystemDynamicsPreDrainage` runs before
`HydrologyDrainage`. The host then calls `EcosystemDynamicsPostDrainage`,
daily `clm_fates%dynamics_driv` when due, `ch4`, and the scheduled
`SurfaceAlbedo` update in that order. The GPU replay
first obtains both physical snapshots, then proposes reactions with
pre-drainage state and nitrate leaching with post-drainage state. It commits
them with the rest of the record. This preserves the intended data dependencies
and enables atomic rollback. It changes execution order and requires care
when adding a process whose output can feed back into the same drainage
calculation. The December restart comparisons establish GPU replay
equivalence for the tested scheduling changes. Matched native host parity is
pending.
[Native pre-drainage call](../../src/main/clm_driver.F90#L1075) ·
[Native drainage and post-drainage calls](../../src/main/clm_driver.F90#L1148) ·
[Source-order audit and replay evidence](source_record_order.md)

## Solvers, radiation and vegetation

### Leaf internal CO₂ root (AD-001)

The port uses 54 bisection iterations on a bracket and differentiates the
converged root implicitly. Its fixed iteration count supports compiled batches.
Native `LeafLayerPhotosynthesis` starts by updating Ci with the predicted
value from `CiFunc`. If the iteration reaches its limit, it calls
`CiBisection`. The GPU starts directly with bisection and requires its
bracket and residual checks to pass for lit leaves.
The resulting root can agree when both methods solve the same residual, while
bracketing and convergence failures can differ. This choice applies to the
GPU leaf root generally. Original decision attribution is unverified.
[Leaf solver](../src/gpu_ctsm/biogeophys/photosynthesis.py) ·
[Fortran iteration and fallback](https://github.com/NGEET/fates/blob/c62abca2214059b2ed1710f596fb666365c63f61/biogeophys/LeafBiophysicsMod.F90#L1365) ·
[Panama bracket investigation](implementation_plan.md)

### Respiration dependent leaf CO₂ bracket (AD-006)

The GPU bisection now extends its upper bound using the respiration
limit and the maximum resistance from FATES `CiMinMax`. At Panama
record 128 the previous bracket ended at 2 kPa for the failing leaf,
while the independently compiled native leaf routine returned
294,912.414777 Pa. The bound change admits the native diffusion root
for this zero-capacity leaf without changing the residual tolerance.
It adapts the GPU search policy in AD-001 and applies to the general
leaf solver. The isolated native and GPU comparisons and resumed
January replay support this case. Commit `9a8182b05` (2026-11-29)
records the integrated bracket change. Individual decision attribution
is unverified.
[GPU bracket and acceptance](../src/gpu_ctsm/biogeophys/photosynthesis.py#L168) ·
[Native comparison and replay evidence](implementation_plan.md)

### Coupled canopy temperature and humidity root (AD-002)

The GPU canopy solver uses bounded Newton proposals for a coupled
temperature and humidity residual, with an implicit root derivative.
Fortran `CanopyFluxesMod` iterates leaf temperature and atmospheric
stability within its host loop. These update and stopping rules can
produce different convergence outcomes even with matched inputs.
The generic GPU temperature range is 230–340 K. Panama widens it as
described in PHYS-002. Original decision attribution and full matched
host convergence parity are unverified.
[GPU solver](../src/gpu_ctsm/biogeophys/canopy_energy.py#L208) ·
[Fortran iteration](../../src/biogeophys/CanopyFluxesMod.F90#L1028)

### Soil suction derivatives at clipping bounds (AD-005)

The GPU soil hydraulics path follows the native forward clipping rules for
relative saturation and minimum suction. Automatic differentiation follows
the implemented clipped expression. The source separately codes derivative
approximations. These can give different sensitivities even where forward
suction agrees. The choice makes the GPU derivative consistent with its
forward equation where the derivative exists. Attribution is unverified.
[Soil column contract](soil_column.md)

### Norman scattering validity policy (RAD-001)

For each band and direct or diffuse stream, native `FatesNormanRadMod`
adds the signed closure error to the corresponding albedo when its
magnitude is strictly between 1e-9 and 0.15, or strictly above 0.15.
For large errors it logs diagnostics when debugging is enabled and
still applies the correction. Exactly 0.15 takes neither branch.
The GPU exposes both the raw imbalance and correction.
Its strict policy rejects a raw absolute residual above 0.15, even if the
correction would close the budget. The alternative source policy uses a
separate validity flag and retains its own convergence and finite-value
checks. This choice changes which optical proposals callers can commit.
The documented purpose is to expose large errors before correction hides
them. Original decision attribution is unverified.
[Fortran albedo correction](https://github.com/NGEET/fates/blob/c62abca2214059b2ed1710f596fb666365c63f61/radiation/FatesNormanRadMod.F90#L911) ·
[Radiation contract](radiation.md) ·
[Validity checks](../src/gpu_ctsm/radiation/norman.py#L321)

### Ground shortwave budget across changing snow area (RAD-002)

The baseline strict ground budget requires thermal absorption on current
surface fractions to agree with the optical absorption within the supplied
tolerance, which defaults to 1e-6 W/m². Native CTSM can retain optical
absorption from the cached albedo fractions while using current flux
fractions for thermal storage and surface energy. A change in snow area
can therefore cause the strict GPU budget to reject a proposal that the
native split accounts for. The optional source policy reconstructs the
cached optical mean independently and reports the area exchange separately.
Neither policy changes the supplied absorption to force closure. Original
attribution for the baseline choice is unverified.
[GPU budget policies](../src/gpu_ctsm/radiation/ground_budget.py#L18) ·
[Native budget comparison](source_record_order.md)

### Single layer canopy isotope diagnostic (VEG-001)

The native aggregation excludes the final active layer from isotope weighting
and leaves the single layer diagnostic unassigned. The GPU preserves the
weighting range and returns zero when the weight sum vanishes. This defines
a diagnostic value for downstream consumers while leaving assimilation and
conductance calculations separate. The canopy fixture documentation identifies
the single layer exception. Original attribution is unverified.
[Implementation and fixture notes](../README.md) ·
[Canopy aggregation](../src/gpu_ctsm/biogeophys/canopy.py)

### Recruitment height inverse derivatives (VEG-002)

The Martinez-Cano height inverse preserves the native diameter value and its
reported diagnostic slope. JAX differentiation follows the actual inverse
value, whose derivative differs from the native diagnostic expression.
The plan explicitly separates source diagnostic slopes from derivatives used
for trait sensitivity. This can change a gradient if downstream code would
otherwise use the diagnostic slope. The documented compiled comparisons
cover native values and diagnostics. Original attribution is unverified.
[Recruitment and height inverse evidence](recruitment.md)

### Rejecting a rare land-use fusion with the same donor and target (VEG-003)

The GPU follows the source target selection, then rejects a transfer when
the selected target aliases its donor. The guard preserves the original
state and avoids redirecting land-use area and carbon to a different patch.
A focused GPU test covers the rejection. The outcome of the aliased native
call is unverified. Original decision attribution is unverified.
[Patch dynamics and guard evidence](patch_dynamics.md)

### Held water stress at fraction bounds (VEG-004)

The GPU patch history clips its held mean water stress to [0, 1] before
publishing it. Flash-1017 traced the rejection at Panama record 11,953
to roundoff in this mean, and the integrated fix kept it within the
mortality input domain. The native FATES history reads the running mean
directly at the cited output boundary. This GPU publication guard can
change an endpoint value and whether the downstream proposal is accepted.
The agent log reports ten focused tests and an accepted replay of that
record. Matched native behavior at the failing state remains unverified.
[GPU clamp](../src/gpu_ctsm/demography/patch_history.py#L133) ·
[Native running summary update](https://github.com/NGEET/fates/blob/c62abca2214059b2ed1710f596fb666365c63f61/main/FatesInterfaceMod.F90#L2335) ·
[Native history read](https://github.com/NGEET/fates/blob/c62abca2214059b2ed1710f596fb666365c63f61/main/FatesHistoryInterfaceMod.F90#L3529) ·
[Attribution and replay evidence](agent_run_log.md#2026-11-26)

### Prescribed phenology and fixed vegetation topology in prototypes (VEG-005)

The coupled vegetation prototypes can hold cohort topology fixed and
supply phenological drop and flush from the caller. This allows heat,
water and carbon allocation to be checked while geometry evolves within
the existing cohorts. Native FATES can calculate phenology and change
cohort and patch inventories through daily dynamics. The prototype
restriction changes trajectories whenever those processes would change
the state. This scope applies to fixed-topology examples and benchmarks. Some of
those callers also prescribe cohort stratum IDs, so fixed membership can
hold shading and host roughness weights in a configuration that dynamic
canopy reorganization would change.
The standalone Panama path includes separate demographic wiring.
Original attribution of the prototype scope is unverified.
[Vegetated land stages](vegetated_land.md) · [Prescribed strata](stratified_canopy.md) ·
[Prototype scope](implementation_plan.md)

### Nonhydraulic root and canopy coupling (VEG-006)

The selected vegetation boundary computes root stress and extraction
through the nonhydraulic FATES branch with salinity disabled. It uses
that stress in canopy exchange. Native CTSM–FATES also offers plant
hydraulic feedback. When enabled in a reference run, that feedback can
change stomatal limitation and the layer distribution of water demand.
The GPU selection is an explicit branch restriction. Its component
comparisons cover the supported nonhydraulic equations. This entry
defines the scope of those comparisons. Original attribution is
unverified.
[Root boundary scope](pft_roots.md) · [Canopy energy scope](canopy_energy.md)

## Thermal physics, hydrology and snow

### Top layer heat capacity (THERMAL-002)

The native thermal matrix can scale the top layer timestep to capacity
factor using geometry and `capr`. The GPU prescribed flux heat kernel defaults
to physical heat capacity and exposes optional `surface_capr` scaling.
The default ties the heat ledger directly to physical energy storage. It can
give a different top layer temperature and affect phase decisions even with
matched boundary fluxes. The kernel reports the physical residual separately
when the scaling is requested. Original decision attribution is unverified.
[Native matrix](../../src/biogeophys/SoilTemperatureMod.F90#L1898) ·
[GPU heat kernel](../src/gpu_ctsm/biogeophys/soil_thermal.py)

### Heat capacity of completely frozen pond water (THERMAL-003)

The optional conservative pond freeze path uses ice heat capacity for
cooling after complete freezing. Fortran `PhaseChangeH2osfc` uses liquid
heat capacity for that step. It transfers all pond water to snow and
adjusts pond temperature by `-temp1*hfus/(dtime*dhsdT-c_h2osfc)`,
using the remaining freeze deficit, the surface heat-flux slope and
the liquid pond heat capacity. The native comment says the ice heat
capacity would cause errors in its existing balance check. The port
also exposes a separate source formula. The conservative route changes
the temperature and sensible heat of exported ice and accounts for it in
the land energy ledger. The compiled Fortran fixtures cover the separate
source operator. Original attribution is unverified.
[Pond freezing and validation](coupled_land.md#pond-freezing-and-transfer-to-snow) ·
[Fortran complete-freeze update](../../src/biogeophys/SoilTemperatureMod.F90#L1079)

### Ground exchange temperature coupling (THERMAL-004)

The GPU baseline solves an implicit root that matches the trial surface
exchange temperature to the advanced soil, snow or pond state. The
fractional driver solves three temperatures with area fractions held
during the step. The solve retains sequential water advection and phase
updates, and re-evaluates canopy fluxes for trial boundary conditions.
Native CTSM's thermal stage instead consumes host surface fluxes and
their temperature derivatives within its thermal matrix and phase
sequence. This difference can change fluxes and within-step surface
feedback even in snow-free columns. The port choice couples exchange to
the advanced storage and tests temperature and whole-land energy
residuals separately. Full host-order parity and original attribution
are unverified.
[GPU coupling contract](coupled_land.md#solve-and-energy-accounting) ·
[Fortran thermal stage](../../src/biogeophys/SoilTemperatureMod.F90)

### Time discretization of equilibrium soil heat (THERMAL-005)

The GPU equilibrium heat kernel solves a nonlinear backward Euler step in
enthalpy using physical layer capacities. This is the heat integrator for
the isothermal and Clapp–Hornberger equilibrium options, when routed through
the soil column's equilibrium branch. Native CTSM uses a Crank–Nicolson
thermal matrix and a subsequent phase adjustment. The time discretization
can change transient temperatures even when no phase transfer occurs.
The enthalpy formulation supports the shared heat ledger and couples phase
and conduction in one solve. The port also has a separate linear heat
kernel. Original decision attribution and matched host trajectory parity
are unverified.
[GPU equilibrium integrator](../src/gpu_ctsm/biogeophys/soil_phase.py#L25) ·
[Native thermal method](../../src/biogeophys/SoilTemperatureMod.F90#L60)

### Ice-free soil column validity (THERMAL-006)

The baseline soil column with phase change disabled rejects an initial
state containing ice or soil below 273.15 K. The corresponding linear
heat solve also checks the final temperature. This is a scope guard on
the GPU baseline. Native CTSM can advance subfreezing soil through its
phase adjustment, and the port's explicit phase options have their own
validity rules. The guard can reject states before the source root
activity threshold of 271.15 K would exclude liquid uptake. The
documented reason is to keep the baseline within its supported phase
assumptions. Original attribution is unverified.
[Column contract](soil_column.md) ·
[Baseline validity](../src/gpu_ctsm/driver/soil_column.py#L130) ·
[Native phase step](../../src/biogeophys/SoilTemperatureMod.F90)

### Canopy water enthalpy convention (THERMAL-007)

The GPU land ledger assigns intercepted liquid zero stored sensible heat
and assigns intercepted snow a latent store of minus the heat of fusion
times snow mass. Incoming precipitation sensible heat and the sensible
heat carried by root water enter canopy exchange. This is an explicit
accounting choice for the port's coupled water and energy budgets. The
native canopy also has a separately configurable biomass heat-storage
equation with leaf and stem capacities. The GPU ledger described here
does not implement that equation, so configurations with native biomass
storage enabled can differ in the timing of sensible heat release.
Original attribution and a matched canopy storage comparison remain
unverified.
[GPU ledger convention](coupled_land.md#solve-and-energy-accounting) ·
[GPU heat terms](../src/gpu_ctsm/driver/land.py#L92) ·
[Native biomass storage](../../src/biogeophys/CanopyFluxesMod.F90#L714)

### Surface water bucket (HYDRO-002)

The baseline surface router uses source infiltration capacity, mixes water
and sensible heat, and sends water beyond depression storage to runoff.
Native `SurfaceWaterMod` computes pond runoff from storage above its
threshold, multiplied by the wet rate and connected fraction, capped by
the excess available over the timestep. Its separate pond-to-soil drainage
uses the top-layer hydraulic gradient and caps the flux by inundated
infiltration capacity and pond water supply. The baseline GPU bucket
replaces these separate native treatments. The choice changes surface
storage and timing of infiltration and runoff. The baseline documentation
identifies it as chosen routing. Original attribution is unverified.
[Hydrology baseline and scope](hydrology_and_phase.md) ·
[Fortran runoff](../../src/biogeophys/SurfaceWaterMod.F90#L525) ·
[Fortran pond drainage](../../src/biogeophys/SurfaceWaterMod.F90#L610)

### Dry layer deficit redistribution (HYDRO-003)

The optional GPU Richards correction scans from top to bottom after the
root solve. It brings negative candidate liquid to zero, debits deeper
layers and records the transfer in adjacent interface fluxes. It rejects
a remaining bottom debit above the existing water tolerance. Native
`SoilHydrologyMod` replenishes to `watmin`, adjusts water-table depth when
a transfer crosses its designated layer, and includes bottom-layer
recovery from upper layers and aquifer water in the cited branch.
The GPU correction itself supplies none of those extra recovery routes.
This choice preserves the layer water ledger and can change fluxes or
rejection behavior. The documented record 2,534 replay and focused tests
cover the GPU recovery. Matched native state and flux evidence remains
open.
[GPU redistribution](../src/gpu_ctsm/biogeophys/soil_water.py#L155) ·
[Native redistribution](../../src/biogeophys/SoilHydrologyMod.F90#L1340) ·
[Replay evidence](implementation_plan.md)

### Heat carried by excess soil water (HYDRO-004)

After its solve, the cited Fortran loop visits layers from the bottom
through layer 2. It caps each at effective porosity times layer
thickness in millimetres and credits the excess to the layer above.
This loop leaves excess in layer 1 for separate host handling. The
optional GPU saturation path uses the same interior transfer direction
and exports top-layer excess to explicit surface storage. The GPU extension mixes incoming water enthalpy into
each receiving layer before exporting further excess at the mixed
temperature. It holds ice fixed during routing and follows with phase
adjustment. The surface return can overflow to runoff and is not
reinfiltrated in that step. This preserves the coupled water and heat
ledgers and differs from native thermal ordering. The compiled source
fixture covers the interior water transfer. Coupled heat and top export
are covered by GPU ledger tests. Original attribution is unverified.
[Redistribution and validation](subsurface.md) ·
[Fortran interior oversaturation loop](../../src/biogeophys/SoilWaterMovementMod.F90#L1404)

### Aquifer drainage heat and depth limits (HYDRO-005)

The GPU RSUB_TOP adapter exports sensible heat at each donor layer's
temperature and mixes aquifer return heat into the receiving soil. It
invalidates unfunded removal and proposals whose raw water-table depth
falls outside 0–80 m, even though the returned depth is clipped as in
the native branch. These extensions change thermal state and can reject
a step that native clipping would allow. They keep donor heat and supply
constraints explicit. The documented composed tests cover the combined
outgoing heat and surface export ledger. Original attribution is
unverified.
[Aquifer drainage and validation](subsurface.md)

### Nonlinear Richards liquid flow solve (HYDRO-006)

The GPU Richards operator iterates the implicit layer mass residual and
uses implicit differentiation of the converged root. The cited native
soil water movement branch linearizes conductivity and suction about a
water increment and solves a tridiagonal system. These discretizations
can return different fluxes and liquid stores for the same initial
state and boundary demands. The GPU formulation makes mass closure an
explicit convergence criterion and supports derivatives with respect to
parameters and boundary fluxes. Source-inspired potential and boundary
options do not replace this nonlinear solver. Original attribution and
full matched-step parity are unverified.
[GPU Richards operator](../src/gpu_ctsm/biogeophys/soil_water.py#L97) ·
[Native linearization](../../src/biogeophys/SoilWaterMovementMod.F90#L474)

### Below-column Darcy boundary (HYDRO-007)

The GPU offers a harmonic/gap conductivity closure for a water table below
the soil column. With the optional source interior equilibrium potential
enabled, the boundary sets departure from equilibrium to zero at the extra
midpoint node. It still uses the GPU boundary closure, while the cited
native movement scheme includes an extra aquifer unknown in its matrix.
This is a documented numerical baseline and can change recharge and
capillary fluxes. Stationary equilibrium tests cover the matched no-demand
case. They do not resolve transient host agreement. Original attribution
is unverified.
[Water table boundary and evidence](subsurface.md) ·
[Native matrix size](../../src/biogeophys/SoilWaterMovementMod.F90#L528)

### Strict standalone groundwater boundary policy (HYDRO-008)

The standalone table advance defaults to strict treatment of crossings
and unresolved boundary recharge. The native WaterTable and Drainage
sequence can accept deep recharge that brings the diagnosed table into
soil, then locate the containing layer during drainage. The coupled GPU
driver selects source boundary semantics and checks the independent
storage ledger. The standalone default retains the stricter acceptance
contract for callers without that ledger. Compiled fixtures and GPU tests
cover the crossing and distinguish strict and source modes. Original
attribution is unverified.
[Boundary behavior and verification](subsurface.md#source-table-boundary-behavior-and-physical-conservation)

### Held aquifer during adaptive soil substeps (HYDRO-009)

The deferred groundwater adapter holds the aquifer state during adaptive
soil substeps and journals signed bottom water and heat transfers. It
applies integrated recharge to the original table once and then drains
over the source record duration. This preserves the native distinction
between recharge preparation and record-length drainage. With multiple
GPU substeps, the boundary never sees an intermediate aquifer update,
although soil and bottom flux can change. The choice avoids repeating a
native record operation on the adaptive grid. It can affect exchange
relative to a coupled solve from the same initial state. Existing replay
evidence covers the adapter's bounded trajectories. Matched native
boundary fluxes and individual attribution remain unverified.
[Deferred groundwater contract](../src/gpu_ctsm/driver/deferred_groundwater_record.py) ·
[Replay evidence](implementation_plan.md)

### Standalone deep aquifer baseflow supply cap (HYDRO-010)

The baseline deep aquifer computes exponential requested baseflow and
limits the accepted flux to available aquifer water divided by timestep.
It returns the difference as limited baseflow and uses the accepted
flux for depth and donor heat. The baseline documentation identifies
the explicit cap and heat ledger as extensions to the source-derived
below-column rate. The cap can reduce discharge in a supply-limited
step. This is distinct from the unfunded-removal rejection in the
RSUB_TOP adapter (HYDRO-005). Original attribution and native results
for a matched depleted-aquifer case remain unverified.
[Baseline fidelity boundary](hydrology_and_phase.md) ·
[GPU supply cap](../src/gpu_ctsm/biogeophys/aquifer.py#L53)

### Permeable overrides below a truncated soil column (HYDRO-011)

The GPU defaults to zero hydraulic flux when dry thermal layers extend
below the active soil. It also permits explicit free drainage or aquifer
exchange at that hydraulic interface. The cited native soil water
movement namelist requires zero lower flux with `use_bedrock`. When a
caller deliberately selects a permeable boundary, the GPU can export
water and sensible heat without depositing either in the rock layers.
The override changes the supported boundary conditions and is separate
from the pinned thermal rock constants. Original attribution is unverified.
[GPU boundary contract](subsurface.md) ·
[Native namelist guard](../../src/biogeophys/SoilWaterMovementMod.F90#L181)

### Microtopographic pond-area inversion (HYDRO-012)

Native `BulkDiag_FracH2oSfc` starts the pond depth at zero and takes
ten Newton steps to match the surface water store. The derivative of
the storage equation is the Gaussian submerged fraction, which the
routine then evaluates at the final depth to report pond area. For
stores at or below 1e-8 mm, it bypasses the solve, sets area to zero,
and schedules a soil transfer of storage divided by timestep. The GPU
default uses forty iterations and checks the residual, allowing convergence
for smaller nonzero ponds where the native iteration budget can leave
an inaccurate area. The Gaussian CDF uses erfc for lower-tail accuracy.
Callers can request ten iterations for the source comparison. The
iteration and acceptance choices can change pond area and the fraction
of ground exchanging heat and vapor. The source tiny-store cutoff remains
1e-8 mm. Compiled fixtures include a native nonconvergence case. Original
decision attribution is unverified.
[Algorithm and fixture scope](coupled_land.md#microtopographic-surface-area-building-blocks) ·
[GPU inversion](../src/gpu_ctsm/biogeophys/surface_fractions.py) ·
[Original Fortran loop](../../src/biogeophys/SurfaceWaterMod.F90#L249)

### Snow activation energy (SNOW-001)

The documented evolving-cover path preserves stored snow energy when
activating a resolved layer from unresolved snow. The native transition
sets the first resolved layer to `min(Tfreeze, Tair)`. Preserving energy avoids a storage
jump during the representation change and can leave a different temperature
for subsequent heat exchange. The selected resolved class is held through
the interval. This entry applies to the conservative evolving-cover path.
The source thermal reset and its energy accounting remain separate parity
work. Original decision attribution is unverified.
[Evolving snow activation and scope](coupled_land.md) ·
[Fortran layer initialization](../../src/biogeophys/SnowHydrologyMod.F90#L1003)

### Snowpack collapse heat and phase coupling (SNOW-002)

The conservative evolving-land path retains the source ordinary-soil
destination for liquid from a collapsing pack. For ordinary soil, native
collapse triggers when flux fraction times snow depth falls below the
minimum layer thickness or when bulk density falls below 50 kg/m³. The GPU
also carries the
liquid's sensible heat into the top soil, retains ice enthalpy in the
unresolved snow store and follows the transfer with shared soil and snow
phase equilibration. The resolved snow exchange uses the pre-collapse
surface for that interval. This ordering preserves the GPU land water
and heat ledger and can change post-collapse temperature, melt and
drainage timing relative to the native host sequence. Composed GPU tests
cover the transfer and collapse-to-thaw behavior. Exact native thermal
ordering and original decision attribution remain unverified.
[Collapse operator and coupled trajectory](coupled_land.md) ·
[Fortran collapse condition](../../src/biogeophys/SnowHydrologyMod.F90#L2332)

### Thermal receiver after source snow topology (SNOW-003)

The optional source snow adapter applies the ordered topology proposal,
then uses the GPU joint Clapp–Hornberger phase and pore solve to
equilibrate receiving soil and collapsed ice. It sends meltwater and
pore excess to explicit pond storage with enthalpy. This couples the
native topology proposal to the GPU storage contract. The native host
uses a lagged thermal and phase update, so receiver temperatures and
water routing can differ. The adapter reports the source topology
energy change separately, including the low-ice receiving-temperature
effect. This choice is distinct from the conservative legacy collapse
path in SNOW-002. Full native thermal parity and original attribution
remain unverified.
[Source snow topology and receiver integration](snicar.md)

### Baseline snow layer remapping and surface exchange (SNOW-004)

The baseline layered snow path remaps water and enthalpy by geometric
overlap to target thicknesses. A deep pack uses thicker layers when it
fills the fixed array. Native snow topology instead applies its layer
combination and division rules, traversing from the top and updating
the active layer count as layers split. The GPU remap preserves column mass and
energy, but can change vertical profiles and subsequent conduction and
drainage. This baseline also assumes complete ground cover during a snow
step and defers the pond boundary until the following step after ponding,
which can change exchange relative to native fractional surfaces.
These choices apply to the baseline path. SNOW-003 covers the alternative
that consumes source topology. Original attribution is unverified.
[Baseline snow algorithms](coupled_land.md#layered-snow) ·
[GPU remapper](../src/gpu_ctsm/biogeophys/snow_layers.py) ·
[Fortran division loop](../../src/biogeophys/SnowHydrologyMod.F90#L2666)

### Shared equilibrium for unresolved snow and topsoil (SNOW-005)

When the equilibrium heat path includes unresolved snow, the GPU inverts
a shared soil and snow enthalpy using the Clapp–Hornberger soil phase
law. The unresolved reservoir remains ice below freezing and releases
meltwater separately at freezing. This retains native shared heat capacity
and melt priority while changing how the temperatures and phases are
solved. Native CTSM applies its lagged phase adjustment after the thermal
proposal. The shared inverse can change melt timing and topsoil temperature.
This choice applies to the heat step with unresolved snow present, including
when no topology event occurs. Original attribution and matched host
trajectory evidence are unverified.
[Shared phase inverse](../src/gpu_ctsm/biogeophys/unresolved_snow.py#L110) ·
[Heat coupling and validation](coupled_land.md)

## Biogeochemical coupling

### Effective root uptake for methane over adaptive steps (BIO-007)

The selected single patch adapter derives methane's effective uptake from
accepted layer extraction integrals divided by accepted total transpiration.
It passes record mean transpiration and sets uptake to zero when transpiration
is zero. This carries the GPU substep transport into the methane boundary.
The native methane calculation consumes the host effective transpiration
roots, separately from the anatomical roots used for diffusion. The GPU
aggregation can differ when uptake changes within a record. The cited adapter
requires patch-specific integrals for an equivalent multipatch treatment.
A matched native record comparison remains open.
[Physical transport and methane binding](tropical_validation.md) ·
[Native boundary inputs](methane.md#aerenchyma-and-ebullition)

### Nitrate runoff with a dry mixing layer (BIO-008)

The native nitrate runoff expression divides by surface mixing water
in the selected leaching branch. The GPU defines surface nitrate export
as zero when that store is dry and surface runoff is zero. Subsurface
leaching can still proceed if its independent water denominator is valid.
The guard preserves rejection when surface runoff is positive with a dry
mixing layer. It avoids an undefined surface expression without masking
the separate subsurface export. The Panama groundwater replay exposed
this case at record 2,535. The plan reports 24 focused leaching tests and
a replay that continued through cursor 3,408. Commit `9a8182b05`
(2026-11-29) records the integrated guard. Individual decision attribution
is unverified.
[GPU leaching](../src/gpu_ctsm/biogeochem/nitrogen_leaching.py#L34) ·
[Native runoff formula](../../src/soilbiogeochem/SoilBiogeochemNLeachingMod.F90#L234) ·
[Pinned replay evidence](implementation_plan.md)

### Organic transport exchange in budget acceptance (BIO-009)

The GPU retains the native organic transport stencil, including the
potential for a numerical mass exchange at shallow bedrock. The coupled
GPU acceptance ledger explicitly books the signed advection and diffusion
exchange for carbon and nitrogen before testing closure. This choice
changes the acceptance accounting, while the represented transport
continues to use the source stencil. It prevents a native stencil
imbalance from being attributed to respiration or counted as an unexplained
loss. Compiled fixtures cover the stencil and fold, and GPU stage tests
cover journal closure. A comparison to native host budget acceptance is
pending.
[Native stencil and validation](organic_transport.md) ·
[GPU acceptance ledger](../src/gpu_ctsm/driver/soil_transport.py#L57)

## Offline forcing

### Offline solar geometry and shortwave partition (FORCE-001, FORCE-003)

The circular 365-day option uses 23.44° obliquity and a day-80 equinox with
no equation of time. Native LILAC and NUOPC call `shr_orb_decl` for
both the current calendar day and the next radiation day, passing
eccentricity, perihelion longitude, mean longitude at the vernal
equinox and obliquity. The circular adapter approximates this orbital
calculation and the host interval-averaged zenith. Supplied declination is an alternative. For raw incident
shortwave, the adapter can use fixed fractions or a CLM4 offline partition.
The native LILAC and NUOPC import interfaces receive four separate fluxes
for visible and near-infrared direct and diffuse radiation. The offline
partition constructs those four inputs from broadband forcing when only
that input is available. The adapter can preserve, zero or reject positive nighttime input. These choices
make the offline boundary explicit when host inputs are missing. They can
change direct and diffuse light, absorbed energy and photosynthesis. The
archive-informed Panama configuration uses CLM4 and preserves incident
shortwave. Historical DATM configuration and original attribution are
unverified.
A separate geometry difference remains even with supplied declination.
The offline adapter computes horizontal incidence from time, latitude
and longitude. Native `SurfaceAlbedoMod` computes gridcell zenith and
azimuth, then projects incidence onto the slope and aspect of eligible
hillslope columns when meteorology downscaling is enabled. It clips
negative slope incidence to zero while the gridcell sun is above the
horizon. The offline input path lacks that column projection, so its
light and absorbed energy can differ on slopes under that native option.
[Native column incidence](../../src/biogeophys/SurfaceAlbedoMod.F90#L252) ·
[Native LILAC orbital calls](../../src/cpl/lilac/lnd_comp_esmf.F90#L657) ·
[Native NUOPC orbital calls](../../src/cpl/nuopc/lnd_comp_nuopc.F90#L912) ·
[Native LILAC band imports](../../src/cpl/lilac/lnd_import_export.F90#L155) ·
[Native NUOPC band imports](../../src/cpl/nuopc/lnd_import_export.F90#L570) ·
[Forcing policies](surface_and_forcing.md) ·
[Adapter](../src/gpu_ctsm/driver/forcing.py)

### Offline forcing subdivision (FORCE-002)

When the offline adapter subdivides hourly forcing, it holds each hourly
flux mean over the child steps to preserve the hourly integral. Temperature,
pressure, specific humidity and wind can instead be interpolated linearly
between sample centers. These choices change substep boundary conditions
relative to a host supplying a different intra-hour series, particularly for
nonlinear exchange calculations. They apply to callers of the offline reader.
The historical host's interpolation settings and original attribution are
unverified.
[Forcing reader](../src/gpu_ctsm/io/forcing.py#L123)

## Provisional Panama reconstructions and configuration

### Archive-informed atmospheric boundary (FORCE-004, FORCE-005)

The Panama replay has an optional half-hour cyclic lag and derives specific
humidity from relative humidity, temperature and pressure in that mode.
Those choices were compared with archived monthly means. The replay also
supports supplied longwave because the meteorology archive lacks it. The
documented reconstruction uses temperature and humidity with an emissivity
recipe and checks against monthly FLDS. It replaces the earlier constant
400 W/m² in the archive-informed configuration. The same configuration uses
367 ppm CO₂ inferred from archived partial pressure and surface pressure.
These choices change the atmospheric drivers for the same raw archive.
The documented short replays exercise the resulting inputs. Monthly
agreement cannot identify the original subhourly forcing recipe. These are
Panama reconstruction choices with attribution at the project-documentation
level.
[Input derivation and bounded replay evidence](implementation_plan.md) ·
[Longwave file contract](surface_and_forcing.md#provided-longwave-file-contract)

### Panama hydraulic and vegetation parameter mapping (PARAM-002)

The CLI defaults to ten soil groups ordered `[1,1,2,2,3,3,4,4,5,5]`,
maps the early and late parameter groups to two slots using the same tropical
evergreen source PFT, and defaults `fmax` to CSV column 21. These bindings
affect retention, flow, plant traits and, when TOPMODEL is enabled, runoff.
The archive-informed runs override the soil sequence with
`[1,1,1,2,3,3,4,4,5,5]`, inferred by comparing monthly soil water and
potential. Monthly saturated fraction and water-table depth support the
column 21 interpretation. The original experiment's explicit mapping remains
unverified. This is a reconstruction of Fortran inputs, with the original
decision attribution unverified.
[Replay settings](../examples/panama_replay.py) · [Archive checks](implementation_plan.md)

### Panama surface and subsurface runoff selection (HYDRO-001)

The replay defaults to the non-aquifer drainage path with static site slope.
The independently selectable archive TOPMODEL and groundwater switches
activate saturated-area surface runoff and the deferred exponential
subsurface path, respectively. The latter also selects aquifer initialization.
The archive-informed choices draw on monthly runoff and water-table
diagnostics and alter routing, aquifer storage and drainage timing. The
bounded runs establish acceptance for the selected configurations.
The historical native configuration remains unverified.
[Replay settings](../examples/panama_replay.py) · [Configuration evidence](implementation_plan.md)

### Panama litter fragmentation rates (BIO-003)

The replay passes provisional rates of 0.52, 0.383, 0.383 and 0.19 per year
for wood and 1 per year for fine litter. These are explicit inputs to the
litter model and affect the timing of transfer to soil carbon. The historical
FATES configuration is unavailable, so the numeric difference from that
run is unresolved. The rates are a documented reconstruction choice.
The temperature and moisture decomposition scalars now come from the
accepted pre-drainage soil state using source-derived functions.
[Replay settings and manifest](../examples/panama_replay.py)

### Panama thermal and active soil depth reconstruction (INIT-002)

The replay uses 15 thermal nodes and sets both the bedrock layer and the
decomposition depth in layers to ten. The archived thermal coordinates
support the node geometry. Active hydrologic and decomposition depth still
depend on reconstructed settings. These limits affect water storage, root
access and the depth over which soil reactions run. The thermal mixture uses
the member porosity in the solid conductivity exponent, making the result
depend on where the member override is applied. The replay selects the
unsquared organic fraction option. This entry records a provisional input
binding. The native thermal mixture also uses final porosity, so the
material comparison depends on the original override order and organic
fraction settings, which remain unverified. Original attribution is
unverified.
[Grid evidence](soil_column.md) · [Thermal adapter](../src/gpu_ctsm/driver/cheng_soil_grid.py) ·
[Replay settings](../examples/panama_replay.py)

### Panama seed and disturbance boundaries (BIO-004)

The replay enables native treefall by default and supplies zero external
seed import, dispersal fractions, other disturbance rates and land-use
rates. These prescribed inputs suppress exchanges and transitions that
the native model can represent when enabled. They can change recruitment,
patch turnover and carbon export. This is an explicit replay configuration.
The original Panama inputs and decision attribution are unverified.
[Replay disturbance and daily inputs](../examples/panama_replay.py#L456)

### Panama methane surface boundary (BIO-005)

The replay supplies fixed ground conductance 0.005 and microtopography
sigma 0.05, and zero surface fraction and current and previous active-layer
inputs. These provisional values come from the existing example setup.
They enter the methane boundary adapter rather than being supplied by a
matched native host state. The binding can affect surface exchange and
the methane trajectory. The original host values, matched-state effect
and decision attribution are unverified.
[Replay inputs](../examples/panama_replay.py#L545) ·
[Methane boundary adapter](../src/gpu_ctsm/driver/cheng_soil_methane.py)

### Offline solar calendar boundary (CLOCK-001)

The Panama entry point selects LILAC and derives calendar inputs from the
land clock. The lower level record adapter also accepts NUOPC with an
explicit atmospheric calendar. The native radiation schedule treats the
first step differently under LILAC and NUOPC. Choosing the offline
calendar thus fixes when the replay can prepare its next albedo and canopy
optics relative to an atmosphere driven configuration. This is a caller
scope choice. The selected LILAC scheduling rule follows its source branch.
The historical host calendar and original attribution are unverified.
[Replay CLI](../examples/panama_replay.py#L835) ·
[Calendar adapter](../src/gpu_ctsm/driver/cheng_records.py) ·
[Native scheduling comparison](ground_optics.md#coupler-scheduling)

### Panama reconstructed vegetation and soil stocks (INIT-003)

The replay initializes cohorts at the selected FATES minimum height and
density with fully flushed evergreen phenology. It uses the selected
six-pool CENTURY initialization and binds one leaf-age slot and three
uptake-memory layers. These settings determine the initial carbon
inventories and available memory for subsequent leaf and root dynamics.
The reconstruction uses pinned source-derived defaults. The original
historical initial stocks and memory settings are unavailable, so their
difference from this reconstruction is unresolved. Original attribution
for the replay binding is unverified.
[Cold-state assembly](../src/gpu_ctsm/driver/cheng_cold_start.py) ·
[Replay settings](../examples/panama_replay.py) ·
[Historical evidence](cheng_etal_elmfates_history.md)

## Superseded trajectory choices

### Early Panama decomposition inputs (BIO-010)

Early replay used a uniform surface litter profile and unit temperature
and moisture decomposition scalars. In the pinned host these inputs
depend on the soil profile and the pre-drainage state. The early binding
therefore removed temperature and moisture sensitivity from those scalar
inputs and spread litter uniformly across the selected layers. Current
replay uses the source-derived profile and scalars calculated from the
accepted pre-drainage snapshot. Checkpoints from the placeholder phase
reflect the earlier input policy. Original attribution for the placeholder
choice is unverified.
[Planned replacement and verification](implementation_plan.md) ·
[Current replay producer](../examples/panama_replay.py#L365)

### Midnight grouping in the environmental day prototype (ORDER-004)

The earlier environmental-day prototype groups carbon by midnight. The
pinned FATES host gate consumes the current first timestep's canopy
fluxes before daily dynamics. This changes the record membership of the
daily window and can affect turnover, allocation and respiration holds.
The prototype grouped complete days to exercise coupled integration.
The standalone source-record replay uses the source gate. The documented
prototype gradient and carbon tests apply to the prototype schedule.
Original attribution is unverified.
[Daily gate audit](source_record_order.md) · [Prototype evidence](implementation_plan.md)

## Review candidate dispositions

The [review inventory](implementation_decisions_review.md) contains a mix of
source comparisons, settings, and documentation leads. The following
dispositions preserve the reason for entries that are outside the material
difference register or still require evidence.

| Review IDs | Disposition |
| --- | --- |
| ARCH-002, IO-001 | Execution venue and checkpoint metadata. No demonstrated change to an accepted model trajectory from these items. |
| AD-004 | Forward execution skips derivative reconstruction. The candidate identifies an execution setting and supplies no evidence of changed primal physics. |
| BIO-002, ORDER-001, ORDER-003, PREC-001 | The cited options reproduce selected native boundaries, clock behavior, or rounding. Separate changes to integration order are covered by ORDER-002. |
| PHASE-003 | Run configuration and coverage evidence for PHASE-001 and PHASE-002. |
| INIT-001 | The natural-soil temperature and phase split follow a pinned CTSM fallback. Its use in the historical Panama reconstruction is provisional. PHASE-001 describes the different algorithm applied to that state. |
| INIT-004 | Material capacity restrictions belong under ARCH-003. The example site area and capacity settings need separate comparison to a historical configuration before inferring a matched-source difference. |
| PARAM-001 | The archive-supported positional inference is context for PARAM-002. Hashing and explicit history member selection are provenance controls. |
| HIST-001 | History comparison and unsupported output fields. A matched native history operator comparison would be needed to establish distinct aggregation behavior. |
| BIO-001 | Selected vertical CENTURY, C12, non-FUN and split mineral N describe branch scope. Fast aqueous nitrate movement is off in the pinned native default too. Panama explicitly enables supplemental N, a configuration that can change N limitation and C/N fluxes. The historical supplementation setting is unverified, so a difference from the historical run cannot be established. See [soil biogeochemistry](soil_biogeochemistry.md) and [replay binding](../examples/source_environmental_record.py). |

## Scope and maintenance

This is an initial register, not a claim that every source difference across the
port has been audited. Add an entry whenever implementation changes a source
equation/order/default, adds a fallback or cap, infers a missing input, or
accepts a numerical tolerance. Keep implementation bugs and unexplained
discrepancies visible as such rather than relabeling them intentional.

For each new entry, include the affected module/line or pinned Fortran routine,
reason, who or what prompted the choice, configuration scope, tests/replay
evidence, known limitations, and whether a matched-source comparison remains.
