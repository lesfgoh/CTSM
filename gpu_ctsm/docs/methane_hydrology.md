# Methane hydrologic producers and native TWS stream mapping

`biogeochem/methane_hydrology.py` implements `ch4Mod:get_jwt` and the pinned
TWS-inversion `CalcFinundated` expression. The methane water-table index is
not the continuous hydrologic water-table depth. It searches upward from the
bottom, honors the shallowest frozen saturated perch, uses strict water and
freezing comparisons, and selects the deepest eligible saturation crossing.
The index is discrete; conditional AD follows supported continuous branches.
Eleven compiled source cases cover these decisions, including equality and
multiple crossings. Five compiled cases check TWS diagnosis and clamping.

Pinned defaults select **TWS_inversion**, with stream fields FWS_TWS_A/B and
bilinear center mapping. TWS is the source gridcell total water storage in
kg/m2, not soil liquid alone. The formula is `clip(A*TWS+B,0,1)`. Preserve the
actual coefficients, including negative A. The source file's A units label
and text-valued scale_factor/add_offset attributes do not authorize an extra
unit conversion or CF scaling.

Downloaded pinned files (kept in ignored `data/reference/ctsm_defaults`):

- [Inversion coefficients](https://svn-ccsm-inputdata.cgd.ucar.edu/trunk/inputdata/lnd/clm2/paramdata/finundated_inversiondata_0.9x1.25_c170706.nc)
- [Source ESMF mesh](https://svn-ccsm-inputdata.cgd.ucar.edu/trunk/inputdata/lnd/clm2/paramdata/finundated_inversiondata_0.9x1_ESMFmesh_cdf5_130621.nc)

`tools/map_methane_tws_site.py` generates native ESMF bilinear weights from the
source mesh to the reconstructed site-manifest center, then reads the raw
parameter fields with `io/methane.py`. The reader validates source-center
ordering, source masks, destination coordinates, sparse indices, normalized
weights and finite/missing values. It has no planar-bilinear or nearest-point
fallback. Raw decoding is mandatory: the original A scale_factor and B
add_offset are descriptive strings 'TWS', which break automatic CF decoding.

Reproduce mapping from the repository root with an ESMF executable:

```sh
PYTHONPATH=gpu_ctsm/src gpu_ctsm/.venv/bin/python gpu_ctsm/tools/map_methane_tws_site.py \
  --parameters gpu_ctsm/data/reference/ctsm_defaults/finundated_inversiondata_0.9x1.25_c170706.nc \
  --source-mesh gpu_ctsm/data/reference/ctsm_defaults/finundated_inversiondata_0.9x1_ESMFmesh_cdf5_130621.nc \
  --site-manifest gpu_ctsm/data/generated/site_adapter_manifest.json \
  --esmf gpu_ctsm/data/generated/tools/esmf-env/bin/ESMF_RegridWeightGen \
  --output gpu_ctsm/data/generated/methane_tws
```

Local validation used isolated conda-forge ESMF **8.9.1**, installed under
ignored `data/generated/tools`; it does not add an ESMF runtime dependency to
JAX kernels. `esmf_environment.txt` records the explicit environment. The
mapped weights and JSON provenance retain file hashes, native version,
command, selected indices and weights. The destination uses the existing
manifest center (9.152999877929688 N, 280.1539001464844 E); the supplied surface
file's nominal center agrees to floating-point coordinate precision. Native
site coefficients are A=-2.328450276576216e-5 and B=0.1476643032822376. These
are pinned-default reconstruction inputs, not recovered original Dr Cheng
stream/configuration artifacts. The one-time parameter field is extended
across the model calendar, as the source stream specifies.

A portable fixture retains the original four source values, native weights,
source hashes/version and mapped coefficients. I/O tests exercise the original
text metadata and reject changed order/masks/weights/unmapped points/targets.
`driver/methane_hydrology.py:methane_from_hydrology` derives jwt and the TWS
fraction before selecting the gas checkpoint, preserving atomic rollback.
Connected checks include total-storage-to-export AD with the actual mapped
slope. The added selection has 26 checks (17 kernels, 6 I/O, 3 connected).

The selected soil/crop full-store TWS producer and its lagged gas checkpoint
are now implemented; see [water_storage.md](water_storage.md). Full accepted
physical/soil/gas record integration remains required, as do FATES annual plant boundaries, complete
land cold state/parameter mapping, gridcell flag synchronization and source
NEE/offline policy. This mapping and gas stage do not establish historical
replay agreement or long-run performance.

The combined selected soil/gas regression passes **454 CPU FP64 tests**
(88.38 seconds). This is focused validation, not a full-suite or replay result.
