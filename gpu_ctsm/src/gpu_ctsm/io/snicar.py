"""Host-side readers for SNICAR's five-band optical and aging tables.

Arrays retain float64 on the host; callers choose the JAX device/precision.
No interpolation, grain rounding, aerosol mixing or configuration is inferred.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple
import numpy as np


class MieProperties(NamedTuple):
    single_scattering_albedo: np.ndarray
    asymmetry: np.ndarray
    extinction: np.ndarray


@dataclass(frozen=True)
class SnowOpticsTables:
    wavelength: np.ndarray
    radius: np.ndarray
    ice: MieProperties  # stream (direct,diffuse), radius, band
    aerosol: MieProperties  # species, band; same for both illumination streams
    weights: np.ndarray  # stream, band; VIS and NIR normalize independently
    species: tuple
    metadata: dict


@dataclass(frozen=True)
class SnowAgingTables:
    temperature: np.ndarray
    gradient: np.ndarray
    density: np.ndarray
    tau: np.ndarray  # density, gradient, temperature (source Fortran ordering)
    kappa: np.ndarray
    drdt0: np.ndarray
    metadata: dict


_SOLAR = dict(mid_latitude_winter='mlw', mid_latitude_summer='mls',
              sub_arctic_winter='saw', sub_arctic_summer='sas',
              summit_greenland_summer='smm', high_mountain_summer='hmn')
_DUST = dict(sahara='sah', san_juan_mtns_colorado='col', greenland='gre')
_SPECIES = ('bc_hphil', 'bc_hphob', 'oc_hphil', 'oc_hphob',
            'dust1', 'dust2', 'dust3', 'dust4')


def _metadata(path, expected_sha256):
    path = Path(path)
    digest = sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f'SNICAR checksum mismatch: {path}')
    return dict(path=str(path.resolve()), sha256=digest,
                original_experiment_configuration=False)


def _array(ds, name, dims):
    value = ds[name]
    if set(value.dims) != set(dims):
        raise ValueError(f'{name}: expected dimensions {dims}, got {value.dims}')
    out = np.asarray(value.transpose(*dims).values, dtype=np.float64).copy()
    if not np.all(np.isfinite(out)):
        raise ValueError(f'{name}: nonfinite table data')
    return out


def read_snow_optics(path, *, solar_spectrum, dust_optics, expected_sha256=None):
    """Read source SnowOptics_init mappings; configuration must be explicit.

    Hydrophilic BC/OC deliberately use the hydrophobic tables, as in the
    pinned source. Internal mixing is a subsequent optical transformation.
    This reader supports five bands only and never substitutes 480-band data.
    """
    import xarray as xr
    if solar_spectrum not in _SOLAR or dust_optics not in _DUST:
        raise ValueError('unsupported SNICAR solar spectrum or dust optics')
    metadata = _metadata(path, expected_sha256)
    solar, dust = _SOLAR[solar_spectrum], _DUST[dust_optics]
    with xr.open_dataset(path) as ds:
        wavelength = _array(ds, 'wvl', ('wvl',))
        radius = _array(ds, 'radius_um', ('radius_um',))
        if not np.array_equal(wavelength, [.5, .85, 1.1, 1.35, 3.25]):
            raise ValueError('expected source five-band wavelength grid')
        if not np.array_equal(radius, np.arange(30., 1501.)):
            raise ValueError('expected source 30..1500 micron radius grid')
        ice, aerosol = [], []
        stems = ['bcphob', 'bcphob', 'ocphob', 'ocphob'] + [
            f'dust{i:02d}_{dust}' for i in range(1, 5)]
        for prefix in ('ss_alb', 'asm_prm', 'ext_cff_mss'):
            ice.append(np.stack([_array(ds, f'{prefix}_ice_pic16_{stream}_{solar}',
                                        ('radius_um', 'wvl')) for stream in ('dir', 'dif')]))
            aerosol.append(np.stack([_array(ds, f'{prefix}_{stem}_dif_{solar}',
                                            ('wvl',)) for stem in stems]))
        weights = np.stack([_array(ds, f'flx_wgt_{s}5_{solar}', ('wvl',))
                            for s in ('dir', 'dif')])
    for properties in (ice, aerosol):
        ssa, asymmetry, extinction = properties
        if np.any((ssa < 0) | (ssa > 1)) or np.any(abs(asymmetry) > 1) or np.any(extinction < 0):
            raise ValueError('out-of-domain Mie table properties')
    if np.any(weights < 0) or np.any(weights[:, 0] <= 0) or np.any(weights[:, 1:].sum(axis=1) <= 0):
        raise ValueError('invalid solar weights')
    metadata.update(solar_spectrum=solar_spectrum, dust_optics=dust_optics,
                    source='SnowSnicarMod.F90:SnowOptics_init', bands=5)
    return SnowOpticsTables(wavelength, radius, MieProperties(*ice),
                            MieProperties(*aerosol), weights, _SPECIES, metadata)


def read_snow_aging(path, *, expected_sha256=None):
    """Read dry-aging fit tables, preserving source index order and axes.

    The runtime source rounds temperatures relative to 223 K, despite the
    table axis starting at 223.15 K. This reader does not interpolate axes.
    """
    import xarray as xr
    metadata = _metadata(path, expected_sha256)
    with xr.open_dataset(path) as ds:
        axes = [_array(ds, name, (name,)) for name in ('T', 'dTdz', 'sno_dns')]
        expected = (223.15 + 5*np.arange(11), 10*np.arange(31), 50+50*np.arange(8))
        if any(a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-10)
               for a, b in zip(axes, expected)):
            raise ValueError('unexpected source snow-aging grid')
        values = [_array(ds, name, ('sno_dns', 'dTdz', 'T'))
                  for name in ('tau', 'kappa', 'drdsdt0')]
    if any(np.any(v <= 0) for v in values):
        raise ValueError('snow-aging fit coefficients must be positive')
    metadata.update(source='SnowSnicarMod.F90:SnowAge_init')
    return SnowAgingTables(*axes, *values, metadata)
