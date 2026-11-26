"""Verify file axes and source variable selection, not an alternate RT model."""
import json
from pathlib import Path
import numpy as np
import pytest
xr = pytest.importorskip('xarray')
from gpu_ctsm.io.snicar import read_snow_optics, read_snow_aging

ROOT = Path(__file__).parents[1]
ASSETS = json.loads((ROOT/'fixtures/snicar_assets.json').read_text())['assets']


@pytest.fixture
def assets():
    paths = [ROOT/a['path'] for a in ASSETS]
    if not all(p.exists() for p in paths):
        pytest.skip('fetch pinned assets with tools/fetch_snicar_reference.py')
    return paths


def test_pinned_tables_have_source_order_and_hydrophilic_aliases(assets):
    optics = read_snow_optics(assets[0], solar_spectrum='mid_latitude_winter',
                             dust_optics='sahara', expected_sha256=ASSETS[0]['sha256'])
    assert optics.ice.extinction.shape == (2, 1471, 5)
    assert optics.aerosol.extinction.shape == (8, 5)
    assert optics.ice.extinction.dtype == np.float64
    with xr.open_dataset(assets[0]) as ds:
        for i, stream in enumerate(('dir', 'dif')):
            np.testing.assert_array_equal(optics.ice.extinction[i],
                ds[f'ext_cff_mss_ice_pic16_{stream}_mlw'].transpose('radius_um', 'wvl'))
        np.testing.assert_array_equal(optics.aerosol.single_scattering_albedo[0],
                                     ds.ss_alb_bcphob_dif_mlw)
        np.testing.assert_array_equal(optics.aerosol.extinction[4],
                                     ds.ext_cff_mss_dust01_sah_dif_mlw)
    for field in optics.aerosol:
        np.testing.assert_array_equal(field[0], field[1])
        np.testing.assert_array_equal(field[2], field[3])
    assert optics.metadata['original_experiment_configuration'] is False
    assert optics.metadata['sha256'] == ASSETS[0]['sha256']


@pytest.mark.parametrize('solar,dust,shortsolar,shortdust', [
    ('mid_latitude_summer','greenland','mls','gre'),
    ('sub_arctic_winter','san_juan_mtns_colorado','saw','col'),
    ('sub_arctic_summer','sahara','sas','sah'),
    ('summit_greenland_summer','sahara','smm','sah'),
    ('high_mountain_summer','sahara','hmn','sah')])
def test_explicit_solar_and_dust_selections(assets,solar,dust,shortsolar,shortdust):
    out = read_snow_optics(assets[0],solar_spectrum=solar,dust_optics=dust)
    with xr.open_dataset(assets[0]) as ds:
        np.testing.assert_array_equal(out.weights[1],ds[f'flx_wgt_dif5_{shortsolar}'])
        np.testing.assert_array_equal(out.aerosol.asymmetry[-1],
                                     ds[f'asm_prm_dust04_{shortdust}_dif_{shortsolar}'])


def test_aging_axis_order_and_integrity(assets):
    out = read_snow_aging(assets[1],expected_sha256=ASSETS[1]['sha256'])
    assert out.tau.shape == (8,31,11)
    assert out.temperature[0] == pytest.approx(223.15)
    with xr.open_dataset(assets[1]) as ds:
        for actual,name in zip((out.tau,out.kappa,out.drdt0),('tau','kappa','drdsdt0')):
            np.testing.assert_array_equal(actual,ds[name].transpose('sno_dns','dTdz','T'))
    with pytest.raises(ValueError,match='checksum'):
        read_snow_aging(assets[1],expected_sha256='0'*64)


def test_invalid_configuration_and_table_values(assets,tmp_path):
    with pytest.raises(ValueError,match='unsupported'):
        read_snow_optics(assets[0],solar_spectrum='guessed',dust_optics='sahara')
    with xr.open_dataset(assets[1]) as ds:
        bad=ds.load()
    bad['tau'].values[0,0,0]=np.nan
    path=tmp_path/'bad.nc'
    bad.to_netcdf(path)
    with pytest.raises(ValueError,match='nonfinite'):
        read_snow_aging(path)
