"""Regression tests for datasets whose names promised different units."""

from __future__ import annotations

from contextlib import nullcontext

import fsspec
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hydrodataset.camels_fr import CamelsFr
from hydrodataset.camels_us import CAMELS_US, CamelsUs
from hydrodataset.hydro_dataset import HydroDataset
from hydrodataset.hysets import HYSETS, Hysets


@pytest.fixture
def daymet(tmp_path):
    root = (
        tmp_path
        / "CAMELS_US"
        / "basin_timeseries_v1p2_metForcing_obsFlow"
        / "basin_dataset_public_v1p2"
    )
    forcing = root / "basin_mean_forcing" / "daymet" / "01"
    flow = root / "usgs_streamflow" / "01"
    forcing.mkdir(parents=True)
    flow.mkdir(parents=True)
    (forcing / "01013500_lump_cida_forcing_leap.txt").write_text(
        "45\n100\n500\nYear Mnth Day Hr dayl prcp srad swe tmax tmin vp(Pa)\n"
        "2000 1 1 12 30000 3 120 0 7 2 800\n"
        "2000 1 2 12 30000 4 130 0 8 3 1250\n"
    )
    (flow / "01013500_streamflow_qc.txt").write_text(
        "01013500 2000 1 1 100 A\n01013500 2000 1 2 200 A\n"
    )
    return root


def test_camels_us_daymet_pressure_local_and_legacy(daymet):
    reader = CAMELS_US.__new__(CAMELS_US)
    reader.data_source = "daymet"
    reader.dataset_dir = str(daymet)
    data = reader._read_stn_dyn("01013500")
    np.testing.assert_allclose(data["vp_hpa"], [8, 12.5])

    from hydrodataset.camels import Camels

    legacy = Camels.__new__(Camels)
    legacy.sites = pd.DataFrame(
        {"gauge_id": ["01013500"], "huc_02": ["01"]}
    )
    legacy.data_source_description = {
        "CAMELS_FORCING_DIR": daymet / "basin_mean_forcing"
    }
    dates = pd.date_range("2000-01-01", periods=2).values
    legacy_data = legacy.read_forcing_gage(
        "01013500", ["vp_hpa", "pcp_mm"], dates
    )
    np.testing.assert_allclose(legacy_data, [[8, 3], [12.5, 4]])


def test_camels_us_zarr_pressure_converted(daymet, tmp_path, monkeypatch):
    pytest.importorskip("zarr", minversion="3")
    (
        tmp_path
        / "CAMELS_US"
        / "basin_timeseries_v1p2_modelOutput_daymet"
        / "model_output_daymet"
        / "model_output"
        / "flow_timeseries"
        / "daymet"
    ).mkdir(parents=True)
    ds = CamelsUs("s3://test-bucket/local-copy", cache_path=tmp_path)
    # The test exercises the cloud writer against a local fsspec filesystem.
    # Use an absolute local path as the data source so it is portable to POSIX
    # (where "s3://" + "/tmp/..." would have an empty bucket).
    ds.data_source_dir = tmp_path
    fs = fsspec.filesystem("file", skip_instance_cache=True)
    ls = fs.ls
    monkeypatch.setattr(fs, "ls", lambda path: ls(path, detail=False))
    monkeypatch.setattr(ds, "_make_s3fs", lambda: fs)
    monkeypatch.setattr(
        ds,
        "_zarr_path_and_opts",
        lambda name, write=False: (str(tmp_path / name), {}),
    )
    monkeypatch.setattr(
        ds, "_resolve_release_id", lambda write=False: "2026.12.0"
    )
    monkeypatch.setattr(
        ds, "publish_lock", lambda *a, **k: nullcontext()
    )
    monkeypatch.setattr(
        ds, "_update_release_metadata", lambda *a, **k: None
    )

    ds.cache_timeseries_to_zarr()
    with xr.open_zarr(
        tmp_path / "camels_us_timeseries.zarr",
        consolidated=True,
        mask_and_scale=False,
    ) as data:
        np.testing.assert_allclose(data["pcp_mm"], [[3.0, 4.0]])
        assert data["vp_hpa"].attrs["units"] == "hPa"
        np.testing.assert_allclose(data["vp_hpa"], [[8.0, 12.5]])


def test_camels_fr_local_cache_converts_lps_to_cms(tmp_path, monkeypatch):
    def _fake_base_cache(self):
        xr.Dataset(
            {"q_cms_obs": (("basin", "time"), [[5430.0, 0.0]])},
            coords={
                "basin": ["A140202001"],
                "time": pd.date_range("1981-01-04", periods=2),
            },
        ).to_netcdf(self.cache_dir / self._timeseries_cache_filename)

    monkeypatch.setattr(
        HydroDataset, "cache_timeseries_xrdataset", _fake_base_cache
    )
    reader = CamelsFr.__new__(CamelsFr)
    reader.cache_dir = tmp_path
    reader.cache_timeseries_xrdataset()
    with xr.open_dataset(
        tmp_path / reader._timeseries_cache_filename
    ) as data:
        np.testing.assert_allclose(data["q_cms_obs"], [[5.43, 0.0]])
        assert data["q_cms_obs"].attrs["units"] == "m^3/s"
    assert CamelsFr._RAW_FACTORS["tsd_q_l"] == 0.001


def test_hysets_pressure_conversion_factors():
    local = HYSETS.__new__(HYSETS)
    assert local.dyn_factors["airpres_hpa"] == 0.01
    assert Hysets._DYN_FACTORS["surface_pressure"] == 0.01
