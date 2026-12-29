import fsspec
import numpy as np
import pandas as pd
import pytest

from hydrodataset.camels_us import CAMELS_US, CamelsUs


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


def test_local_daymet_vapor_pressure(daymet):
    reader = CAMELS_US.__new__(CAMELS_US)
    reader.data_source = "daymet"
    reader.dataset_dir = str(daymet)

    data = reader._read_stn_dyn("01013500")
    np.testing.assert_allclose(data["q_cms_obs"], [2.83168, 5.66336])
    np.testing.assert_allclose(data["vp_hpa"], [8, 12.5])


def test_daymet_zarr_vapor_pressure(daymet, tmp_path, monkeypatch):
    pytest.importorskip("zarr", minversion="3")  # Writer uses create_array.
    (
        tmp_path
        / "CAMELS_US"
        / "basin_timeseries_v1p2_modelOutput_daymet"
        / "model_output_daymet"
        / "model_output"
        / "flow_timeseries"
        / "daymet"
    ).mkdir(parents=True)
    ds = CamelsUs("s3://" + tmp_path.as_posix(), cache_path=tmp_path)
    fs = fsspec.filesystem("file", skip_instance_cache=True)
    ls = fs.ls
    monkeypatch.setattr(fs, "ls", lambda path: ls(path, detail=False))
    monkeypatch.setattr(ds, "_make_s3fs", lambda: fs)
    monkeypatch.setattr(
        ds, "_zarr_path_and_opts", lambda name: (str(tmp_path / name), None)
    )

    ds.cache_timeseries_to_zarr()
    data = ds.read_ts_xrdataset(
        ["01013500"],
        ["2000-01-01", "2000-01-02"],
        ["vapor_pressure", "precipitation"],
    )
    np.testing.assert_allclose(data.precipitation, [[3, 4]])
    assert data.vapor_pressure.attrs["units"] == "hPa"
    np.testing.assert_allclose(data.vapor_pressure, [[8, 12.5]])


def test_legacy_daymet_vapor_pressure(daymet):
    from hydrodataset.camels import Camels

    ds = Camels.__new__(Camels)
    ds.sites = pd.DataFrame({"gauge_id": ["01013500"], "huc_02": ["01"]})
    ds.data_source_description = {
        "CAMELS_FORCING_DIR": daymet / "basin_mean_forcing"
    }
    dates = pd.date_range("2000-01-01", periods=2).values
    data = ds.read_forcing_gage("01013500", ["vp_hpa", "pcp_mm"], dates)
    np.testing.assert_allclose(data, [[8, 3], [12.5, 4]])
