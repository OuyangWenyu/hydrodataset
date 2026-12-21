"""Local public reader contracts. No downloads or real data required."""

import json
from unittest.mock import patch

from aqua_fetch import CAMELS_US
import numpy as np
import pytest
import xarray as xr

import hydrodataset as hd


@pytest.fixture(autouse=True)
def no_implicit_camels_download():
    with patch(CAMELS_US.__module__ + ".download", side_effect=AssertionError("network")):
        yield


def context(root):
    return hd.ResolverContext(storage={"local": {"root": str(root)}})


def test_camels_open_and_check_never_download(tmp_path):
    root = tmp_path / "CAMELS_US"
    root.mkdir()
    reader = hd.open_dataset("camels_us", ctx=context(root))
    assert reader.data_source_dir == tmp_path
    assert reader.is_data_ready() is False
    assert not list(root.iterdir())
    assert hd.open_dataset("camels_us", ctx=context(tmp_path)).data_source_dir == tmp_path


def test_extracted_camels_layout_needs_matching_forcing_and_flow(tmp_path):
    reader = hd.open_dataset("camels_us", ctx=context(tmp_path))
    root = tmp_path / "CAMELS_US"
    raw = root / "basin_timeseries_v1p2_metForcing_obsFlow" / "basin_dataset_public_v1p2"
    obs = raw / "usgs_streamflow" / "01"
    rain = raw / "basin_mean_forcing" / "daymet" / "01"
    obs.mkdir(parents=True)
    rain.mkdir(parents=True)
    (root / "static_features.csv").write_text("gauge_id,area_gages2\n01013500,12\n")
    (obs / "01013500_streamflow_qc.txt").write_text("01013500 1990 1 1 1.0 A\n")
    (rain / "01022500_lump_cida_forcing_leap.txt").write_text("other basin\n")
    assert not reader.is_data_ready()
    (rain / "01013500_lump_cida_forcing_leap.txt").write_text("local forcing\n")
    assert reader.is_data_ready()


@pytest.mark.parametrize("alias, name", [("bull", "Bull"), ("simbi", "Simbi")])
def test_missing_raw_data_cannot_trigger_a_download(alias, name, tmp_path):
    import aqua_fetch

    cls = getattr(aqua_fetch, name)
    with patch.object(cls, "_download", side_effect=AssertionError("unexpected download")):
        reader = hd.open_dataset(alias, ctx=context(tmp_path), download=False)
        with pytest.raises(FileNotFoundError, match=name):
            reader.read_object_ids()
        assert not (tmp_path / name).exists()


def test_explicit_camels_download_reaches_the_fetcher(tmp_path):
    class DownloadRequested(Exception):
        pass

    with patch(CAMELS_US.__module__ + ".download", side_effect=DownloadRequested):
        reader = hd.open_dataset("camels_us", ctx=context(tmp_path))
        with pytest.raises(DownloadRequested):
            reader.download_data_source()


def test_camels_cache_only_read_keeps_assets_separate(tmp_path):
    for name, value in (("asset_a", 2.5), ("asset_b", 9.0)):
        cache = tmp_path / name
        cache.mkdir()
        basin = ["01013500"]
        coords = {"basin": basin, "time": np.array(["1990-07-01"], dtype="datetime64[ns]")}
        xr.Dataset(
            {"q_cms_obs": (("basin", "time"), [[value]])}, coords=coords
        ).to_netcdf(cache / "camels_us_timeseries.nc")
        reader = hd.open_dataset("camels_us", ctx=context(tmp_path), cache_path=cache)
        assert not reader.is_data_ready()
        xr.Dataset({"area": ("basin", [11.0])}, coords={"basin": basin}).to_netcdf(
            cache / "camels_us_attributes.nc"
        )
        assert reader.is_data_ready()
        assert reader.read_object_ids().tolist() == basin
        with reader.read_ts_xrdataset(
            basin, ["1990-07-01", "1990-07-01"], ["streamflow"]
        ) as data:
            assert data["streamflow"].item() == value


def local_camels(tmp_path, monkeypatch):
    """Keep raw station IDs and cached values in a temporary user directory."""
    from hydrodataset.configs import settings

    config = tmp_path / "hydro_setting.yml"
    config.write_text(json.dumps({
        "storage": {"local": {"root": str(tmp_path)}, "cache": str(tmp_path)}
    }))
    monkeypatch.setattr(settings, "DEFAULT_SETTING_PATH", config)
    raw = tmp_path / "CAMELS_US" / "basin_timeseries_v1p2_metForcing_obsFlow"
    flow = raw / "basin_dataset_public_v1p2" / "usgs_streamflow" / "01"
    flow.mkdir(parents=True)
    (flow / "01013500_streamflow_qc.txt").touch()
    return hd.MultiDatasetReader(cache_dir=tmp_path, datasets=["camels_us"])


def test_multi_reader_uses_supported_defaults(tmp_path, monkeypatch):
    reader = local_camels(tmp_path, monkeypatch)
    coords = {"basin": ["01013500"], "time": np.array(["1990-07-01"], dtype="datetime64[ns]")}
    xr.Dataset(
        {"q_cms_obs": (("basin", "time"), [[2.5]]),
         "pcp_mm": (("basin", "time"), [[3.0]])},
        coords=coords,
    ).to_netcdf(tmp_path / "camels_us_timeseries.nc")

    day = ["1990-07-01", "1990-07-01"]
    frames = reader.read_data(["01013500"], day)
    data = frames["01013500@camels_us"]
    assert data["streamflow"].item() == 2.5
    assert data["precipitation"].item() == 3.0
    # Only the default selection may be narrowed.
    assert reader.read_data(["01013500"], day, ["temperature_mean"]) == {}


@pytest.mark.parametrize("stale", [{"bull": ["001"]}, {"camels_us": []}])
def test_multi_reader_refreshes_unusable_id_cache(tmp_path, monkeypatch, stale):
    reader = local_camels(tmp_path, monkeypatch)
    (tmp_path / "multi_dataset_ids.json").write_text(json.dumps(stale))
    assert reader.collect_all_ids() == {"camels_us": ["01013500"]}
