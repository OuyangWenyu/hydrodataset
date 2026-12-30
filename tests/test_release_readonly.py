"""Instance-bound read-only release access and A/B switching (Issue #34)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from hydrodataset import open_dataset
from hydrodataset.camels_us import CamelsUs
from hydrodataset.configs import release
from hydrodataset.configs.data_resolver import DatasetResolutionError
from hydrodataset.hydro_dataset import HydroDataset


class _LegacyCloudReader(HydroDataset):
    _dataset_id = "legacy_fake"
    _use_release_versioning = False

    @property
    def _attributes_cache_filename(self):
        return "legacy_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        return "legacy_timeseries.nc"

    @property
    def default_t_range(self):
        return ["2000-01-01", "2000-01-03"]


@pytest.fixture
def s3_config(monkeypatch):
    monkeypatch.setattr(
        "hydrodataset.configs.settings.get_s3_config",
        lambda: {
            "bucket": "global-bucket",
            "prefix": "global-prefix",
            "endpoint_url": "https://example.invalid",
            "access_key_id": "key",
            "secret_access_key": "secret",
        },
    )


def _attr_dataset(value: float) -> xr.Dataset:
    return xr.Dataset(
        {"area_km2": ("basin", [value])},
        coords={"basin": ["ST1"]},
    )


def _ts_dataset(value: float) -> xr.Dataset:
    return xr.Dataset(
        {
            "q_cms_obs": (
                ("time", "basin"),
                [[value], [value + 1.0]],
            )
        },
        coords={
            "time": pd.date_range("2000-01-01", periods=2, freq="D"),
            "basin": ["ST1"],
        },
    )


def test_uri_binds_bucket_and_prefix(s3_config):
    ds = CamelsUs(
        "s3://bound-bucket/team-a/exp-1",
        release="rel-A",
        read_only=True,
    )
    attr_path, _ = ds._zarr_path_and_opts("camels_us_attributes.zarr")
    ts_path, _ = ds._zarr_path_and_opts("camels_us_timeseries.zarr")
    assert attr_path == (
        "s3://bound-bucket/team-a/exp-1/zarr/camels_us/"
        "releases/rel-A/attributes.zarr"
    )
    assert ts_path == (
        "s3://bound-bucket/team-a/exp-1/zarr/camels_us/"
        "releases/rel-A/timeseries.zarr"
    )
    assert "global-bucket" not in attr_path
    assert "global-prefix" not in attr_path


def test_storage_options_override_uri_binding(s3_config):
    ds = CamelsUs(
        "s3://bound-bucket/team-a",
        release="rel-A",
        read_only=True,
        storage_options={
            "bucket": "override-bucket",
            "prefix": "override-prefix",
        },
    )
    path, _ = ds._zarr_path_and_opts("camels_us_attributes.zarr")
    assert path == (
        "s3://override-bucket/override-prefix/zarr/camels_us/"
        "releases/rel-A/attributes.zarr"
    )


def test_legacy_path_uses_bound_prefix(s3_config, monkeypatch):
    ds = CamelsUs("s3://bound-bucket/team-a")

    class _EmptyFs:
        @staticmethod
        def exists(path):
            return False

    monkeypatch.setattr(ds, "_make_s3fs", lambda: _EmptyFs())
    attr_path, _ = ds._zarr_path_and_opts("camels_us_attributes.zarr")
    assert attr_path == (
        "s3://bound-bucket/team-a/zarr/camels_us_attributes.zarr"
    )


def test_make_s3fs_forwards_storage_options(s3_config, monkeypatch):
    captured = {}

    class _FakeS3FileSystem:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("s3fs.S3FileSystem", _FakeS3FileSystem)
    ds = CamelsUs(
        "s3://bound-bucket/team-a",
        read_only=True,
        storage_options={
            "anon": True,
            "client_kwargs": {"region_name": "cn-beijing"},
            "config_kwargs": {"s3": {"addressing_style": "path"}},
        },
    )
    ds._make_s3fs()
    assert captured["anon"] is True
    assert captured["client_kwargs"] == {"region_name": "cn-beijing"}
    assert captured["config_kwargs"] == {
        "s3": {"addressing_style": "path"}
    }


def test_legacy_read_only_write_guard_and_prefix(s3_config):
    reader = _LegacyCloudReader(
        "s3://bound-bucket/team-a",
        read_only=True,
        storage_options={
            "bucket": "bound-bucket",
            "prefix": "team-a",
        },
    )
    path, _ = reader._zarr_path_and_opts("legacy_attributes.zarr")
    assert path == (
        "s3://bound-bucket/team-a/zarr/legacy_attributes.zarr"
    )
    with pytest.raises(PermissionError, match="read-only"):
        reader._zarr_path_and_opts(
            "legacy_attributes.zarr", write=True
        )


def test_open_dataset_accepts_bound_uri(s3_config):
    ds = open_dataset(
        "camels_us",
        source="cloud",
        uri="s3://bound-bucket/team-a/exp-1",
        release="rel-A",
        read_only=True,
    )
    assert isinstance(ds, CamelsUs)
    assert str(ds.data_source_dir) == "s3://bound-bucket/team-a/exp-1"
    path, _ = ds._zarr_path_and_opts("camels_us_timeseries.zarr")
    assert path.startswith(
        "s3://bound-bucket/team-a/exp-1/zarr/camels_us/releases/rel-A/"
    )

    with pytest.raises(DatasetResolutionError):
        open_dataset(
            "camels_us",
            source="cloud",
            uri="D:/not-an-s3-uri",
        )
    with pytest.raises(DatasetResolutionError):
        open_dataset(
            "camels_us",
            source="local",
            uri="s3://bound-bucket/team-a",
        )


def test_explicit_component_uris_bypass_raw_and_default_bucket(
    s3_config, monkeypatch
):
    ds = CamelsUs(
        "s3://bound-bucket/team-a",
        attributes_uri="s3://store-bucket/release-A/attributes.zarr",
        timeseries_uri="s3://store-bucket/release-A/timeseries.zarr",
    )
    assert ds.read_only is True
    seen = []

    def _open(out, _opts):
        seen.append(out)
        if str(out).endswith("attributes.zarr"):
            return _attr_dataset(10.0)
        return _ts_dataset(1.0)

    def _must_not_touch_raw(*args, **kwargs):
        raise AssertionError("read-only explicit stores touched raw S3")

    monkeypatch.setattr(ds, "_open_zarr_pref_consolidated", _open)
    monkeypatch.setattr(ds, "_make_s3fs", _must_not_touch_raw)

    path, _ = ds._zarr_path_and_opts("camels_us_attributes.zarr")
    assert path == "s3://store-bucket/release-A/attributes.zarr"
    assert list(ds.read_object_ids()) == ["ST1"]
    assert ds.is_data_ready() is True
    assert ds.read_attr_xrdataset(
        gage_id_lst=["ST1"], var_lst=["area"]
    )["area"].values.tolist() == [10.0]
    assert ds.read_ts_xrdataset(
        gage_id_lst=["ST1"],
        t_range=["2000-01-01", "2000-01-02"],
        var_lst=["streamflow"],
    )["streamflow"].values.flatten().tolist() == [1.0, 2.0]
    assert seen == [
        "s3://store-bucket/release-A/attributes.zarr",
        "s3://store-bucket/release-A/timeseries.zarr",
        "s3://store-bucket/release-A/attributes.zarr",
        "s3://store-bucket/release-A/timeseries.zarr",
        "s3://store-bucket/release-A/attributes.zarr",
        "s3://store-bucket/release-A/timeseries.zarr",
    ]
    assert ds.release_id is None
    assert ds.manifest is None
    with pytest.raises(PermissionError):
        ds._zarr_path_and_opts("camels_us_timeseries.zarr", write=True)


def test_explicit_component_uris_never_generate(s3_config, monkeypatch):
    ds = CamelsUs(
        "s3://bound-bucket/team-a",
        attributes_uri="s3://store-bucket/missing/attributes.zarr",
        timeseries_uri="s3://store-bucket/missing/timeseries.zarr",
    )

    def _missing(*args, **kwargs):
        raise zarr.errors.GroupNotFoundError("store", "path")

    def _must_not_write(*args, **kwargs):
        raise AssertionError("explicit read-only store attempted generation")

    monkeypatch.setattr(ds, "_open_zarr_pref_consolidated", _missing)
    monkeypatch.setattr(ds, "cache_attributes_to_zarr", _must_not_write)
    monkeypatch.setattr(ds, "cache_timeseries_to_zarr", _must_not_write)
    with pytest.raises(release.ReleaseNotReadyError):
        ds._load_attr_dataset()
    with pytest.raises(release.ReleaseNotReadyError):
        ds.read_object_ids()
    assert ds.is_data_ready() is False


def test_release_entrypoints_never_access_raw(s3_config, monkeypatch):
    ds = CamelsUs(
        "s3://bound-bucket/team-a",
        release="rel-A",
        read_only=True,
    )

    def _open(out, _opts):
        if str(out).endswith("attributes.zarr"):
            return _attr_dataset(10.0)
        return _ts_dataset(1.0)

    def _must_not_touch_raw(*args, **kwargs):
        raise AssertionError("release read accessed raw S3")

    monkeypatch.setattr(ds, "_open_zarr_pref_consolidated", _open)
    monkeypatch.setattr(ds, "_make_s3fs", _must_not_touch_raw)

    assert list(ds.read_object_ids()) == ["ST1"]
    assert ds.is_data_ready() is True
    assert ds.read_attr_xrdataset(
        gage_id_lst=["ST1"], var_lst=["area"]
    )["area"].values.tolist() == [10.0]
    assert ds.read_ts_xrdataset(
        gage_id_lst=["ST1"],
        t_range=["2000-01-01", "2000-01-02"],
        var_lst=["streamflow"],
    )["streamflow"].values.flatten().tolist() == [1.0, 2.0]


def test_component_uri_pair_must_be_complete(s3_config, tmp_path):
    with pytest.raises(ValueError, match="provided together"):
        CamelsUs(
            "s3://bound-bucket/team-a",
            attributes_uri="s3://store-bucket/release-A/attributes.zarr",
        )
    with pytest.raises(ValueError, match="provided together"):
        CamelsUs(
            "s3://bound-bucket/team-a",
            timeseries_uri="s3://store-bucket/release-A/timeseries.zarr",
        )
        with pytest.raises(ValueError, match="s3://"):
            CamelsUs(
                str(tmp_path),
                attributes_uri="s3://store-bucket/release-A/attributes.zarr",
                timeseries_uri="s3://store-bucket/release-A/timeseries.zarr",
            )
    with pytest.raises(ValueError, match="must be an s3:// URI"):
        CamelsUs(
            "s3://bound-bucket/team-a",
            attributes_uri="D:/attributes.zarr",
            timeseries_uri="D:/timeseries.zarr",
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        CamelsUs(
            "s3://bound-bucket/team-a",
            release="rel-A",
            attributes_uri="s3://store-bucket/release-A/attributes.zarr",
            timeseries_uri="s3://store-bucket/release-A/timeseries.zarr",
        )


def test_a_b_a_alternating_reads_same_process(s3_config, monkeypatch):
    seen = []

    def _open(out, _opts):
        seen.append(out)
        if "/releases/A/" in out:
            if out.endswith("attributes.zarr"):
                return _attr_dataset(10.0)
            return _ts_dataset(1.0)
        if "/releases/B/" in out:
            if out.endswith("attributes.zarr"):
                return _attr_dataset(20.0)
            return _ts_dataset(2.0)
        raise AssertionError(f"unexpected release path: {out}")

    a = CamelsUs("s3://bucket/", release="A", read_only=True)
    b = CamelsUs("s3://bucket/", release="B", read_only=True)

    def _must_not_read_current(*args, **kwargs):
        raise AssertionError("explicit release read consulted current.json")

    for reader in (a, b):
        monkeypatch.setattr(
            reader, "_open_zarr_pref_consolidated", _open
        )
        monkeypatch.setattr(reader, "_make_s3fs", _must_not_read_current)

    def area(reader):
        return reader.read_attr_xrdataset(
            gage_id_lst=["ST1"], var_lst=["area"]
        )["area"].values.tolist()

    def flow(reader):
        return reader.read_ts_xrdataset(
            gage_id_lst=["ST1"],
            t_range=["2000-01-01", "2000-01-02"],
            var_lst=["streamflow"],
        )["streamflow"].values.flatten().tolist()

    assert area(a) == [10.0]
    assert area(b) == [20.0]
    assert flow(a) == [1.0, 2.0]
    assert flow(b) == [2.0, 3.0]
    assert area(a) == [10.0]
    assert all(
        "/releases/A/" in path or "/releases/B/" in path for path in seen
    )


def test_release_manifest_metadata_helpers(s3_config, tmp_path):
    ds = CamelsUs("s3://bucket/", release="rel-A", read_only=True)

    attr_root = zarr.open_group(
        str(tmp_path / "attributes.zarr"), mode="w", zarr_format=2
    )
    area = attr_root.create_array(
        "area_km2",
        shape=(2,),
        chunks=(2,),
        dtype="float64",
        fill_value=np.nan,
    )
    area[:] = [1.0, np.nan]
    area.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
    area.attrs["units"] = "km^2"
    basin = attr_root.create_array(
        "basin", shape=(2,), chunks=(2,), dtype=str
    )
    basin[:] = ["ST1", "ST2"]
    basin.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
    p_mean = attr_root.create_array(
        "p_mean", shape=(2,), chunks=(2,), dtype="float64"
    )
    p_mean[:] = [1.0, 2.0]
    p_mean.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
    p_mean.attrs["units"] = "mm/day"

    attributes = ds._release_attribute_variables(
        attr_root,
        pd.DataFrame(
            {"area_km2": [1.0, np.nan], "p_mean": [1.0, 2.0]}
        ),
    )
    assert attributes["area_km2"]["units"] == "km^2"
    assert attributes["area_km2"]["dims"] == ["basin"]
    assert attributes["area_km2"]["standard_names"] == ["area"]
    assert attributes["area_km2"]["sources"] == [
        {"standard_name": "area", "source": "attributes"}
    ]
    assert attributes["area_km2"]["missing"]["count"] == 1
    assert attributes["area_km2"]["missing"]["fraction"] == 0.5
    assert attributes["area_km2"]["missing"]["fill_value"] == "NaN"
    assert attributes["area_km2"]["units_status"] == "declared"
    # The metadata must report the actual Zarr encoding, not only attrs.
    assert attributes["p_mean"]["missing"]["fill_value"] == 0.0

    ts_root = zarr.open_group(
        str(tmp_path / "timeseries.zarr"), mode="w", zarr_format=2
    )
    flow = ts_root.create_array(
        "q_cms_obs",
        shape=(2, 2),
        chunks=(2, 2),
        dtype="float64",
        fill_value=np.nan,
    )
    flow[:] = [[1.0, np.nan], [3.0, 4.0]]
    flow.attrs["_ARRAY_DIMENSIONS"] = ["basin", "time"]
    flow.attrs["units"] = "m^3/s"
    ds_vars = {
        "q_cms_obs": xr.DataArray(
            [[1.0, np.nan], [3.0, 4.0]], dims=("basin", "time")
        )
    }
    timeseries = ds._release_timeseries_variables(
        ts_root, ds_vars, {"q_cms_obs": 1}
    )
    assert timeseries["q_cms_obs"]["units"] == "m^3/s"
    assert timeseries["q_cms_obs"]["dims"] == ["basin", "time"]
    assert timeseries["q_cms_obs"]["standard_names"] == ["streamflow"]
    assert timeseries["q_cms_obs"]["sources"] == [
        {"standard_name": "streamflow", "source": "usgs"}
    ]
    assert timeseries["q_cms_obs"]["missing"] == {
        "count": 1,
        "fraction": 0.25,
        "fill_value": "NaN",
    }

    axis = ds._release_time_axis(
        pd.date_range("2000-01-01", periods=3, freq="D")
    )
    assert axis["length"] == 3
    assert axis["start"].startswith("2000-01-01")
    assert axis["end"].startswith("2000-01-03")
    assert axis["step"].startswith("P1D")


def test_git_provenance_env_override(monkeypatch):
    monkeypatch.setenv("HYDRODATASET_GIT_COMMIT", "abc1234")
    monkeypatch.setenv("HYDRODATASET_GIT_DIRTY", "0")
    manifest = release.build_manifest(
        dataset="camels_us", release_id="rel-A"
    )
    assert manifest["git_commit"] == "abc1234"
    assert manifest["git_dirty"] is False
    assert manifest["git_source"] == "env"
    assert manifest["manifest_version"] == 2


def test_git_provenance_build_info_file(monkeypatch, tmp_path):
    monkeypatch.delenv("HYDRODATASET_GIT_COMMIT", raising=False)
    info = tmp_path / "build-info.json"
    info.write_text(
        '{"git_commit": "deadbeef", "git_dirty": true}',
        encoding="utf-8",
    )
    monkeypatch.setenv("HYDRODATASET_BUILD_INFO", str(info))
    manifest = release.build_manifest(
        dataset="camels_us", release_id="rel-A"
    )
    assert manifest["git_commit"] == "deadbeef"
    assert manifest["git_dirty"] is True
    assert manifest["git_source"] == "build_info"
