"""Read-error taxonomy for local NetCDF and cloud Zarr paths (Issue #34)."""

from __future__ import annotations

import xarray as xr
import pandas as pd
import pytest
import zarr
from botocore.exceptions import ClientError

from hydrodataset.camels_us import CamelsUs
from hydrodataset.camelsh import Camelsh
from hydrodataset.estreams import Estreams
from hydrodataset.exceptions import (
    DatasetNotReadyError,
    DatasetPermissionError,
    HydroDatasetError,
    StationNotFoundError,
    VariableNotFoundError,
)
from hydrodataset.grdc_caravan import GrdcCaravan
from hydrodataset.hydro_dataset import HydroDataset, StandardVariable
from hydrodataset.hysets import Hysets


class _LocalReader(HydroDataset):
    """Small local reader with in-memory caches for taxonomy tests."""

    _dataset_id = "fake_local"
    _use_release_versioning = False
    _dynamic_variable_mapping = {
        StandardVariable.STREAMFLOW: {
            "default_source": "obs",
            "sources": {"obs": {"specific_name": "q_obs", "unit": "m^3/s"}},
        },
        StandardVariable.PRECIPITATION: {
            "default_source": "obs",
            "sources": {"obs": {"specific_name": "pcp_obs", "unit": "mm/day"}},
        },
    }

    @property
    def _attributes_cache_filename(self):
        return "fake_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        return "fake_timeseries.nc"

    @property
    def default_t_range(self):
        return ["2000-01-01", "2000-01-03"]


@pytest.fixture
def local_reader(tmp_path):
    return _LocalReader(
        tmp_path / "raw",
        cache_path=tmp_path / "cache",
    )


def _attr_dataset(basins=("ST1", "ST2")):
    return xr.Dataset(
        {
            "area_km2": ("basin", [10.0, 20.0]),
            "p_mean": ("basin", [1.0, 2.0]),
        },
        coords={"basin": list(basins)},
    )


def _ts_dataset(basins=("ST1", "ST2")):
    return xr.Dataset(
        {
            "q_obs": (
                ("time", "basin"),
                [[1.0, 2.0], [3.0, 4.0]],
            ),
            "pcp_obs": (
                ("time", "basin"),
                [[5.0, 6.0], [7.0, 8.0]],
            ),
        },
        coords={
            "time": pd.date_range("2000-01-01", periods=2, freq="D"),
            "basin": list(basins),
        },
    )


@pytest.fixture
def s3_config(monkeypatch):
    monkeypatch.setattr(
        "hydrodataset.configs.settings.get_s3_config",
        lambda: {
            "bucket": "bucket",
            "prefix": "",
            "endpoint_url": "https://example.invalid",
            "access_key_id": "key",
            "secret_access_key": "secret",
        },
    )


@pytest.fixture
def cloud_reader(s3_config):
    return CamelsUs(
        "s3://bucket/",
        release="2026.12.0",
        read_only=True,
    )


def test_exception_hierarchy_and_public_exports():
    import hydrodataset

    assert issubclass(StationNotFoundError, HydroDatasetError)
    assert issubclass(StationNotFoundError, ValueError)
    assert issubclass(VariableNotFoundError, HydroDatasetError)
    assert issubclass(VariableNotFoundError, ValueError)
    assert issubclass(DatasetPermissionError, HydroDatasetError)
    assert issubclass(DatasetPermissionError, PermissionError)
    assert issubclass(DatasetNotReadyError, HydroDatasetError)
    assert hydrodataset.StationNotFoundError is StationNotFoundError
    assert hydrodataset.VariableNotFoundError is VariableNotFoundError
    assert hydrodataset.DatasetPermissionError is DatasetPermissionError
    assert hydrodataset.DatasetNotReadyError is DatasetNotReadyError


@pytest.mark.parametrize(
    "requested, expected",
    [
        (["MISSING"], ["MISSING"]),
        (["ST1", "MISSING"], ["MISSING"]),
    ],
)
def test_local_missing_station_raises(
    local_reader, monkeypatch, requested, expected
):
    monkeypatch.setattr(
        local_reader, "_load_attr_dataset", lambda: _attr_dataset()
    )
    with pytest.raises(StationNotFoundError) as exc_info:
        local_reader.read_attr_xrdataset(
            gage_id_lst=requested, var_lst=["area"]
        )
    assert exc_info.value.missing == expected
    assert exc_info.value.kind == "attributes"


def test_local_missing_station_timeseries_raises(local_reader, monkeypatch):
    monkeypatch.setattr(local_reader, "_load_ts_dataset", lambda **kw: _ts_dataset())
    with pytest.raises(StationNotFoundError) as exc_info:
        local_reader.read_ts_xrdataset(
            gage_id_lst=["ST1", "MISSING"],
            t_range=["2000-01-01", "2000-01-02"],
            var_lst=["streamflow"],
        )
    assert exc_info.value.missing == ["MISSING"]
    assert exc_info.value.kind == "timeseries"


def test_local_missing_and_unknown_variable_raises(local_reader, monkeypatch):
    monkeypatch.setattr(
        local_reader,
        "_load_attr_dataset",
        lambda: xr.Dataset(
            {"area_km2": ("basin", [10.0])}, coords={"basin": ["ST1"]}
        ),
    )
    with pytest.raises(VariableNotFoundError) as exc_info:
        local_reader.read_attr_xrdataset(gage_id_lst=["ST1"], var_lst=["p_mean"])
    assert exc_info.value.missing == ["p_mean"]

    with pytest.raises(VariableNotFoundError) as exc_info:
        local_reader.read_attr_xrdataset(gage_id_lst=["ST1"], var_lst=["typo"])
    assert exc_info.value.missing == ["typo"]

    monkeypatch.setattr(
        local_reader,
        "_load_ts_dataset",
        lambda **kw: _ts_dataset().drop_vars("q_obs"),
    )
    with pytest.raises(VariableNotFoundError) as exc_info:
        local_reader.read_ts_xrdataset(
            gage_id_lst=["ST1"],
            t_range=["2000-01-01", "2000-01-02"],
            var_lst=["streamflow"],
        )
    assert exc_info.value.missing == ["streamflow"]

    with pytest.raises(VariableNotFoundError) as exc_info:
        local_reader.read_ts_xrdataset(
            gage_id_lst=["ST1"],
            t_range=["2000-01-01", "2000-01-02"],
            var_lst=["typo"],
        )
    assert exc_info.value.missing == ["typo"]

    with pytest.raises(VariableNotFoundError) as exc_info:
        local_reader.read_ts_xrdataset(
            gage_id_lst=["ST1"],
            t_range=["2000-01-01", "2000-01-02"],
            var_lst=["streamflow"],
            sources={"streamflow": "not-a-source"},
        )
    assert exc_info.value.missing == ["streamflow"]


def test_local_not_ready_and_permission_errors(local_reader, monkeypatch):
    def _missing():
        raise FileNotFoundError("raw CAMELS_US is not available")

    monkeypatch.setattr(local_reader, "cache_attributes_xrdataset", _missing)
    with pytest.raises(DatasetNotReadyError) as exc_info:
        local_reader.read_attr_xrdataset(gage_id_lst=["ST1"], var_lst=["area"])
    assert not isinstance(exc_info.value, DatasetPermissionError)
    assert exc_info.value.store and "fake_attributes.nc" in exc_info.value.store

    def _denied():
        raise PermissionError("access denied")

    monkeypatch.setattr(local_reader, "cache_attributes_xrdataset", _denied)
    with pytest.raises(DatasetPermissionError) as exc_info:
        local_reader.read_attr_xrdataset(gage_id_lst=["ST1"], var_lst=["area"])
    assert isinstance(exc_info.value, PermissionError)

    # Cache generation that silently produces no file is also "not ready".
    monkeypatch.setattr(local_reader, "cache_timeseries_xrdataset", lambda: None)
    with pytest.raises(DatasetNotReadyError):
        local_reader.read_ts_xrdataset(
            gage_id_lst=["ST1"],
            t_range=["2000-01-01", "2000-01-02"],
            var_lst=["streamflow"],
        )


def test_local_open_permission_is_classified(tmp_path, monkeypatch):
    reader = _LocalReader(tmp_path / "raw", cache_path=tmp_path / "cache")
    _attr_dataset().to_netcdf(reader.cache_dir / "fake_attributes.nc")

    def _denied(*args, **kwargs):
        raise PermissionError("ACL denied local cache")

    monkeypatch.setattr("hydrodataset.hydro_dataset.xr.open_dataset", _denied)
    with pytest.raises(DatasetPermissionError):
        reader._load_attr_dataset()


def test_cloud_missing_station_and_variable(cloud_reader, monkeypatch):
    monkeypatch.setattr(
        cloud_reader,
        "_open_zarr_pref_consolidated",
        lambda out, opts: xr.Dataset(
            {"area_km2": ("basin", [10.0, 20.0])},
            coords={"basin": ["01013500", "01022500"]},
        ),
    )
    with pytest.raises(StationNotFoundError) as exc_info:
        cloud_reader.read_attr_xrdataset(
            gage_id_lst=["01013500", "99999999"], var_lst=["area"]
        )
    assert exc_info.value.missing == ["99999999"]

    with pytest.raises(VariableNotFoundError) as exc_info:
        cloud_reader.read_attr_xrdataset(
            gage_id_lst=["01013500"], var_lst=["p_mean"]
        )
    assert exc_info.value.missing == ["p_mean"]

    monkeypatch.setattr(
        cloud_reader,
        "_open_zarr_pref_consolidated",
        lambda out, opts: xr.Dataset(
            {"pcp_obs": (("time", "basin"), [[1.0], [2.0]])},
            coords={
                "time": pd.date_range("2000-01-01", periods=2, freq="D"),
                "basin": ["01013500"],
            },
        ),
    )
    with pytest.raises(VariableNotFoundError) as exc_info:
        cloud_reader.read_ts_xrdataset(
            gage_id_lst=["01013500"],
            t_range=["2000-01-01", "2000-01-02"],
            var_lst=["streamflow"],
        )
    assert exc_info.value.missing == ["streamflow"]


@pytest.mark.parametrize(
    "error",
    [
        PermissionError("ACL denied"),
        ClientError(
            {
                "Error": {"Code": "AccessDenied", "Message": "Access Denied"},
                "ResponseMetadata": {"HTTPStatusCode": 403},
            },
            "GetObject",
        ),
    ],
)
def test_cloud_permission_denied_is_classified(
    cloud_reader, monkeypatch, error
):
    def _denied(*args, **kwargs):
        raise error

    monkeypatch.setattr(
        cloud_reader, "_open_zarr_pref_consolidated", _denied
    )
    with pytest.raises(DatasetPermissionError) as exc_info:
        cloud_reader.read_attr_xrdataset(
            gage_id_lst=["01013500"], var_lst=["area"]
        )
    assert isinstance(exc_info.value, PermissionError)
    assert "secret" not in str(exc_info.value)
    assert "key" not in str(exc_info.value)


def test_cloud_object_ids_permission_denied_is_classified(
    cloud_reader, monkeypatch
):
    def _denied(*args, **kwargs):
        raise PermissionError("ACL denied listing release")

    monkeypatch.setattr(
        cloud_reader, "_open_zarr_pref_consolidated", _denied
    )
    with pytest.raises(DatasetPermissionError):
        cloud_reader.read_object_ids()


def test_cloud_release_not_ready_is_dataset_not_ready(
    cloud_reader, monkeypatch
):
    def _missing(*args, **kwargs):
        raise zarr.errors.GroupNotFoundError("store", "path")

    monkeypatch.setattr(
        cloud_reader, "_open_zarr_pref_consolidated", _missing
    )
    with pytest.raises(HydroDatasetError) as exc_info:
        cloud_reader._load_attr_dataset()
    assert isinstance(exc_info.value, DatasetNotReadyError)
    from hydrodataset.configs.release import ReleaseNotReadyError

    assert isinstance(exc_info.value, ReleaseNotReadyError)


def test_cloud_generation_failure_is_not_ready(s3_config, monkeypatch):
    reader = CamelsUs("s3://bucket/")

    class _EmptyFs:
        @staticmethod
        def exists(path):
            return False

    monkeypatch.setattr(reader, "_make_s3fs", lambda: _EmptyFs())
    monkeypatch.setattr(
        reader,
        "_open_zarr_pref_consolidated",
        lambda *a, **k: (_ for _ in ()).throw(
            zarr.errors.GroupNotFoundError("store", "path")
        ),
    )
    monkeypatch.setattr(
        reader,
        "cache_timeseries_to_zarr",
        lambda: (_ for _ in ()).throw(FileNotFoundError("raw forcing missing")),
    )
    with pytest.raises(DatasetNotReadyError):
        reader._load_ts_dataset()


@pytest.mark.parametrize(
    "cls, batch_suffix",
    [
        (Camelsh, "camelsh"),
        (Estreams, "estreams"),
        (GrdcCaravan, "grdc_caravan"),
        (Hysets, "hysets"),
    ],
)
def test_batch_reader_station_variable_and_permission_errors(
    cls, batch_suffix, tmp_path, monkeypatch
):
    reader = cls.__new__(cls)
    reader.data_source_dir = tmp_path / "raw"
    reader.cache_dir = tmp_path
    reader.region = None
    reader.download = False
    reader.release = None
    reader.read_only = False
    reader._storage_options = None
    reader._active_release_id = None

    mapping = cls._dynamic_variable_mapping["precipitation"]
    actual_precip = mapping["sources"][mapping["default_source"]]["specific_name"]
    batch = xr.Dataset(
        {
            actual_precip: (
                ("time", "basin"),
                [[1.0, 2.0], [3.0, 4.0]],
            )
        },
        coords={
            "time": pd.date_range("2000-01-01", periods=2, freq="D"),
            "basin": ["ST1", "ST2"],
        },
    )
    batch_path = tmp_path / f"batch001_{batch_suffix}_timeseries.nc"
    batch.to_netcdf(batch_path)

    result = reader.read_ts_xrdataset(
        gage_id_lst=["ST1"],
        t_range=["2000-01-01", "2000-01-02"],
        var_lst=["precipitation"],
    )
    assert result["precipitation"].values.flatten().tolist() == [1.0, 3.0]

    with pytest.raises(StationNotFoundError) as exc_info:
        reader.read_ts_xrdataset(
            gage_id_lst=["ST1", "MISSING"],
            t_range=["2000-01-01", "2000-01-02"],
            var_lst=["precipitation"],
        )
    assert exc_info.value.missing == ["MISSING"]

    other_std = next(k for k in cls._dynamic_variable_mapping if k != "precipitation")
    with pytest.raises(VariableNotFoundError) as exc_info:
        reader.read_ts_xrdataset(
            gage_id_lst=["ST1"],
            t_range=["2000-01-01", "2000-01-02"],
            var_lst=[other_std],
        )
    assert exc_info.value.missing == [other_std]

    def _denied(*args, **kwargs):
        raise PermissionError("ACL denied batch cache")

    monkeypatch.setattr(xr, "open_dataset", _denied)
    with pytest.raises(DatasetPermissionError):
        reader.read_ts_xrdataset(
            gage_id_lst=["ST1"],
            t_range=["2000-01-01", "2000-01-02"],
            var_lst=["precipitation"],
        )
