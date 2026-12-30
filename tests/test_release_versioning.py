"""Unit tests for the release-based cloud Zarr layout (Issue #34)."""

from __future__ import annotations

import io
import json
import hashlib
from datetime import datetime, timezone

import pytest
import xarray as xr
import zarr

from hydrodataset.camels_us import CamelsUs
from hydrodataset.configs import release
from hydrodataset.hydro_dataset import StandardVariable
from tests.release_helpers import (
    add_component,
    build_release,
    record_component,
)


class _FakeS3:
    """Minimal s3fs-like object for manifest and current-pointer tests."""

    def __init__(self):
        self.files = {}

    @staticmethod
    def _key(path):
        return str(path).removeprefix("s3://")

    def add(self, path, data):
        self.files[self._key(path)] = (
            data.encode("utf-8") if isinstance(data, str) else data
        )

    def exists(self, path):
        key = self._key(path).rstrip("/")
        return key in self.files or any(
            p.startswith(key + "/") for p in self.files
        )

    def find(self, path, detail=False, **_kwargs):
        key = self._key(path).rstrip("/")
        prefix = key + "/"
        matches = sorted(
            p for p in self.files if p == key or p.startswith(prefix)
        )
        if detail:
            return {
                p: {
                    "name": p,
                    "size": len(self.files[p]),
                    "type": "file",
                }
                for p in matches
            }
        return matches

    def rm(self, path, recursive=False):
        key = self._key(path).rstrip("/")
        if recursive:
            for p in [
                p
                for p in self.files
                if p == key or p.startswith(key + "/")
            ]:
                del self.files[p]
            return
        del self.files[key]

    def open(self, path, mode="rb", **_kwargs):
        key = self._key(path)
        if "r" in mode:
            if key not in self.files:
                raise FileNotFoundError(key)
            return io.BytesIO(self.files[key])

        class _Writer(io.BytesIO):
            def close(self_inner):
                self.files[key] = self_inner.getvalue()
                super().close()

        return _Writer()


@pytest.fixture
def fake_s3(monkeypatch):
    fs = _FakeS3()
    monkeypatch.setattr(
        CamelsUs,
        "_make_s3fs",
        lambda self: fs,
    )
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
    return fs


def test_release_paths_layout():
    paths = release.release_paths("bucket", "", "camels_us", "2026.12.0")
    assert paths["dataset_root"] == "s3://bucket/zarr/camels_us"
    assert paths["current"] == "s3://bucket/zarr/camels_us/current.json"
    assert (
        paths["attributes"]
        == "s3://bucket/zarr/camels_us/releases/2026.12.0/attributes.zarr"
    )
    assert (
        paths["timeseries"]
        == "s3://bucket/zarr/camels_us/releases/2026.12.0/timeseries.zarr"
    )
    assert (
        paths["manifest"]
        == "s3://bucket/zarr/camels_us/releases/2026.12.0/manifest.json"
    )
    assert paths["commits"] == "s3://bucket/zarr/camels_us/commits"
    assert (
        paths["reserved"]
        == "s3://bucket/zarr/camels_us/releases/2026.12.0/reserved.json"
    )
    assert (
        paths["sealed"]
        == "s3://bucket/zarr/camels_us/releases/2026.12.0/sealed.json"
    )
    assert (
        paths["failed"]
        == "s3://bucket/zarr/camels_us/releases/2026.12.0/failed.json"
    )
    assert (
        paths["locks"]
        == "s3://bucket/zarr/camels_us/locks/releases/2026.12.0"
    )
    staging = release.release_paths(
        "bucket", "", "camels_us", "2026.12.0", staging_id="build-1"
    )
    assert (
        staging["attributes"]
        == "s3://bucket/zarr/camels_us/staging/build-1/attributes.zarr"
    )
    assert staging["commits"] == paths["commits"]


def test_release_id_validation_and_default(monkeypatch):
    assert release.validate_release_id("2026.12.0") == "2026.12.0"
    with pytest.raises(release.ReleaseError):
        release.validate_release_id("../other")
    with pytest.raises(release.ReleaseError):
        release.validate_release_id("")

    monkeypatch.delenv("HYDRODATASET_RELEASE_ID", raising=False)
    expected = datetime.now(timezone.utc).strftime("%Y.%m.0")
    assert release.default_release_id() == expected
    monkeypatch.setenv("HYDRODATASET_RELEASE_ID", "2026.12.3")
    assert release.default_release_id() == "2026.12.3"


def test_explicit_release_paths(fake_s3):
    ds = CamelsUs(
        "s3://bucket/",
        release="2026.12.0",
        read_only=True,
    )
    attr_path, _ = ds._zarr_path_and_opts("camels_us_attributes.zarr")
    ts_path, _ = ds._zarr_path_and_opts("camels_us_timeseries.zarr")
    assert attr_path.endswith(
        "/zarr/camels_us/releases/2026.12.0/attributes.zarr"
    )
    assert ts_path.endswith(
        "/zarr/camels_us/releases/2026.12.0/timeseries.zarr"
    )
    assert ds.release_id == "2026.12.0"


def test_legacy_fallback_and_current_pointer(fake_s3):
    ds = CamelsUs("s3://bucket/")
    attr_path, _ = ds._zarr_path_and_opts("camels_us_attributes.zarr")
    assert attr_path == "s3://bucket/zarr/camels_us_attributes.zarr"

    fake_s3.add(
        "bucket/zarr/camels_us/current.json",
        json.dumps({"release_id": "2026.12.0"}),
    )
    attr_path, _ = ds._zarr_path_and_opts("camels_us_attributes.zarr")
    assert attr_path.endswith(
        "/zarr/camels_us/releases/2026.12.0/attributes.zarr"
    )


def test_read_only_requires_current_or_explicit_release(fake_s3):
    ds = CamelsUs("s3://bucket/", read_only=True)
    with pytest.raises(release.ReleaseNotFoundError):
        ds._zarr_path_and_opts("camels_us_timeseries.zarr")


def test_published_release_is_immutable_and_new_release_can_publish(fake_s3):
    ds = CamelsUs("s3://bucket/")
    out, _ = ds._zarr_path_and_opts("camels_us_attributes.zarr", write=True)
    assert out.endswith(f"/releases/{ds._active_release_id}/attributes.zarr")
    reserved_key = (
        "bucket/zarr/camels_us/releases/"
        f"{ds._active_release_id}/reserved.json"
    )
    assert fake_s3.exists(reserved_key)
    for kind in ("attributes", "timeseries"):
        add_component(
            fake_s3,
            dataset_id="camels_us",
            release_id=ds._active_release_id,
            kind=kind,
        )
        record_component(
            fake_s3,
            dataset_id="camels_us",
            release_id=ds._active_release_id,
            kind=kind,
            build_token=ds._build_token,
        )
    # Building components never moves the current pointer.
    assert "bucket/zarr/camels_us/current.json" not in fake_s3.files
    ds.seal_release()
    assert "bucket/zarr/camels_us/current.json" not in fake_s3.files
    promoted = ds.promote_release(expected_revision=0)
    assert promoted["promoted"] is True
    assert promoted["revision"] == 1
    current = json.loads(
        fake_s3.files["bucket/zarr/camels_us/current.json"].decode()
    )
    assert current == {
        "release_id": ds._active_release_id,
        "revision": 1,
    }

    with pytest.raises(release.ReleaseError):
        CamelsUs("s3://bucket/")._zarr_path_and_opts(
            "camels_us_timeseries.zarr", write=True
        )

    # The just-published release is frozen: reading is allowed, but writing
    # either component again must not overwrite it.
    pinned = CamelsUs("s3://bucket/", release=ds._active_release_id)
    with pytest.raises(release.ReleaseError):
        pinned._zarr_path_and_opts(
            "camels_us_timeseries.zarr", write=True
        )
    with pytest.raises(release.ReleaseError):
        pinned._zarr_path_and_opts(
            "camels_us_attributes.zarr", write=True
        )

    # Publishing a new release id remains possible even while current.json
    # points at an older immutable release.
    new_release = CamelsUs("s3://bucket/", release="2026.12.1")
    out, _ = new_release._zarr_path_and_opts(
        "camels_us_timeseries.zarr", write=True
    )
    assert out.endswith("/releases/2026.12.1/timeseries.zarr")


def test_explicit_release_reads_never_generate(fake_s3, monkeypatch):
    # Deliberately omit read_only: an explicit release is still a strict read.
    ds = CamelsUs("s3://bucket/", release="2026.12.0")

    def _missing(*args, **kwargs):
        raise zarr.errors.GroupNotFoundError("store", "path")

    def _must_not_write(*args, **kwargs):
        raise AssertionError("explicit-release read attempted to write")

    monkeypatch.setattr(ds, "_open_zarr_pref_consolidated", _missing)
    monkeypatch.setattr(ds, "cache_attributes_to_zarr", _must_not_write)
    monkeypatch.setattr(ds, "cache_timeseries_to_zarr", _must_not_write)
    with pytest.raises(release.ReleaseNotReadyError):
        ds._load_attr_dataset()
    with pytest.raises(release.ReleaseNotReadyError):
        ds.read_object_ids()
    assert ds.is_data_ready() is False


def test_immutable_release_metadata_cannot_be_updated(fake_s3):
    release.reserve_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="2026.12.0",
        build_token="token",
    )
    add_component(
        fake_s3,
        dataset_id="camels_us",
        release_id="2026.12.0",
        kind="attributes",
    )
    record_component(
        fake_s3,
        dataset_id="camels_us",
        release_id="2026.12.0",
        kind="attributes",
        build_token="token",
    )
    add_component(
        fake_s3,
        dataset_id="camels_us",
        release_id="2026.12.0",
        kind="timeseries",
    )
    record_component(
        fake_s3,
        dataset_id="camels_us",
        release_id="2026.12.0",
        kind="timeseries",
        build_token="token",
    )
    with pytest.raises(release.ReleaseError, match="recorded|write-once"):
        record_component(
            fake_s3,
            dataset_id="camels_us",
            release_id="2026.12.0",
            kind="timeseries",
            build_token="token",
        )
    release.seal_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="2026.12.0",
        build_token="token",
    )
    with pytest.raises(release.ReleaseError, match="sealed"):
        record_component(
            fake_s3,
            dataset_id="camels_us",
            release_id="2026.12.0",
            kind="attributes",
            build_token="token",
        )


def test_release_rejects_mismatched_station_index(fake_s3):
    release.reserve_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="2026.12.0",
        build_token="token",
    )
    add_component(
        fake_s3,
        dataset_id="camels_us",
        release_id="2026.12.0",
        kind="attributes",
    )
    record_component(
        fake_s3,
        dataset_id="camels_us",
        release_id="2026.12.0",
        kind="attributes",
        build_token="token",
    )
    before = fake_s3.files[
        "bucket/zarr/camels_us/releases/2026.12.0/basins.json"
    ]
    add_component(
        fake_s3,
        dataset_id="camels_us",
        release_id="2026.12.0",
        kind="timeseries",
    )
    with pytest.raises(release.ReleaseError, match="station"):
        record_component(
            fake_s3,
            dataset_id="camels_us",
            release_id="2026.12.0",
            kind="timeseries",
            stations=["01013500", "01022500"],
            build_token="token",
        )
    assert fake_s3.files[
        "bucket/zarr/camels_us/releases/2026.12.0/basins.json"
    ] == before
    assert "bucket/zarr/camels_us/current.json" not in fake_s3.files


def test_complete_release_is_immutable_after_current_moves(fake_s3):
    build_release(
        fake_s3,
        dataset_id="camels_us",
        release_id="rel-A",
        build_token="token-A",
        promote=True,
        expected_revision=0,
    )
    build_release(
        fake_s3,
        dataset_id="camels_us",
        release_id="rel-B",
        build_token="token-B",
        promote=True,
        expected_revision=1,
    )
    assert release.read_current_state(fake_s3, "bucket", "", "camels_us") == (
        "rel-B",
        2,
    )
    with pytest.raises(release.ReleaseError, match="immutable"):
        record_component(
            fake_s3,
            dataset_id="camels_us",
            release_id="rel-A",
            kind="timeseries",
            build_token="token-A",
        )


def test_missing_pinned_release_does_not_fallback(fake_s3, monkeypatch):
    ds_a = CamelsUs("s3://bucket/", release="rel-A", read_only=True)
    ds_missing = CamelsUs(
        "s3://bucket/", release="rel-missing", read_only=True
    )
    seen = []

    def _open(out, _opts):
        seen.append(out)
        if "/releases/rel-A/" in out:
            return xr.Dataset(
                {"area_km2": ("basin", [1.0])},
                coords={"basin": ["01013500"]},
            )
        raise zarr.errors.GroupNotFoundError("store", "path")

    monkeypatch.setattr(ds_a, "_open_zarr_pref_consolidated", _open)
    monkeypatch.setattr(
        ds_missing, "_open_zarr_pref_consolidated", _open
    )
    assert ds_a.read_attr_xrdataset(
        gage_id_lst=["01013500"], var_lst=["area"]
    )["area"].values.tolist() == [1.0]
    with pytest.raises(release.ReleaseNotReadyError):
        ds_missing.read_attr_xrdataset(
            gage_id_lst=["01013500"], var_lst=["area"]
        )
    assert ds_a.read_attr_xrdataset(
        gage_id_lst=["01013500"], var_lst=["area"]
    )["area"].values.tolist() == [1.0]
    assert seen
    assert all(
        "/releases/rel-A/" in path or "/releases/rel-missing/" in path
        for path in seen
    )


def test_read_only_instance_rejects_cache_writes(fake_s3):
    ds = CamelsUs("s3://bucket/", release="2026.12.0", read_only=True)
    with pytest.raises(PermissionError):
        ds._zarr_path_and_opts("camels_us_timeseries.zarr", write=True)


def test_read_only_cache_writers_fail_before_raw_access(fake_s3, monkeypatch):
    ds = CamelsUs("s3://bucket/", release="2026.12.0", read_only=True)

    def _must_not_touch_raw(*args, **kwargs):
        raise AssertionError("read-only writer accessed raw storage")

    monkeypatch.setattr(ds, "_make_s3fs", _must_not_touch_raw)
    with pytest.raises(PermissionError, match="read-only"):
        ds.cache_attributes_to_zarr()
    with pytest.raises(PermissionError, match="read-only"):
        ds.cache_timeseries_to_zarr()


def test_manifest_and_current_pointer_content(fake_s3):
    release.reserve_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="2026.12.0",
        build_token="token",
    )
    fake_s3.add(
        "bucket/zarr/camels_us/releases/2026.12.0/attributes.zarr/.zgroup",
        b"{}",
    )
    attr_vars = {
        "area_km2": {
            "dtype": "float64",
            "dims": ["basin"],
            "units": "km^2",
            "standard_names": ["area"],
            "sources": [
                {"standard_name": "area", "source": "attributes"}
            ],
            "missing": {"count": 0, "fraction": 0.0, "fill_value": None},
        }
    }
    manifest = release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="2026.12.0",
        kind="attributes",
        stations=["01013500", "01022500"],
        upstream_version="v1.2",
        schema_version=2,
        variables=attr_vars,
        build_token="token",
    )
    assert manifest["dataset"] == "camels_us"
    assert manifest["manifest_version"] == 2
    assert manifest["release_id"] == "2026.12.0"
    assert manifest["upstream_version"] == "v1.2"
    assert manifest["schema_version"] == 2
    assert manifest["attributes"] == "attributes.zarr"
    assert manifest["timeseries"] is None
    assert manifest["basin_index"] == "basins.json"
    assert manifest["hydrodataset_version"]
    assert manifest["aqua_fetch_version"]
    assert manifest["basin_count"] == 2
    assert manifest["variables"] == {"attributes": attr_vars}
    assert manifest["time_axis"] == {}
    basin_bytes = fake_s3.files[
        "bucket/zarr/camels_us/releases/2026.12.0/basins.json"
    ]
    assert manifest["checksum"]["algorithm"] == "sha256"
    assert (
        manifest["checksum"]["basins"]
        == hashlib.sha256(basin_bytes).hexdigest()
    )
    attr_checksum = manifest["checksum"]["components"]["attributes"]
    assert attr_checksum["algorithm"] == "sha256-tree-v1"
    assert attr_checksum["object_count"] == 1
    assert attr_checksum["value"].startswith("sha256:")
    assert attr_checksum["checksums_file"] == "checksums.attributes.json"
    stored = json.loads(
        fake_s3.files[
            "bucket/zarr/camels_us/releases/2026.12.0/manifest.json"
        ].decode()
    )
    assert stored == manifest
    # Building a manifest never writes current.json.
    assert "bucket/zarr/camels_us/current.json" not in fake_s3.files
    assert json.loads(
        fake_s3.files[
            "bucket/zarr/camels_us/releases/2026.12.0/basins.json"
        ].decode()
    ) == ["01013500", "01022500"]

    created_at = manifest["created_at"]
    fake_s3.add(
        "bucket/zarr/camels_us/releases/2026.12.0/timeseries.zarr/.zgroup",
        b"{}",
    )
    ts_vars = {
        "q_cms_obs": {
            "dtype": "float64",
            "dims": ["basin", "time"],
            "units": "m^3/s",
            "standard_names": ["streamflow"],
            "sources": [
                {"standard_name": "streamflow", "source": "usgs"}
            ],
            "missing": {"count": 0, "fraction": 0.0, "fill_value": None},
        }
    }
    time_axis = {
        "start": "1990-01-01T00:00:00",
        "end": "1990-01-02T00:00:00",
        "length": 2,
        "step": "P1D",
        "coordinate_units": "nanoseconds since 1970-01-01",
    }
    manifest2 = release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="2026.12.0",
        kind="timeseries",
        stations=["01013500", "01022500"],
        upstream_version="v1.2",
        schema_version=2,
        variables=ts_vars,
        time_axis=time_axis,
        build_token="token",
    )
    assert manifest2["attributes"] == "attributes.zarr"
    assert manifest2["timeseries"] == "timeseries.zarr"
    assert manifest2["created_at"] == created_at
    assert manifest2["variables"] == {
        "attributes": attr_vars,
        "timeseries": ts_vars,
    }
    assert manifest2["time_axis"] == {"timeseries": time_axis}
    assert manifest2["basin_count"] == 2
    assert manifest2["checksum"]["basins"] == manifest["checksum"]["basins"]
    assert (
        manifest2["checksum"]["components"]["attributes"]
        == attr_checksum
    )
    ts_checksum = manifest2["checksum"]["components"]["timeseries"]
    assert ts_checksum["algorithm"] == "sha256-tree-v1"
    assert ts_checksum["object_count"] == 1
    assert "bucket/zarr/camels_us/current.json" not in fake_s3.files
    release.seal_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="2026.12.0",
        build_token="token",
    )
    assert "bucket/zarr/camels_us/current.json" not in fake_s3.files
    release.promote_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="2026.12.0",
        expected_revision=0,
    )
    assert json.loads(
        fake_s3.files["bucket/zarr/camels_us/current.json"].decode()
    ) == {"release_id": "2026.12.0", "revision": 1}


def test_read_only_missing_store_raises_without_writing(fake_s3, monkeypatch):
    ds = CamelsUs(
        "s3://bucket/",
        release="2026.12.0",
        read_only=True,
    )

    def _missing(*args, **kwargs):
        raise zarr.errors.GroupNotFoundError("store", "path")

    def _must_not_write(*args, **kwargs):
        raise AssertionError("read-only read attempted to write a cache")

    monkeypatch.setattr(ds, "_open_zarr_pref_consolidated", _missing)
    monkeypatch.setattr(ds, "cache_timeseries_to_zarr", _must_not_write)
    with pytest.raises(release.ReleaseNotReadyError):
        ds._load_ts_dataset()


def test_read_object_ids_uses_release_zarr_coordinate(fake_s3, monkeypatch):
    ds = CamelsUs(
        "s3://bucket/",
        release="2026.12.0",
        read_only=True,
    )
    seen = []

    def _open(out, opts):
        seen.append(out)
        return xr.Dataset(
            coords={"basin": ["01013500", "01022500", "06775500"]}
        )

    monkeypatch.setattr(ds, "_open_zarr_pref_consolidated", _open)
    ids = ds.read_object_ids()
    assert list(ids) == ["01013500", "01022500"]
    assert seen and "/releases/2026.12.0/" in seen[0]


def test_open_dataset_forwards_release_and_read_only(fake_s3):
    from hydrodataset import open_dataset

    ds = open_dataset(
        "camels_us",
        source="cloud",
        release="2026.12.0",
        read_only=True,
    )
    assert isinstance(ds, CamelsUs)
    assert ds.release_id == "2026.12.0"
    assert ds.read_only is True
