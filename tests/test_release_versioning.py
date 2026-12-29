"""Unit tests for the release-based cloud Zarr layout (Issue #34)."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone

import pytest
import xarray as xr
import zarr

from hydrodataset.camels_us import CamelsUs
from hydrodataset.configs import release
from hydrodataset.hydro_dataset import StandardVariable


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


def test_writes_are_immutable_and_explicit_release_can_continue(fake_s3):
    ds = CamelsUs("s3://bucket/")
    out, _ = ds._zarr_path_and_opts("camels_us_attributes.zarr", write=True)
    assert out.endswith(f"/releases/{ds._active_release_id}/attributes.zarr")

    fake_s3.add(
        f"bucket/zarr/camels_us/releases/{ds._active_release_id}/attributes.zarr/.zgroup",
        b"{}",
    )
    fake_s3.add(
        f"bucket/zarr/camels_us/releases/{ds._active_release_id}/timeseries.zarr/.zgroup",
        b"{}",
    )
    ds._update_release_metadata("attributes", stations=["01013500"])
    current = json.loads(
        fake_s3.files["bucket/zarr/camels_us/current.json"].decode()
    )
    assert current == {"release_id": ds._active_release_id}

    with pytest.raises(release.ReleaseError):
        CamelsUs("s3://bucket/")._zarr_path_and_opts(
            "camels_us_timeseries.zarr", write=True
        )

    pinned = CamelsUs("s3://bucket/", release="2026.12.0")
    out, _ = pinned._zarr_path_and_opts(
        "camels_us_timeseries.zarr", write=True
    )
    assert out.endswith("/releases/2026.12.0/timeseries.zarr")


def test_read_only_instance_rejects_cache_writes(fake_s3):
    ds = CamelsUs("s3://bucket/", release="2026.12.0", read_only=True)
    with pytest.raises(PermissionError):
        ds._zarr_path_and_opts("camels_us_timeseries.zarr", write=True)


def test_manifest_and_current_pointer_content(fake_s3):
    fake_s3.add(
        "bucket/zarr/camels_us/releases/2026.12.0/attributes.zarr/.zgroup",
        b"{}",
    )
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
    )
    assert manifest["dataset"] == "camels_us"
    assert manifest["release_id"] == "2026.12.0"
    assert manifest["upstream_version"] == "v1.2"
    assert manifest["schema_version"] == 2
    assert manifest["attributes"] == "attributes.zarr"
    assert manifest["timeseries"] is None
    assert manifest["basin_index"] == "basins.json"
    assert manifest["hydrodataset_version"]
    assert manifest["aqua_fetch_version"]
    stored = json.loads(
        fake_s3.files[
            "bucket/zarr/camels_us/releases/2026.12.0/manifest.json"
        ].decode()
    )
    assert stored == manifest
    # current.json is only written once both components exist.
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
    )
    assert manifest2["attributes"] == "attributes.zarr"
    assert manifest2["timeseries"] == "timeseries.zarr"
    assert manifest2["created_at"] == created_at
    assert json.loads(
        fake_s3.files["bucket/zarr/camels_us/current.json"].decode()
    ) == {"release_id": "2026.12.0"}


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
