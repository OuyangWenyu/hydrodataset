"""Regression tests for release publication and explicit-store edge cases."""

from __future__ import annotations

import pytest
import xarray as xr
import zarr

from hydrodataset.camels_fr import CamelsFr
from hydrodataset.configs import release
from hydrodataset.lamah_ce import LamahCe
from tests.test_release_versioning import _FakeS3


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


def test_partial_timeseries_is_not_published_by_attributes_metadata():
    fs = _FakeS3()
    base = "bucket/zarr/demo/releases/r1"
    fs.add(f"{base}/attributes.zarr/.zgroup", b"{}")
    # Simulate a timeseries writer that stopped after creating the group.
    fs.add(f"{base}/timeseries.zarr/.zgroup", b"{}")

    manifest = release.update_release_metadata(
        fs,
        bucket="bucket",
        prefix="",
        dataset_id="demo",
        release_id="r1",
        kind="attributes",
        stations=["a"],
    )
    assert manifest["attributes"] == "attributes.zarr"
    assert manifest["timeseries"] is None
    assert "timeseries" not in manifest["checksum"]["components"]
    assert "bucket/zarr/demo/current.json" not in fs.files

    with pytest.raises(release.ReleaseIntegrityError, match="incomplete"):
        release.verify_release_integrity(
            fs,
            bucket="bucket",
            prefix="",
            dataset_id="demo",
            release_id="r1",
        )

    # A retry of the attributes metadata callback still must not promote the
    # directory-only timeseries store to current.
    manifest = release.update_release_metadata(
        fs,
        bucket="bucket",
        prefix="",
        dataset_id="demo",
        release_id="r1",
        kind="attributes",
        stations=["a"],
    )
    assert manifest["timeseries"] is None
    assert "bucket/zarr/demo/current.json" not in fs.files


def test_explicit_component_uris_read_object_ids_without_current(s3_config):
    ds = CamelsFr(
        "s3://bucket/prefix",
        attributes_uri="s3://store-a/attributes.zarr",
        timeseries_uri="s3://store-b/timeseries.zarr",
    )
    assert ds.release_id is None
    opened = []

    def _open(out, opts):
        opened.append(out)
        return xr.Dataset(coords={"basin": ["b", "a"]})

    ds._open_zarr_pref_consolidated = _open
    ids = ds.read_object_ids()
    assert ids.tolist() == ["b", "a"]
    assert opened == [
        "s3://store-a/attributes.zarr",
        "s3://store-b/timeseries.zarr",
    ]


def test_lamah_ce_first_stations_generation_reopens_release_path(
    s3_config, monkeypatch
):
    fs = _FakeS3()
    monkeypatch.setattr(LamahCe, "_make_s3fs", lambda self: fs)
    ds = LamahCe("s3://bucket/prefix")
    opened = []

    def _open(path, **_kwargs):
        opened.append(path)
        if len(opened) == 1:
            raise zarr.errors.GroupNotFoundError("store", "path")
        return xr.Dataset(coords={"ID": ["1"]})

    def _fake_cache_stations():
        # Mimic the release writer setting the active release id.
        ds._active_release_id = "2026.12.0"

    monkeypatch.setattr("hydrodataset.lamah_ce.xr.open_zarr", _open)
    monkeypatch.setattr(
        ds, "cache_stations_to_zarr", _fake_cache_stations
    )
    ds.read_stations_xrdataset()
    assert opened == [
        "s3://bucket/prefix/zarr/lamahce_stations.zarr",
        "s3://bucket/prefix/zarr/lamah_ce/releases/2026.12.0/stations.zarr",
    ]


def test_lamah_ce_explicit_component_uris_do_not_bind_stations_to_timeseries(
    s3_config,
):
    ds = LamahCe(
        "s3://bucket/prefix",
        attributes_uri="s3://store-a/attributes.zarr",
        timeseries_uri="s3://store-b/timeseries.zarr",
    )
    assert ds._resolve_zarr_path("lamahce_attributes.zarr")[0] == (
        "s3://store-a/attributes.zarr"
    )
    assert ds._resolve_zarr_path("lamahce_timeseries.zarr")[0] == (
        "s3://store-b/timeseries.zarr"
    )
    with pytest.raises(
        release.ReleaseNotReadyError, match="stations.zarr is not bound"
    ):
        ds._zarr_path_and_opts("lamahce_stations.zarr")
    with pytest.raises(release.ReleaseNotReadyError):
        ds.read_stations_xrdataset()
