"""Zarr tree checksums and distributed publish lock tests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from hydrodataset.camels_us import CamelsUs
from hydrodataset.configs import release
from hydrodataset.configs.release import (
    PublishLock,
    ReleaseIntegrityError,
    ReleaseLockError,
)
from tests.test_release_versioning import _FakeS3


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


@pytest.fixture(autouse=True)
def fake_conditional_put(monkeypatch):
    def _put(fs, bucket, key, data):
        full = f"{bucket}/{key}"
        if fs.exists(full):
            return False
        fs.add(full, data)
        return True

    monkeypatch.setattr(release, "_conditional_put_object", _put)


def _add_store(fake_s3, release_id: str, kind: str):
    base = f"bucket/zarr/camels_us/releases/{release_id}/{kind}.zarr"
    fake_s3.add(f"{base}/.zgroup", b'{"zarr_format": 2}')
    fake_s3.add(f"{base}/var/c/0/0", b"chunk-a")
    fake_s3.add(f"{base}/var/c/0/1", b"chunk-b")
    return base


def test_release_error_exports():
    import hydrodataset

    assert hydrodataset.ReleaseError is release.ReleaseError
    assert hydrodataset.ReleaseIntegrityError is ReleaseIntegrityError
    assert hydrodataset.ReleaseLockError is ReleaseLockError


def test_tree_checksum_is_deterministic_and_detects_changes(fake_s3):
    base = _add_store(fake_s3, "rel-A", "attributes")
    first = release.collect_zarr_tree_checksum(
        fake_s3, f"s3://{base}"
    )
    second = release.collect_zarr_tree_checksum(
        fake_s3, f"s3://{base}"
    )
    assert first == second
    assert first["format"] == "sha256-tree-v1"
    assert first["object_count"] == 3
    assert first["size_bytes"] == (
        len(b'{"zarr_format": 2}') + len(b"chunk-a") + len(b"chunk-b")
    )
    assert first["value"].startswith("sha256:")
    assert [item["path"] for item in first["objects"]] == sorted(
        item["path"] for item in first["objects"]
    )

    fake_s3.add(f"{base}/var/c/0/1", b"changed-chunk")
    changed = release.collect_zarr_tree_checksum(
        fake_s3, f"s3://{base}"
    )
    assert changed["value"] != first["value"]
    fake_s3.add(f"{base}/var/c/0/2", b"extra-chunk")
    added = release.collect_zarr_tree_checksum(
        fake_s3, f"s3://{base}"
    )
    assert added["object_count"] == 4
    assert added["value"] != changed["value"]


def test_manifest_contains_component_tree_checksums(fake_s3):
    _add_store(fake_s3, "rel-A", "attributes")
    manifest = release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        kind="attributes",
        stations=["01013500"],
    )
    attr = manifest["checksum"]["components"]["attributes"]
    assert attr["algorithm"] == "sha256-tree-v1"
    assert attr["object_count"] == 3
    assert attr["checksums_file"] == "checksums.attributes.json"
    sidecar_key = (
        "bucket/zarr/camels_us/releases/rel-A/checksums.attributes.json"
    )
    assert sidecar_key in fake_s3.files
    sidecar = json.loads(fake_s3.files[sidecar_key].decode())
    assert sidecar["value"] == attr["value"]
    assert (
        "sha256:" + hashlib.sha256(fake_s3.files[sidecar_key]).hexdigest()
        == attr["checksums_sha256"]
    )
    assert "timeseries" not in manifest["checksum"]["components"]
    assert "bucket/zarr/camels_us/current.json" not in fake_s3.files

    _add_store(fake_s3, "rel-A", "timeseries")
    manifest2 = release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        kind="timeseries",
        stations=["01013500"],
    )
    assert set(manifest2["checksum"]["components"]) == {
        "attributes",
        "timeseries",
    }
    assert (
        manifest2["checksum"]["components"]["attributes"] == attr
    )
    assert "bucket/zarr/camels_us/current.json" in fake_s3.files


def test_verify_release_integrity_success_and_detects_tampering(fake_s3):
    _add_store(fake_s3, "rel-A", "attributes")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        kind="attributes",
        stations=["01013500"],
    )
    _add_store(fake_s3, "rel-A", "timeseries")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        kind="timeseries",
        stations=["01013500"],
    )

    report = release.verify_release_integrity(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
    )
    assert report["verified"] is True
    assert report["components"]["attributes"]["object_count"] == 3
    assert report["components"]["timeseries"]["object_count"] == 3

    fake_s3.add(
        "bucket/zarr/camels_us/releases/rel-A/timeseries.zarr/var/c/0/0",
        b"tampered",
    )
    with pytest.raises(ReleaseIntegrityError, match="changed|mismatch"):
        release.verify_release_integrity(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="camels_us",
            release_id="rel-A",
        )


def test_verify_release_integrity_detects_sidecar_tampering(fake_s3):
    _add_store(fake_s3, "rel-A", "attributes")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        kind="attributes",
        stations=["01013500"],
    )
    _add_store(fake_s3, "rel-A", "timeseries")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        kind="timeseries",
        stations=["01013500"],
    )
    fake_s3.add(
        "bucket/zarr/camels_us/releases/rel-A/checksums.attributes.json",
        b'{"tampered": true}',
    )
    with pytest.raises(ReleaseIntegrityError, match="sidecar"):
        release.verify_release_integrity(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="camels_us",
            release_id="rel-A",
        )


def test_verify_release_method(fake_s3):
    ds = CamelsUs("s3://bucket/", release="rel-A", read_only=True)
    _add_store(fake_s3, "rel-A", "attributes")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        kind="attributes",
        stations=["01013500"],
    )
    _add_store(fake_s3, "rel-A", "timeseries")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        kind="timeseries",
        stations=["01013500"],
    )
    assert ds.verify_release()["verified"] is True


def test_publish_lock_blocks_second_owner_and_releases(fake_s3):
    first = CamelsUs("s3://bucket/", release="rel-A")
    second = CamelsUs("s3://bucket/", release="rel-A")
    lock_key = release.release_paths(
        "bucket", "", "camels_us", "rel-A"
    )["lock"].removeprefix("s3://")

    with first.publish_lock() as lock:
        assert fake_s3.exists(lock_key)
        assert isinstance(lock, PublishLock)
        with pytest.raises(ReleaseLockError, match="locked"):
            with second.publish_lock():
                pass
        with pytest.raises(ValueError, match="does not match"):
            with first.publish_lock("rel-B"):
                pass
    assert not fake_s3.exists(lock_key)
    with second.publish_lock():
        assert fake_s3.exists(lock_key)
    assert not fake_s3.exists(lock_key)


def test_stale_lock_requires_force_unlock(fake_s3):
    ds = CamelsUs("s3://bucket/", release="rel-A")
    lock_path = release.release_paths(
        "bucket", "", "camels_us", "rel-A"
    )["lock"]
    stale = {
        "lock_version": 1,
        "dataset": "camels_us",
        "release_id": "rel-A",
        "owner": "dead-host:1:old",
        "token": "old-token",
        "acquired_at": (
            datetime.now(timezone.utc) - timedelta(hours=2)
        ).isoformat(),
        "expires_at": (
            datetime.now(timezone.utc) - timedelta(hours=1)
        ).isoformat(),
    }
    fake_s3.add(
        lock_path.removeprefix("s3://"),
        json.dumps(stale).encode("utf-8"),
    )
    with pytest.raises(ReleaseLockError, match="Stale publish lock"):
        with ds.publish_lock():
            pass
    ds.force_unlock_release()
    assert not fake_s3.exists(lock_path.removeprefix("s3://"))
    with ds.publish_lock():
        assert fake_s3.exists(lock_path.removeprefix("s3://"))


def test_publish_lock_refresh_preserves_token(fake_s3):
    ds = CamelsUs("s3://bucket/", release="rel-A")
    lock_path = release.release_paths(
        "bucket", "", "camels_us", "rel-A"
    )["lock"].removeprefix("s3://")
    with ds.publish_lock() as lock:
        before = json.loads(fake_s3.files[lock_path].decode())
        lock.refresh()
        after = json.loads(fake_s3.files[lock_path].decode())
        assert before["token"] == after["token"]
        assert after["expires_at"] >= before["expires_at"]
        assert after["acquired_at"] == before["acquired_at"]


def test_cache_writer_holds_lock_during_body_and_releases(fake_s3, monkeypatch):
    ds = CamelsUs("s3://bucket/", release="rel-A")
    lock_path = release.release_paths(
        "bucket", "", "camels_us", "rel-A"
    )["lock"].removeprefix("s3://")
    observed = []

    def _fake_path(zarr_name, write=False):
        observed.append(fake_s3.exists(lock_path))
        raise RuntimeError("stop before raw read")

    monkeypatch.setattr(ds, "_zarr_path_and_opts", _fake_path)
    with pytest.raises(RuntimeError, match="stop"):
        ds.cache_attributes_to_zarr()
    with pytest.raises(RuntimeError, match="stop"):
        ds.cache_timeseries_to_zarr()
    assert observed == [True, True]
    assert not fake_s3.exists(lock_path)
