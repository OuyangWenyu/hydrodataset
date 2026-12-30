"""Regression tests for release publication and explicit-store edge cases."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone

import pytest
import s3fs
import xarray as xr
import zarr

from hydrodataset.camels_us import CamelsUs
from hydrodataset.camels_fr import CamelsFr
from hydrodataset.configs import release
from hydrodataset.hydro_dataset import HydroDataset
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


@pytest.fixture
def fake_s3(monkeypatch, s3_config):
    fs = _FakeS3()
    monkeypatch.setattr(HydroDataset, "_make_s3fs", lambda self: fs)

    def _put(fs_arg, bucket, key, data):
        full = f"{bucket}/{key}"
        if fs_arg.exists(full):
            return False
        fs_arg.add(full, data)
        return True

    monkeypatch.setattr(release, "_conditional_put_object", _put)
    return fs


class _RetryPublisher(HydroDataset):
    """Minimal release-aware class whose writers must not run on recovery."""

    _dataset_id = "retry_publisher"
    _use_release_versioning = True

    def __init__(self, uri, *, release=None, read_only=False):
        super().__init__(uri, release=release, read_only=read_only)

    @property
    def _attributes_cache_filename(self):
        return "retry_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        return "retry_timeseries.nc"

    @property
    def default_t_range(self):
        return ["2000-01-01", "2000-01-02"]

    def cache_attributes_to_zarr(self):
        raise AssertionError("attributes writer must not run on retry")

    def cache_timeseries_to_zarr(self):
        raise AssertionError("timeseries writer must not run on retry")


def _publish_release_pair(fs, release_id):
    base = f"bucket/zarr/retry_publisher/releases/{release_id}"
    fs.add(f"{base}/attributes.zarr/.zgroup", b"{}")
    release.update_release_metadata(
        fs,
        bucket="bucket",
        prefix="",
        dataset_id="retry_publisher",
        release_id=release_id,
        kind="attributes",
        stations=["01013500"],
    )
    fs.add(f"{base}/timeseries.zarr/.zgroup", b"{}")
    release.update_release_metadata(
        fs,
        bucket="bucket",
        prefix="",
        dataset_id="retry_publisher",
        release_id=release_id,
        kind="timeseries",
        stations=["01013500"],
    )
    return base


def _prepare_failed_pointer_recovery(fake_s3, monkeypatch):
    _publish_release_pair(fake_s3, "rel-1")
    base2 = f"bucket/zarr/retry_publisher/releases/rel-2"
    fake_s3.add(f"{base2}/attributes.zarr/.zgroup", b"{}")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="retry_publisher",
        release_id="rel-2",
        kind="attributes",
        stations=["01013500"],
    )
    fake_s3.add(f"{base2}/timeseries.zarr/.zgroup", b"{}")
    real_write_json = release.write_json
    injected = {"failed": False}

    def _flaky_write_json(fs, uri, payload):
        if uri.endswith("/current.json") and not injected["failed"]:
            injected["failed"] = True
            raise RuntimeError("injected current pointer write failure")
        return real_write_json(fs, uri, payload)

    monkeypatch.setattr(release, "write_json", _flaky_write_json)
    with pytest.raises(RuntimeError, match="injected"):
        release.update_release_metadata(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="retry_publisher",
            release_id="rel-2",
            kind="timeseries",
            stations=["01013500"],
        )
    monkeypatch.setattr(release, "write_json", real_write_json)
    assert json.loads(
        fake_s3.files["bucket/zarr/retry_publisher/current.json"].decode()
    ) == {"release_id": "rel-1"}
    assert f"{base2}/publish.pending.json" in fake_s3.files
    return base2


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


def test_rewriting_recorded_attribute_invalidates_completion(fake_s3):
    ds = CamelsUs("s3://bucket/", release="rel-A")
    base = "bucket/zarr/camels_us/releases/rel-A"
    fake_s3.add(f"{base}/attributes.zarr/.zgroup", b"{}")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        kind="attributes",
        stations=["01013500"],
    )
    manifest = json.loads(fake_s3.files[f"{base}/manifest.json"].decode())
    assert manifest["attributes"] == "attributes.zarr"

    # Entering a write for the already-recorded component invalidates its
    # completion record before the writer may clear the old store.
    out, _opts, release_id, kind, use_release = ds._resolve_zarr_path(
        "camels_us_attributes.zarr", write=True
    )
    assert release_id == "rel-A" and kind == "attributes" and use_release
    assert out.endswith("/releases/rel-A/attributes.zarr")
    manifest = json.loads(fake_s3.files[f"{base}/manifest.json"].decode())
    assert manifest["attributes"] is None
    assert manifest["checksum"] is None or "attributes" not in manifest[
        "checksum"
    ].get("components", {})

    # Simulate the interrupted rewrite losing the previous attributes store,
    # then a successful timeseries publication.  The old attributes record
    # must not let timeseries promote the release to current.
    fake_s3.rm(f"{base}/attributes.zarr", recursive=True)
    fake_s3.add(f"{base}/timeseries.zarr/.zgroup", b"{}")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        kind="timeseries",
        stations=["01013500"],
    )
    assert "bucket/zarr/camels_us/current.json" not in fake_s3.files
    with pytest.raises(release.ReleaseIntegrityError, match="incomplete"):
        release.verify_release_integrity(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="camels_us",
            release_id="rel-A",
        )


def test_pointer_write_failure_can_be_recovered_by_rerunning_publication(
    fake_s3, monkeypatch
):
    base = "bucket/zarr/retry_publisher/releases/rel-A"
    fake_s3.add(f"{base}/attributes.zarr/.zgroup", b"{}")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="retry_publisher",
        release_id="rel-A",
        kind="attributes",
        stations=["01013500"],
    )
    fake_s3.add(f"{base}/timeseries.zarr/.zgroup", b"{}")

    real_write_json = release.write_json
    injected = {"failed": False}

    def _flaky_write_json(fs, uri, payload):
        if uri.endswith("/current.json") and not injected["failed"]:
            injected["failed"] = True
            raise RuntimeError("injected current pointer write failure")
        return real_write_json(fs, uri, payload)

    monkeypatch.setattr(release, "write_json", _flaky_write_json)
    with pytest.raises(RuntimeError, match="injected"):
        release.update_release_metadata(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="retry_publisher",
            release_id="rel-A",
            kind="timeseries",
            stations=["01013500"],
        )
    assert "bucket/zarr/retry_publisher/current.json" not in fake_s3.files
    assert f"{base}/publish.pending.json" in fake_s3.files
    manifest = json.loads(fake_s3.files[f"{base}/manifest.json"].decode())
    assert manifest["attributes"] and manifest["timeseries"]

    monkeypatch.setattr(release, "write_json", real_write_json)
    ds = _RetryPublisher("s3://bucket/", release="rel-A")
    # The writer must not run; the wrapper only finalizes current.json.
    ds.cache_attributes_to_zarr()
    # A multi-step retry may then reach the other already-published writer.
    ds.cache_timeseries_to_zarr()
    current = json.loads(
        fake_s3.files["bucket/zarr/retry_publisher/current.json"].decode()
    )
    assert current == {"release_id": "rel-A"}
    assert f"{base}/publish.pending.json" not in fake_s3.files
    report = release.verify_release_integrity(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="retry_publisher",
        release_id="rel-A",
    )
    assert report["verified"] is True


def test_stale_pending_marker_cannot_rollback_newer_current(fake_s3):
    for release_id in ("rel-1", "rel-2"):
        base = f"bucket/zarr/retry_publisher/releases/{release_id}"
        fake_s3.add(f"{base}/attributes.zarr/.zgroup", b"{}")
        release.update_release_metadata(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="retry_publisher",
            release_id=release_id,
            kind="attributes",
            stations=["01013500"],
        )
        fake_s3.add(f"{base}/timeseries.zarr/.zgroup", b"{}")
        release.update_release_metadata(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="retry_publisher",
            release_id=release_id,
            kind="timeseries",
            stations=["01013500"],
        )
    assert json.loads(
        fake_s3.files["bucket/zarr/retry_publisher/current.json"].decode()
    ) == {"release_id": "rel-2"}

    # Simulate a current.json write that succeeded for rel-1, followed by a
    # failed removal of rel-1's pending journal, and then a newer rel-2.
    base1 = "bucket/zarr/retry_publisher/releases/rel-1"
    release.write_json(
        fake_s3,
        f"s3://{base1}/publish.pending.json",
        {"release_id": "rel-1", "previous_current": None},
    )
    ds = _RetryPublisher("s3://bucket/", release="rel-1")
    with pytest.raises(release.ReleaseError, match="immutable"):
        ds.cache_attributes_to_zarr()
    assert json.loads(
        fake_s3.files["bucket/zarr/retry_publisher/current.json"].decode()
    ) == {"release_id": "rel-2"}
    assert f"{base1}/publish.pending.json" not in fake_s3.files


def test_pointer_retry_does_not_promote_tampered_component(
    fake_s3, monkeypatch
):
    base = "bucket/zarr/retry_publisher/releases/rel-A"
    fake_s3.add(f"{base}/attributes.zarr/.zgroup", b"{}")
    release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="retry_publisher",
        release_id="rel-A",
        kind="attributes",
        stations=["01013500"],
    )
    fake_s3.add(f"{base}/timeseries.zarr/.zgroup", b"{}")
    real_write_json = release.write_json
    injected = {"failed": False}

    def _flaky_write_json(fs, uri, payload):
        if uri.endswith("/current.json") and not injected["failed"]:
            injected["failed"] = True
            raise RuntimeError("injected current pointer write failure")
        return real_write_json(fs, uri, payload)

    monkeypatch.setattr(release, "write_json", _flaky_write_json)
    with pytest.raises(RuntimeError, match="injected"):
        release.update_release_metadata(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="retry_publisher",
            release_id="rel-A",
            kind="timeseries",
            stations=["01013500"],
        )
    monkeypatch.setattr(release, "write_json", real_write_json)
    fake_s3.add(f"{base}/timeseries.zarr/tampered-object", b"tampered")

    ds = _RetryPublisher("s3://bucket/", release="rel-A")
    with pytest.raises(release.ReleaseIntegrityError):
        ds.cache_attributes_to_zarr()
    assert "bucket/zarr/retry_publisher/current.json" not in fake_s3.files


def test_recovery_does_not_rollback_concurrent_newer_release(
    fake_s3, monkeypatch
):
    _prepare_failed_pointer_recovery(fake_s3, monkeypatch)
    real_verify = release.verify_release_integrity

    def _verify_while_newer_publishes(fs, **kwargs):
        result = real_verify(fs, **kwargs)
        # Simulate a newer publication advancing current.json while the
        # recovery is verifying rel-2.
        release.write_json(
            fs,
            "s3://bucket/zarr/retry_publisher/current.json",
            {"release_id": "rel-3"},
        )
        return result

    monkeypatch.setattr(
        release, "verify_release_integrity", _verify_while_newer_publishes
    )
    ds = _RetryPublisher("s3://bucket/", release="rel-2")
    with pytest.raises(release.ReleaseError, match="immutable"):
        ds.cache_attributes_to_zarr()
    assert json.loads(
        fake_s3.files["bucket/zarr/retry_publisher/current.json"].decode()
    ) == {"release_id": "rel-3"}
    assert (
        "bucket/zarr/retry_publisher/releases/rel-2/publish.pending.json"
        not in fake_s3.files
    )


def test_transient_journal_read_failure_preserves_recovery(
    fake_s3, monkeypatch
):
    base2 = _prepare_failed_pointer_recovery(fake_s3, monkeypatch)
    real_read_json = release.read_json
    failed = {"once": False}

    def _flaky_read_json(fs, uri):
        if uri.endswith("/publish.pending.json") and not failed["once"]:
            failed["once"] = True
            raise RuntimeError("injected pending journal read failure")
        return real_read_json(fs, uri)

    monkeypatch.setattr(release, "read_json", _flaky_read_json)
    ds = _RetryPublisher("s3://bucket/", release="rel-2")
    with pytest.raises(RuntimeError, match="injected"):
        ds.cache_attributes_to_zarr()
    assert f"{base2}/publish.pending.json" in fake_s3.files
    assert json.loads(
        fake_s3.files["bucket/zarr/retry_publisher/current.json"].decode()
    ) == {"release_id": "rel-1"}

    # Once the transient read failure is gone, a retry can still finalize.
    monkeypatch.setattr(release, "read_json", real_read_json)
    ds.cache_attributes_to_zarr()
    assert json.loads(
        fake_s3.files["bucket/zarr/retry_publisher/current.json"].decode()
    ) == {"release_id": "rel-2"}
    assert f"{base2}/publish.pending.json" not in fake_s3.files


def test_in_memory_pointer_lock_fallback_is_atomic():
    fs = _FakeS3()
    results = []
    barrier = threading.Barrier(2)

    def _worker():
        barrier.wait()
        results.append(
            release._conditional_put_object(
                fs, "bucket", "zarr/demo/current.lock.json", b"{}"
            )
        )

    threads = [threading.Thread(target=_worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == [False, True]


def test_conditional_put_uses_s3_client_for_aws_default_endpoint(monkeypatch):
    fs = s3fs.S3FileSystem(key="key", secret="secret")
    assert fs.endpoint_url is None
    calls = []

    class _Events:
        def register(self, *_args, **_kwargs):
            return None

    class _Meta:
        events = _Events()

    class _Client:
        meta = _Meta()

        def put_object(self, **kwargs):
            calls.append(kwargs)
            return {}

    class _Session:
        def create_client(self, *_args, **_kwargs):
            return _Client()

    monkeypatch.setattr(
        "botocore.session.get_session", lambda: _Session()
    )
    assert release._conditional_put_object(
        fs, "bucket", "zarr/demo/current.lock.json", b"{}"
    )
    assert len(calls) == 1


def test_stale_pointer_lock_message_and_force_unlock(fake_s3):
    ds = CamelsUs("s3://bucket/", release="rel-A")
    paths = release.release_paths("bucket", "", "camels_us", "rel-A")
    lock_key = paths["pointer_lock"].removeprefix("s3://")
    now = datetime.now(timezone.utc)
    stale = {
        "lock_version": 1,
        "dataset": "camels_us",
        "release_id": "rel-A",
        "owner": "dead-host:1:old",
        "token": "old-token",
        "acquired_at": (now - timedelta(hours=2)).isoformat(),
        "expires_at": (now - timedelta(hours=1)).isoformat(),
    }
    fake_s3.add(lock_key, json.dumps(stale).encode("utf-8"))
    with pytest.raises(
        release.ReleaseLockError, match="force_unlock_release"
    ) as exc_info:
        release.PublishLock(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="camels_us",
            release_id="rel-A",
            scope="dataset",
        ).acquire()
    assert "dataset camels_us pointer" in str(exc_info.value)

    ds.force_unlock_release()
    assert not fake_s3.exists(lock_key)
    with release.PublishLock(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="camels_us",
        release_id="rel-A",
        scope="dataset",
    ):
        assert fake_s3.exists(lock_key)

    # Even without a selected/current release, force_unlock_release() must be
    # able to remove a stale dataset pointer lock.
    fake_s3.add(lock_key, json.dumps(stale).encode("utf-8"))
    CamelsUs("s3://bucket/").force_unlock_release()
    assert not fake_s3.exists(lock_key)


def test_complete_manifest_without_checksums_is_not_promoted():
    fs = _FakeS3()
    base = "bucket/zarr/demo/releases/r1"
    fs.add(f"{base}/attributes.zarr/.zgroup", b"{}")
    fs.add(f"{base}/timeseries.zarr/.zgroup", b"{}")
    manifest = release.build_manifest(
        dataset="demo",
        release_id="r1",
        attributes="attributes.zarr",
        timeseries="timeseries.zarr",
    )
    release.write_json(fs, f"s3://{base}/manifest.json", manifest)
    fs.add(f"{base}/publish.pending.json", b'{"release_id": "r1"}')

    with pytest.raises(release.ReleaseIntegrityError, match="checksum"):
        release.update_release_metadata(
            fs,
            bucket="bucket",
            prefix="",
            dataset_id="demo",
            release_id="r1",
            kind="timeseries",
            stations=["a"],
        )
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
