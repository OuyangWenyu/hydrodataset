"""Regression tests for the two-phase release publication protocol."""

from __future__ import annotations

import io
import json
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import s3fs
import xarray as xr
import zarr
from botocore.exceptions import ClientError

from hydrodataset.camels_fr import CamelsFr
from hydrodataset.camels_us import CamelsUs
from hydrodataset.configs import release
from hydrodataset.hydro_dataset import HydroDataset
from hydrodataset.lamah_ce import LamahCe
from tests.release_helpers import (
    add_component,
    build_release,
    record_component,
)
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
    return fs


class _DirectWriter(HydroDataset):
    """Synthetic release-aware reader whose writers touch only Zarr markers."""

    _dataset_id = "direct_writer"
    _use_release_versioning = True

    def __init__(self, uri, *, release=None, read_only=False):
        super().__init__(uri, release=release, read_only=read_only)

    @property
    def _attributes_cache_filename(self):
        return "direct_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        return "direct_timeseries.nc"

    @property
    def default_t_range(self):
        return ["2000-01-01", "2000-01-02"]

    def _write_component(self, kind: str):
        out, _ = self._zarr_path_and_opts(
            self._release_zarr_name(kind), write=True
        )
        fs = self._make_s3fs()
        key = out.removeprefix("s3://")
        fs.add(f"{key}/.zgroup", b'{"zarr_format": 2}')
        fs.add(f"{key}/data", kind.encode("utf-8"))
        self._update_release_metadata(kind, stations=["s1"])

    def cache_attributes_to_zarr(self):
        self._write_component("attributes")

    def cache_timeseries_to_zarr(self):
        self._write_component("timeseries")


class _FailingWriter(_DirectWriter):
    def cache_attributes_to_zarr(self):
        self._zarr_path_and_opts(
            self._release_zarr_name("attributes"), write=True
        )
        raise RuntimeError("writer interrupted after reservation")


class _InterruptWriter(_DirectWriter):
    def cache_attributes_to_zarr(self):
        self._zarr_path_and_opts(
            self._release_zarr_name("attributes"), write=True
        )
        raise KeyboardInterrupt


def _state(fake_s3, dataset_id="direct_writer"):
    return release.read_current_state(fake_s3, "bucket", "", dataset_id)


def _current_json(fake_s3, dataset_id="direct_writer"):
    return json.loads(
        fake_s3.files[f"bucket/zarr/{dataset_id}/current.json"].decode()
    )


def test_components_do_not_promote_until_seal_and_promote(fake_s3):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    ds.cache_attributes_to_zarr()
    assert _state(fake_s3) == (None, 0)
    with pytest.raises(release.ReleaseNotReadyError, match="not sealed"):
        ds.promote_release(expected_revision=0)

    ds.cache_timeseries_to_zarr()
    # Both components are recorded, but the release is not sealed yet.
    assert _state(fake_s3) == (None, 0)
    with pytest.raises(release.ReleaseNotReadyError, match="not sealed"):
        ds.promote_release(expected_revision=0)
    assert "bucket/zarr/direct_writer/current.json" not in fake_s3.files

    sealed = ds.seal_release()
    assert sealed["sealed"] is True
    assert _state(fake_s3) == (None, 0)

    promoted = ds.promote_release(expected_revision=0)
    assert promoted["promoted"] is True
    assert promoted["revision"] == 1
    assert _state(fake_s3) == ("rel-A", 1)
    assert _current_json(fake_s3) == {"release_id": "rel-A", "revision": 1}


def test_rerun_on_sealed_release_does_not_burn_a_failed_marker(fake_s3):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    ds.cache_attributes_to_zarr()
    ds.cache_timeseries_to_zarr()
    ds.seal_release()
    with pytest.raises(release.ReleaseError, match="sealed"):
        ds.cache_attributes_to_zarr()
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/failed.json"
    )
    ds.promote_release(expected_revision=0)
    assert _state(fake_s3) == ("rel-A", 1)


def test_final_release_id_is_single_use_after_interrupted_build(fake_s3):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    ds.cache_attributes_to_zarr()
    assert fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/reserved.json"
    )

    # A second process cannot continue or seal the reserved id.  Its failed
    # attempt must not burn the original owner's build either.
    other = _DirectWriter("s3://bucket/", release="rel-A")
    with pytest.raises(release.ReleaseError, match="reserved|interrupted"):
        other.cache_attributes_to_zarr()
    with pytest.raises(release.ReleaseError, match="reserved|interrupted"):
        other.seal_release()
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/failed.json"
    )

    # The original process may still finish its own in-flight build.
    ds.cache_timeseries_to_zarr()
    ds.seal_release()
    ds.promote_release(expected_revision=0)

    # A fresh final id is the only way to publish again.
    replacement = _DirectWriter("s3://bucket/", release="rel-B")
    replacement.cache_attributes_to_zarr()
    replacement.cache_timeseries_to_zarr()
    replacement.seal_release()
    replacement.promote_release(expected_revision=1)
    assert _state(fake_s3) == ("rel-B", 2)


def test_failed_final_writer_burns_release_id(fake_s3):
    ds = _FailingWriter("s3://bucket/", release="rel-A")
    with pytest.raises(RuntimeError, match="interrupted"):
        ds.cache_attributes_to_zarr()
    failed_key = "bucket/zarr/direct_writer/releases/rel-A/failed.json"
    assert fake_s3.exists(failed_key)
    assert "bucket/zarr/direct_writer/current.json" not in fake_s3.files

    # The same instance and any new instance must pick a new release id.
    with pytest.raises(release.ReleaseError, match="burned"):
        ds.cache_attributes_to_zarr()
    other = _DirectWriter("s3://bucket/", release="rel-A")
    with pytest.raises(release.ReleaseError, match="burned|reserved"):
        other.cache_attributes_to_zarr()
    with pytest.raises(release.ReleaseError, match="burned"):
        release.promote_release(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="direct_writer",
            release_id="rel-A",
            expected_revision=0,
        )

    replacement = _DirectWriter("s3://bucket/", release="rel-B")
    replacement.cache_attributes_to_zarr()
    replacement.cache_timeseries_to_zarr()
    replacement.seal_release()
    replacement.promote_release(expected_revision=0)
    assert _state(fake_s3) == ("rel-B", 1)


def test_keyboard_interrupt_burns_reserved_final_release_id(fake_s3):
    ds = _InterruptWriter("s3://bucket/", release="rel-A")
    with pytest.raises(KeyboardInterrupt):
        ds.cache_attributes_to_zarr()
    assert fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/failed.json"
    )
    assert "bucket/zarr/direct_writer/current.json" not in fake_s3.files

    # Catching the interrupt must not let the same instance reuse its old
    # reservation and rewrite the final component.
    with pytest.raises(release.ReleaseError, match="burned"):
        ds.cache_attributes_to_zarr()
    fresh = _DirectWriter("s3://bucket/", release="rel-A")
    with pytest.raises(release.ReleaseError, match="burned|reserved"):
        fresh.cache_attributes_to_zarr()


def test_staging_resume_keeps_current_and_can_seal_new_release(fake_s3):
    first = _DirectWriter("s3://bucket/", release="rel-A")
    first.cache_attributes_to_zarr()
    first.cache_timeseries_to_zarr()
    first.seal_release()
    first.promote_release(expected_revision=0)
    assert _state(fake_s3) == ("rel-A", 1)

    partial = _DirectWriter("s3://bucket/", release="rel-B")
    with partial.staging_publication("build-1"):
        partial.cache_attributes_to_zarr()
    assert _state(fake_s3) == ("rel-A", 1)
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-B"
    )

    # A different process resumes the same staging build.  Re-entering the
    # attributes writer invalidates only the staging completion record.
    resumed = _DirectWriter("s3://bucket/", release="rel-B")
    with resumed.staging_publication("build-1"):
        resumed.cache_attributes_to_zarr()
        resumed.cache_timeseries_to_zarr()
    assert _state(fake_s3) == ("rel-A", 1)

    sealed = resumed.seal_release("rel-B", staging_id="build-1")
    assert sealed["staging_id"] == "build-1"
    assert _state(fake_s3) == ("rel-A", 1)
    # Build locks live outside release/staging trees and are not copied.
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-B/locks"
    )
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/staging/build-1/locks"
    )

    promoted = resumed.promote_release("rel-B", expected_revision=1)
    assert promoted["revision"] == 2
    assert _state(fake_s3) == ("rel-B", 2)


def test_staging_seal_can_target_new_final_id_after_burn(fake_s3):
    ds = _DirectWriter("s3://bucket/", release="rel-B")
    with ds.staging_publication("build-1"):
        ds.cache_attributes_to_zarr()
        ds.cache_timeseries_to_zarr()

    # Simulate another build that reserved and burned the intended final id.
    release.reserve_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-B",
        build_token="other-build",
    )
    release.mark_release_failed(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-B",
        reason="simulated interruption",
    )
    with pytest.raises(release.ReleaseError, match="burned|interrupted"):
        ds.seal_release("rel-B", staging_id="build-1")

    # The staging tree is intact and can be sealed under a fresh final id.
    rel_c = _DirectWriter("s3://bucket/", release="rel-C")
    sealed = rel_c.seal_release("rel-C", staging_id="build-1")
    assert sealed["release_id"] == "rel-C"
    manifest = release.read_manifest(
        fake_s3, "bucket", "", "direct_writer", "rel-C"
    )
    assert manifest["release_id"] == "rel-C"
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-C/failed.json"
    )
    assert fake_s3.exists(
        "bucket/zarr/direct_writer/staging/build-1/manifest.json"
    )
    assert _state(fake_s3) == (None, 0)

    rel_c.promote_release("rel-C", expected_revision=0)
    assert _state(fake_s3) == ("rel-C", 1)


def test_staging_dependency_read_uses_same_staging_component(
    fake_s3, monkeypatch
):
    ds = _DirectWriter("s3://bucket/", release="rel-B")
    add_component(
        fake_s3,
        dataset_id="direct_writer",
        release_id="rel-B",
        kind="timeseries",
        staging_id="build-1",
    )
    record_component(
        fake_s3,
        dataset_id="direct_writer",
        release_id="rel-B",
        kind="timeseries",
        staging_id="build-1",
    )
    # A legacy flat store exists too; it must not shadow the staging build.
    fake_s3.add(
        "bucket/zarr/direct_timeseries.zarr/.zgroup", b"{}"
    )
    opened = []

    def _open(out, opts):
        opened.append(out)
        if "/staging/build-1/" in out:
            return "staging-timeseries"
        return "legacy-timeseries"

    monkeypatch.setattr(ds, "_open_zarr_pref_consolidated", _open)
    with ds.staging_publication("build-1"):
        ds._publishing_release = True
        try:
            result = ds._load_cloud_zarr_or_generate(
                "direct_timeseries.zarr", "timeseries"
            )
        finally:
            ds._publishing_release = False
    assert result == "staging-timeseries"
    assert opened == [
        "s3://bucket/zarr/direct_writer/staging/build-1/timeseries.zarr"
    ]


def test_staging_dependency_missing_does_not_fall_back_to_legacy(
    fake_s3, monkeypatch
):
    ds = _DirectWriter("s3://bucket/", release="rel-B")
    add_component(
        fake_s3, dataset_id="direct_writer", release_id="rel-B",
        kind="timeseries", staging_id="build-1",
    )
    fake_s3.add("bucket/zarr/direct_timeseries.zarr/.zgroup", b"{}")
    opened = []

    def _open(out, opts):
        opened.append(out)
        if "/staging/build-1/" in out:
            raise zarr.errors.GroupNotFoundError("store", "path")
        return "legacy-timeseries"

    monkeypatch.setattr(ds, "_open_zarr_pref_consolidated", _open)
    with ds.staging_publication("build-1"):
        ds._publishing_release = True
        try:
            with pytest.raises(
                release.ReleaseNotReadyError, match="not available"
            ):
                ds._load_cloud_zarr_or_generate(
                    "direct_timeseries.zarr", "timeseries"
                )
        finally:
            ds._publishing_release = False
    assert opened == []


def test_sealed_release_can_be_promoted_by_another_process(fake_s3):
    builder = _DirectWriter("s3://bucket/", release="rel-A")
    builder.cache_attributes_to_zarr()
    builder.cache_timeseries_to_zarr()
    builder.seal_release()
    assert _state(fake_s3) == (None, 0)

    # No build lock or reservation token is needed to promote a sealed release.
    promoter = _DirectWriter("s3://bucket/", release="rel-A")
    result = promoter.promote_release("rel-A", expected_revision=0)
    assert result["promoted"] is True
    assert _state(fake_s3) == ("rel-A", 1)


def test_optional_stations_component_survives_seal_and_promote(fake_s3):
    build_release(
        fake_s3,
        dataset_id="direct_writer",
        release_id="rel-A",
        stations_component=True,
        promote=True,
        expected_revision=0,
    )
    assert _state(fake_s3) == ("rel-A", 1)
    manifest = release.read_manifest(
        fake_s3, "bucket", "", "direct_writer", "rel-A"
    )
    assert manifest["stations"] == "stations.zarr"
    report = release.verify_release_integrity(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
    )
    assert set(report["components"]) == {
        "attributes",
        "timeseries",
        "stations",
    }


def test_promote_retry_after_lost_current_cache_response(fake_s3, monkeypatch):
    build_release(
        fake_s3,
        dataset_id="direct_writer",
        release_id="rel-A",
        promote=False,
    )
    real_write_json = release.write_json
    injected = {"failed": False}

    def _flaky_write_json(fs, uri, payload):
        if uri.endswith("/current.json") and not injected["failed"]:
            injected["failed"] = True
            raise RuntimeError("injected current cache write failure")
        return real_write_json(fs, uri, payload)

    monkeypatch.setattr(release, "write_json", _flaky_write_json)
    with pytest.raises(RuntimeError, match="injected"):
        release.promote_release(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="direct_writer",
            release_id="rel-A",
            expected_revision=0,
        )
    # The commit is authoritative even though the cache write failed.
    assert _state(fake_s3) == ("rel-A", 1)
    assert "bucket/zarr/direct_writer/current.json" not in fake_s3.files

    monkeypatch.setattr(release, "write_json", real_write_json)
    retried = release.promote_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
        expected_revision=0,
    )
    assert retried["already_current"] is True
    assert retried["revision"] == 1
    assert _current_json(fake_s3) == {"release_id": "rel-A", "revision": 1}
    assert fake_s3.exists(
        "bucket/zarr/direct_writer/commits/00000000000000000001.json"
    )
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/commits/00000000000000000002.json"
    )


def test_promote_retry_after_lost_commit_response(fake_s3, monkeypatch):
    build_release(
        fake_s3,
        dataset_id="direct_writer",
        release_id="rel-A",
        promote=False,
    )
    real_conditional_put = release._conditional_put_object
    lost = {"done": False}

    def _lose_response(fs, bucket, key, data):
        created = real_conditional_put(fs, bucket, key, data)
        if "/commits/" in key and created and not lost["done"]:
            lost["done"] = True
            raise release.ReleaseError("injected lost commit response")
        return created

    monkeypatch.setattr(
        release, "_conditional_put_object", _lose_response
    )
    with pytest.raises(release.ReleaseError, match="lost commit response"):
        release.promote_release(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="direct_writer",
            release_id="rel-A",
            expected_revision=0,
        )
    # The commit was written before the response was lost.
    assert _state(fake_s3) == ("rel-A", 1)
    assert "bucket/zarr/direct_writer/current.json" not in fake_s3.files

    retried = release.promote_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
        expected_revision=0,
    )
    assert retried["already_current"] is True
    assert retried["revision"] == 1
    assert _current_json(fake_s3) == {"release_id": "rel-A", "revision": 1}
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/commits/00000000000000000002.json"
    )


def test_two_promoters_with_same_expected_revision_only_one_succeeds(
    fake_s3, monkeypatch
):
    for release_id in ("rel-A", "rel-B"):
        build_release(
            fake_s3,
            dataset_id="direct_writer",
            release_id=release_id,
            build_token=f"token-{release_id}",
            promote=False,
        )
    real_conditional_put = release._conditional_put_object
    barrier = threading.Barrier(2)

    def _barriered_put(fs, bucket, key, data):
        if "/commits/" in key:
            barrier.wait(timeout=5)
        return real_conditional_put(fs, bucket, key, data)

    monkeypatch.setattr(release, "_conditional_put_object", _barriered_put)
    outcomes = []

    def _promote(release_id):
        try:
            outcomes.append(
                (
                    "ok",
                    release.promote_release(
                        fake_s3,
                        bucket="bucket",
                        prefix="",
                        dataset_id="direct_writer",
                        release_id=release_id,
                        expected_revision=0,
                    ),
                )
            )
        except Exception as exc:
            outcomes.append(("error", exc))

    threads = [
        threading.Thread(target=_promote, args=(release_id,))
        for release_id in ("rel-A", "rel-B")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    successes = [item for item in outcomes if item[0] == "ok"]
    errors = [item for item in outcomes if item[0] == "error"]
    assert len(successes) == 1
    assert len(errors) == 1
    assert isinstance(errors[0][1], release.ReleaseConflictError)
    winner = successes[0][1]["release_id"]
    assert _state(fake_s3) == (winner, 1)
    assert _current_json(fake_s3) == {"release_id": winner, "revision": 1}
    assert fake_s3.exists(
        "bucket/zarr/direct_writer/commits/00000000000000000001.json"
    )
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/commits/00000000000000000002.json"
    )


def test_promote_conflicts_when_pointer_already_advanced(fake_s3):
    for release_id in ("rel-A", "rel-B"):
        build_release(
            fake_s3,
            dataset_id="direct_writer",
            release_id=release_id,
            build_token=f"token-{release_id}",
            promote=False,
        )
    release.promote_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
        expected_revision=0,
    )
    release.promote_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-B",
        expected_revision=1,
    )
    with pytest.raises(release.ReleaseConflictError):
        release.promote_release(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="direct_writer",
            release_id="rel-A",
            expected_revision=1,
        )
    assert _state(fake_s3) == ("rel-B", 2)
    assert _current_json(fake_s3) == {"release_id": "rel-B", "revision": 2}


def test_current_cache_is_advisory_not_authoritative(fake_s3):
    for release_id in ("rel-A", "rel-B"):
        build_release(
            fake_s3,
            dataset_id="direct_writer",
            release_id=release_id,
            build_token=f"token-{release_id}",
            promote=True,
            expected_revision=0 if release_id == "rel-A" else 1,
        )
    assert _state(fake_s3) == ("rel-B", 2)
    # Corrupt/stale the advisory cache; the commit log still wins.
    release.write_json(
        fake_s3,
        "s3://bucket/zarr/direct_writer/current.json",
        {"release_id": "rel-A", "revision": 1},
    )
    assert _state(fake_s3) == ("rel-B", 2)
    assert release.read_current_release(
        fake_s3, "bucket", "", "direct_writer"
    ) == "rel-B"

    build_release(
        fake_s3,
        dataset_id="direct_writer",
        release_id="rel-C",
        build_token="token-C",
        promote=True,
        expected_revision=2,
    )
    assert _state(fake_s3) == ("rel-C", 3)
    assert _current_json(fake_s3) == {"release_id": "rel-C", "revision": 3}


def test_current_cache_converges_after_three_interleaved_promotions(
    fake_s3, monkeypatch
):
    for index, release_id in enumerate(("rel-A", "rel-B", "rel-C")):
        build_release(
            fake_s3,
            dataset_id="direct_writer",
            release_id=release_id,
            build_token=f"token-{release_id}",
            promote=True,
            expected_revision=index,
        )
    assert _state(fake_s3) == ("rel-C", 3)
    assert _current_json(fake_s3) == {"release_id": "rel-C", "revision": 3}

    real_read_state = release.read_current_state
    calls = {"count": 0}

    def _stale_then_current(fs, bucket, prefix, dataset_id):
        calls["count"] += 1
        if calls["count"] == 1:
            # Simulate an earlier promotion observing revision 2 just before
            # revision 3 appears, then writing its corrective cache value late.
            return "rel-B", 2
        return real_read_state(fs, bucket, prefix, dataset_id)

    monkeypatch.setattr(
        release, "read_current_state", _stale_then_current
    )
    release._write_current_cache(
        fake_s3, "bucket", "", "direct_writer", "rel-A", 1
    )
    assert calls["count"] >= 2
    assert _state(fake_s3) == ("rel-C", 3)
    assert _current_json(fake_s3) == {"release_id": "rel-C", "revision": 3}


def test_s3_cache_cas_never_overwrites_newer_revision(monkeypatch):
    cached = {"release_id": "rel-A", "revision": 1}
    etag = '"rev1"'
    registered = {}
    writes = []
    event = "before-sign.s3.PutObject"

    def get_object(**_):
        return {"ETag": etag, "Body": io.BytesIO(json.dumps(cached).encode())}

    def put_object(**_):
        nonlocal cached, etag
        request = SimpleNamespace(headers={})
        registered[event](request)
        writes.append(request.headers)
        cached = {"release_id": "rel-C", "revision": 3}
        etag = '"rev3"'
        raise ClientError(
            {"Error": {"Code": "PreconditionFailed"},
             "ResponseMetadata": {"HTTPStatusCode": 412}},
            "PutObject",
        )

    client = SimpleNamespace(
        get_object=get_object,
        put_object=put_object,
        meta=SimpleNamespace(events=SimpleNamespace(
            register=lambda name, handler: registered.update({name: handler}),
            unregister=lambda name, handler: registered.pop(name),
        )),
    )
    fs = SimpleNamespace(endpoint_url=None)
    monkeypatch.setattr(release, "_uses_s3_client", lambda fs: True)
    monkeypatch.setattr(release, "_make_s3_client", lambda fs: client)
    monkeypatch.setattr(release, "read_current_state", lambda *args: ("rel-C", 3))
    release._write_current_cache(fs, "bucket", "", "direct_writer", "rel-B", 2)
    assert writes == [{"If-Match": '"rev1"'}]
    assert cached == {"release_id": "rel-C", "revision": 3}
    assert registered == {}


def test_oss_promotion_keeps_legacy_cache_and_uses_commit_log(fake_s3, monkeypatch):
    build_release(
        fake_s3, dataset_id="direct_writer", release_id="rel-A",
        build_token="token",
    )
    uri = release.current_pointer_path("bucket", "", "direct_writer")
    release.write_json(fake_s3, uri, {"release_id": "legacy"})
    fake_s3.endpoint_url = "https://oss-cn-beijing.aliyuncs.com"
    real_put = release._conditional_put_object

    def update_as_fake(fs, bucket, key, data):
        with monkeypatch.context() as patch:
            patch.setattr(release, "_uses_s3_client", lambda fs: False)
            return real_put(fs, bucket, key, data)

    monkeypatch.setattr(release, "_uses_s3_client", lambda fs: True)
    monkeypatch.setattr(release, "_conditional_put_object", update_as_fake)
    assert release.promote_release(
        fake_s3, bucket="bucket", prefix="", dataset_id="direct_writer",
        release_id="rel-A", expected_revision=0,
    )["promoted"]
    assert _state(fake_s3) == ("rel-A", 1)
    assert release.read_json(fake_s3, uri) == {"release_id": "legacy"}


def test_reserve_release_and_current_revision_public_api(fake_s3):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    assert ds.current_revision == 0
    reserved = ds.reserve_release()
    assert reserved["release_id"] == "rel-A"
    ds.cache_attributes_to_zarr()
    ds.cache_timeseries_to_zarr()
    ds.seal_release()
    ds.promote_release(expected_revision=ds.current_revision)
    assert ds.current_revision == 1
    assert ds.release_id == "rel-A"


def test_legacy_current_pointer_starts_at_revision_zero(fake_s3):
    release.write_json(
        fake_s3,
        "s3://bucket/zarr/direct_writer/current.json",
        {"release_id": "legacy"},
    )
    assert _state(fake_s3) == ("legacy", 0)
    build_release(
        fake_s3,
        dataset_id="direct_writer",
        release_id="rel-A",
        build_token="token-A",
        promote=True,
        expected_revision=0,
    )
    assert _state(fake_s3) == ("rel-A", 1)
    assert _current_json(fake_s3) == {"release_id": "rel-A", "revision": 1}


def test_unsealed_legacy_release_cannot_be_promoted(fake_s3):
    base = "bucket/zarr/direct_writer/releases/rel-A"
    fake_s3.add(f"{base}/attributes.zarr/.zgroup", b"{}")
    fake_s3.add(f"{base}/timeseries.zarr/.zgroup", b"{}")
    manifest = release.build_manifest(
        dataset="direct_writer",
        release_id="rel-A",
        attributes="attributes.zarr",
        timeseries="timeseries.zarr",
    )
    release.write_json(fake_s3, f"s3://{base}/manifest.json", manifest)
    with pytest.raises(release.ReleaseNotReadyError, match="not sealed"):
        release.promote_release(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="direct_writer",
            release_id="rel-A",
            expected_revision=0,
        )
    assert "bucket/zarr/direct_writer/current.json" not in fake_s3.files
    with pytest.raises(release.ReleaseError, match="reserved|sealed"):
        release.seal_release(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="direct_writer",
            release_id="rel-A",
            build_token="token",
        )


def test_checksumless_manifest_cannot_be_sealed(fake_s3):
    release.reserve_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
        build_token="token",
    )
    base = "bucket/zarr/direct_writer/releases/rel-A"
    fake_s3.add(f"{base}/attributes.zarr/.zgroup", b"{}")
    fake_s3.add(f"{base}/timeseries.zarr/.zgroup", b"{}")
    manifest = release.build_manifest(
        dataset="direct_writer",
        release_id="rel-A",
        attributes="attributes.zarr",
        timeseries="timeseries.zarr",
    )
    release.write_json(fake_s3, f"s3://{base}/manifest.json", manifest)
    with pytest.raises(release.ReleaseIntegrityError, match="checksum"):
        release.seal_release(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="direct_writer",
            release_id="rel-A",
            build_token="token",
        )
    assert fake_s3.exists(f"{base}/failed.json")
    assert not fake_s3.exists(f"{base}/sealed.json")
    assert _state(fake_s3) == (None, 0)


def test_seal_retry_after_lost_sealed_response(fake_s3, monkeypatch):
    release.reserve_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
        build_token="token",
    )
    for kind in ("attributes", "timeseries"):
        add_component(
            fake_s3,
            dataset_id="direct_writer",
            release_id="rel-A",
            kind=kind,
        )
        record_component(
            fake_s3,
            dataset_id="direct_writer",
            release_id="rel-A",
            kind=kind,
            build_token="token",
        )
    real_conditional_put = release._conditional_put_object

    def _lose_seal_response(fs, bucket, key, data):
        created = real_conditional_put(fs, bucket, key, data)
        if key.endswith("/sealed.json") and created:
            raise release.ReleaseError("injected lost seal response")
        return created

    monkeypatch.setattr(
        release, "_conditional_put_object", _lose_seal_response
    )
    result = release.seal_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
        build_token="token",
    )
    assert result["sealed"] is True
    assert result["already_sealed"] is True
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/failed.json"
    )
    monkeypatch.setattr(
        release, "_conditional_put_object", real_conditional_put
    )
    release.promote_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
        expected_revision=0,
    )
    assert _state(fake_s3) == ("rel-A", 1)


def test_verify_release_detects_seal_manifest_mismatch(fake_s3):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    ds.cache_attributes_to_zarr()
    ds.cache_timeseries_to_zarr()
    ds.seal_release()
    manifest = release.read_manifest(
        fake_s3, "bucket", "", "direct_writer", "rel-A"
    )
    manifest["note"] = "changed-after-seal"
    release.write_json(
        fake_s3,
        "s3://bucket/zarr/direct_writer/releases/rel-A/manifest.json",
        manifest,
    )
    with pytest.raises(release.ReleaseIntegrityError, match="Seal marker"):
        ds.verify_release()


def test_tampered_sealed_release_cannot_be_promoted(fake_s3):
    build_release(
        fake_s3,
        dataset_id="direct_writer",
        release_id="rel-A",
        build_token="token-A",
        promote=False,
    )
    fake_s3.add(
        "bucket/zarr/direct_writer/releases/rel-A/timeseries.zarr/tampered",
        b"changed-after-seal",
    )
    with pytest.raises(release.ReleaseIntegrityError):
        release.promote_release(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="direct_writer",
            release_id="rel-A",
            expected_revision=0,
        )
    assert _state(fake_s3) == (None, 0)
    assert "bucket/zarr/direct_writer/current.json" not in fake_s3.files


def test_final_release_build_reserves_before_checksum_metadata(fake_s3, monkeypatch):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    # Replace the writer's final metadata callback with a failure to ensure
    # the reservation already exists before component records are written.
    real_update = ds._update_release_metadata

    def _fail_after_reservation(kind, stations=None, **kwargs):
        assert fake_s3.exists(
            "bucket/zarr/direct_writer/releases/rel-A/reserved.json"
        )
        raise RuntimeError("interrupted during metadata")

    monkeypatch.setattr(ds, "_update_release_metadata", _fail_after_reservation)
    with pytest.raises(RuntimeError, match="interrupted"):
        ds.cache_attributes_to_zarr()
    assert fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/failed.json"
    )
    with pytest.raises(release.ReleaseError, match="burned"):
        ds.cache_attributes_to_zarr()
    assert _state(fake_s3) == (None, 0)


def test_old_lock_holder_cannot_seal_or_mutate_pointer_after_takeover(fake_s3):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    with ds.publish_lock():
        ds.cache_attributes_to_zarr()
        ds.cache_timeseries_to_zarr()
        admin = _DirectWriter("s3://bucket/", release="rel-A")
        admin.force_unlock_release("rel-A")
        assert ds._held_publish_lock is not None
        assert not ds._held_publish_lock.is_held()
        with pytest.raises(release.ReleaseLockError):
            ds.seal_release()
    assert _state(fake_s3) == (None, 0)

    # A new process can acquire the lock, but cannot seal the interrupted
    # final build because the reservation token belongs to the old process.
    other = _DirectWriter("s3://bucket/", release="rel-A")
    with pytest.raises(release.ReleaseError, match="reserved|interrupted"):
        other.seal_release()
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/sealed.json"
    )
    assert "bucket/zarr/direct_writer/current.json" not in fake_s3.files


def test_seal_rechecks_lock_after_verification(fake_s3, monkeypatch):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    ds.cache_attributes_to_zarr()
    ds.cache_timeseries_to_zarr()
    real_verify = release.verify_release_integrity
    admin = release.PublishLock(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
    )
    new_holder = release.PublishLock(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
    )
    lost = {"done": False}

    def _verify_then_revoke(*args, **kwargs):
        result = real_verify(*args, **kwargs)
        if not lost["done"]:
            lost["done"] = True
            admin.force_unlock()
            new_holder.acquire()
        return result

    monkeypatch.setattr(
        release, "verify_release_integrity", _verify_then_revoke
    )
    try:
        with ds.publish_lock():
            with pytest.raises(
                release.ReleaseLockError, match="lost during sealing"
            ):
                ds.seal_release()
    finally:
        new_holder.release()
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/sealed.json"
    )
    assert fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/failed.json"
    )
    assert _state(fake_s3) == (None, 0)
    monkeypatch.setattr(
        release, "verify_release_integrity", real_verify
    )
    with pytest.raises(release.ReleaseError, match="burned"):
        ds.promote_release(expected_revision=0)


def test_seal_post_write_lock_loss_marks_failed(fake_s3, monkeypatch):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    ds.cache_attributes_to_zarr()
    ds.cache_timeseries_to_zarr()
    real_put = release._conditional_put_object
    promoter = _DirectWriter("s3://bucket/", release="rel-A")
    admin = release.PublishLock(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
    )
    new_holder = release.PublishLock(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
    )
    lost = {"done": False}

    def revoke_before_seal_decision(fs, bucket, key, data):
        if (
            not lost["done"]
            and key.endswith(".decision.json")
            and json.loads(data)["outcome"] == "sealed"
        ):
            lost["done"] = True
            admin.force_unlock()
            new_holder.acquire()
            with pytest.raises(release.ReleaseNotReadyError, match="not sealed"):
                promoter.promote_release(expected_revision=0)
        return real_put(fs, bucket, key, data)

    monkeypatch.setattr(
        release, "_conditional_put_object", revoke_before_seal_decision
    )
    try:
        with pytest.raises(
            release.ReleaseLockError, match="lost while writing"
        ):
            ds.seal_release()
    finally:
        new_holder.release()
    assert fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/sealed.json"
    )
    assert fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/failed.json"
    )
    assert _state(fake_s3) == (None, 0)
    monkeypatch.setattr(release, "_conditional_put_object", real_put)
    fresh = _DirectWriter("s3://bucket/", release="rel-A")
    with pytest.raises(release.ReleaseError, match="burned"):
        fresh.seal_release()
    with pytest.raises(release.ReleaseError, match="burned"):
        ds.promote_release(expected_revision=0)


@pytest.mark.parametrize("outer_lock", [False, True])
def test_same_instance_retries_after_lost_seal_decision_response(
    fake_s3, monkeypatch, outer_lock,
):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    ds.cache_attributes_to_zarr()
    ds.cache_timeseries_to_zarr()
    original_put = release._conditional_put_object
    original_read = release.read_json
    lost_decision = None

    def put_then_lose_response(fs, bucket, key, data):
        nonlocal lost_decision
        created = original_put(fs, bucket, key, data)
        if (
            created and key.endswith(".decision.json")
            and json.loads(data)["outcome"] == "sealed"
        ):
            lost_decision = f"s3://{bucket}/{key}"
            raise release.ReleaseError("lost seal decision response")
        return created

    def read_with_outage(fs, uri):
        if uri == lost_decision:
            raise OSError("seal decision read unavailable")
        return original_read(fs, uri)

    with ds.publish_lock() if outer_lock else nullcontext():
        with monkeypatch.context() as outage:
            outage.setattr(release, "_conditional_put_object", put_then_lose_response)
            outage.setattr(release, "read_json", read_with_outage)
            with pytest.raises(OSError, match="seal decision read unavailable"):
                ds.seal_release()
        before_retry = dict(fake_s3.files)
        result = ds.seal_release()
        assert result["sealed"] and result["already_sealed"]
        assert fake_s3.files == before_retry
        assert not fake_s3.exists(
            "bucket/zarr/direct_writer/releases/rel-A/failed.json"
        )
    assert ds.promote_release(expected_revision=0)["promoted"]


def test_seal_decision_wins_against_later_revocation(fake_s3, monkeypatch):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    ds.cache_attributes_to_zarr()
    ds.cache_timeseries_to_zarr()
    other = _DirectWriter("s3://bucket/", release="rel-A")
    real_put = release._conditional_put_object

    def put_then_revoke(fs, bucket, key, data):
        created = real_put(fs, bucket, key, data)
        if (
            created and key.endswith(".decision.json")
            and json.loads(data)["outcome"] == "sealed"
        ):
            other.force_unlock_release("rel-A")
            assert other.promote_release(expected_revision=0)["promoted"]
        return created

    monkeypatch.setattr(release, "_conditional_put_object", put_then_revoke)
    assert ds.seal_release()["sealed"]
    assert _state(fake_s3) == ("rel-A", 1)
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/failed.json"
    )


def test_keyboard_interrupt_during_seal_burns_final_id(
    fake_s3, monkeypatch
):
    ds = _DirectWriter("s3://bucket/", release="rel-A")
    ds.cache_attributes_to_zarr()
    ds.cache_timeseries_to_zarr()

    def _interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        release, "verify_release_integrity", _interrupt
    )
    with pytest.raises(KeyboardInterrupt):
        ds.seal_release()
    with pytest.raises(release.ReleaseError, match="already failed to seal"):
        ds.seal_release()
    assert fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/failed.json"
    )
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/releases/rel-A/sealed.json"
    )
    assert _state(fake_s3) == (None, 0)


def test_force_unlock_release_only_revokes_the_specified_lock(fake_s3):
    rel_a = _DirectWriter("s3://bucket/", release="rel-A")
    rel_b = _DirectWriter("s3://bucket/", release="rel-B")
    staging = _DirectWriter("s3://bucket/", release="rel-S")
    with rel_a.publish_lock() as lock_a, rel_b.publish_lock() as lock_b, staging.publish_lock(
        "rel-S", staging_id="build-1"
    ) as lock_staging:
        admin = _DirectWriter("s3://bucket/", release="rel-A")
        admin.force_unlock_release("rel-A")
        assert not lock_a.is_held()
        assert lock_b.is_held()
        assert lock_staging.is_held()
        assert lock_b.generation == 1
        assert lock_staging.generation == 1
    assert _state(fake_s3) == (None, 0)


def test_force_unlock_staging_only_revokes_the_staging_lock(fake_s3):
    rel = _DirectWriter("s3://bucket/", release="rel-A")
    staging = _DirectWriter("s3://bucket/", release="rel-S")
    with rel.publish_lock() as lock_release, staging.publish_lock(
        "rel-S", staging_id="build-1"
    ) as lock_staging:
        admin = _DirectWriter("s3://bucket/", release="rel-S")
        admin.force_unlock_staging("build-1")
        assert not lock_staging.is_held()
        assert lock_release.is_held()
    assert not fake_s3.exists(
        "bucket/zarr/direct_writer/locks/releases/rel-A/00000000000000000001.revoked.json"
    )


def test_revoked_generation_does_not_affect_new_holder(fake_s3):
    first = release.PublishLock(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
    )
    first.acquire()
    admin = release.PublishLock(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
    )
    admin.force_unlock()
    second = release.PublishLock(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
    )
    second.acquire()
    assert second.generation == 2
    assert second.is_held()
    first.release()
    assert second.is_held()
    admin.force_unlock()
    # The admin revoked generation 2, not the deleted generation 1, and
    # generation 1's release path did not touch the new holder.
    assert not second.is_held()


def test_lock_create_lost_response_recovers_own_token(fake_s3, monkeypatch):
    lock = release.PublishLock(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="direct_writer",
        release_id="rel-A",
    )
    real_conditional_put = release._conditional_put_object
    lost = {"done": False}

    def _lose_lock_response(fs, bucket, key, data):
        created = real_conditional_put(fs, bucket, key, data)
        if "/locks/" in key and created and not lost["done"]:
            lost["done"] = True
            raise release.ReleaseError("injected lost lock response")
        return created

    monkeypatch.setattr(
        release, "_conditional_put_object", _lose_lock_response
    )
    with pytest.raises(release.ReleaseError, match="lost lock response"):
        lock.acquire()
    assert lock.generation is None
    monkeypatch.setattr(
        release, "_conditional_put_object", real_conditional_put
    )
    lock.acquire()
    assert lock.generation == 1
    assert lock.is_held()
    lock.release()


def test_read_only_cannot_seal_or_promote(fake_s3):
    build_release(
        fake_s3,
        dataset_id="direct_writer",
        release_id="rel-A",
        promote=False,
    )
    reader = _DirectWriter(
        "s3://bucket/", release="rel-A", read_only=True
    )
    with pytest.raises(PermissionError, match="read-only"):
        reader.seal_release()
    with pytest.raises(PermissionError, match="read-only"):
        reader.promote_release(expected_revision=0)


def test_in_memory_conditional_create_is_atomic():
    fs = _FakeS3()
    results = []
    barrier = threading.Barrier(2)

    def _worker():
        barrier.wait()
        results.append(
            release._conditional_put_object(
                fs, "bucket", "zarr/demo/locks/releases/rel-A/00000000000000000001.json", b"{}"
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

    monkeypatch.setattr("botocore.session.get_session", lambda: _Session())
    assert release._conditional_put_object(
        fs, "bucket", "zarr/demo/locks/releases/rel-A/00000000000000000001.json", b"{}"
    )
    assert len(calls) == 1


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
    monkeypatch.setattr(ds, "cache_stations_to_zarr", _fake_cache_stations)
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
