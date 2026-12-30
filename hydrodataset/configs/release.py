"""Release-version helpers for published cloud Zarr stores.

The published layout for release-aware datasets is::

    s3://<bucket>/zarr/<dataset>/
    ├── current.json                 # advisory cache of the latest commit
    ├── commits/
    │   └── 00000000000000000001.json
    ├── staging/
    │   └── <staging_id>/             # resumable build area
    └── releases/
        └── <release_id>/
            ├── reserved.json         # create-only, written before the first byte
            ├── sealed.json           # finalized by the build lease decision
            ├── manifest.json
            ├── basins.json
            ├── attributes.zarr
            └── timeseries.zarr

Publication is split into two independent operations:

``build``
    Component writers write to a staging directory (resumable) or directly to
    a final release directory.  A final release id is reserved atomically
    before its first write; an interrupted final build burns that id.  The
    build finishes with :func:`seal_release`, which verifies the complete
    release and writes the completion marker last.

``promote``
    :func:`promote_release` is the only writer of ``current.json``.  It
    verifies the sealed release and appends an immutable commit object with a
    create-only conditional PUT.  The commit sequence is the authoritative
    pointer; ``current.json`` is only a cache.  There is no dataset pointer
    lock: a stale process can never overwrite a newer commit because it can
    only try to create the next revision, which already exists.

``release_id`` is an immutable, human-readable identifier chosen by the
publisher (for example ``2026.12.0``).  Software versions are recorded in
``manifest.json`` rather than baked into the directory name, because a new
hydrodataset or aqua-fetch release does not necessarily change every dataset.
"""

from __future__ import annotations

import json
import hashlib
import os
import re
import socket
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from hydrodataset.exceptions import DatasetNotReadyError, HydroDatasetError


ZARR_SCHEMA_VERSION = 2
_RELEASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_IN_MEMORY_CONDITIONAL_PUT_LOCK = threading.Lock()
_COMMIT_FILE_RE = re.compile(r"^(\d{20})\.json$")
_LOCK_LEASE_RE = re.compile(r"^(\d{20})\.json$")
_LOCK_MARKER_RE = re.compile(r"^(\d{20})\.(released|revoked|decision)\.json$")

# Upstream dataset releases as published by the source projects.  Unknown
# datasets are recorded as None rather than guessed.
UPSTREAM_VERSIONS: Dict[str, Optional[str]] = {
    "bull": "v2",
    "camels_aus": "v2",
    "camels_br": "1.2",
    "camels_ch": "0.9",
    "camels_cl": "2022",
    "camels_col": "2026",
    "camels_de": "1.1",
    "camels_dk": "v6.0",
    "camels_fi": "1.2.0",
    "camels_fr": "3.2",
    "camels_gb": "v2",
    "camels_ind": "2.2",
    "camels_lux": "2.1",
    "camels_nz": "release 5",
    "camels_pe": "v1.0.1",
    "camels_se": "1",
    "camels_sk": "1",
    "camelsh": "6+3+2",
    "camelsh_kr": "1",
    "caravan_dk": "v7",
    "estreams": "1.3",
    "grdc_caravan": "0.6",
    "hysets": "2023",
    "lamah_ce": "1.0",
    "lamah_ice": "1.5",
    "simbi": None,
}


class ReleaseError(HydroDatasetError, ValueError):
    """Base class for cloud release errors."""


class ReleaseNotFoundError(ReleaseError, DatasetNotReadyError):
    """The requested/current release is not present or not selected."""


class ReleaseNotReadyError(ReleaseError, DatasetNotReadyError):
    """A selected release exists in metadata but its Zarr store is missing."""


class ReleaseIntegrityError(ReleaseError):
    """A release's manifest, sidecar, or Zarr object checksum is inconsistent."""


class ReleaseConflictError(ReleaseError):
    """The current pointer was advanced by another publication."""


class ReleaseLockError(ReleaseError):
    """A distributed publish lock could not be acquired or released."""


def validate_release_id(release_id: str) -> str:
    """Validate a release identifier suitable for a directory name."""
    if not isinstance(release_id, str) or not release_id:
        raise ReleaseError("release_id must be a non-empty string")
    if not _RELEASE_ID_RE.match(release_id) or ".." in release_id:
        raise ReleaseError(
            "release_id may contain only letters, digits, '.', '_' and '-', "
            "and must start with a letter or digit"
        )
    return release_id


def default_release_id() -> str:
    """Return the release id used for a new publication when none is set.

    Publishers may set ``HYDRODATASET_RELEASE_ID`` explicitly.  Otherwise the
    first release of the current UTC month is used (for example ``2026.12.0``);
    subsequent releases should pass an explicit incremented id.
    """
    configured = os.environ.get("HYDRODATASET_RELEASE_ID")
    if configured:
        return validate_release_id(configured)
    return datetime.now(timezone.utc).strftime("%Y.%m.0")


def _clean_prefix(prefix: Optional[str]) -> str:
    return str(prefix or "").strip("/")


def dataset_root(bucket: str, prefix: Optional[str], dataset_id: str) -> str:
    """Return the S3 root of one dataset's published releases."""
    if not bucket:
        raise ReleaseError("S3 bucket is required for cloud releases")
    prefix = _clean_prefix(prefix)
    parts = [bucket]
    if prefix:
        parts.append(prefix)
    parts.extend(["zarr", dataset_id])
    return "s3://" + "/".join(parts)


def dataset_paths(
    bucket: str, prefix: Optional[str], dataset_id: str
) -> Dict[str, str]:
    """Return the dataset-level pointer, commit log and build roots."""
    root = dataset_root(bucket, prefix, dataset_id)
    return {
        "dataset_root": root,
        "current": f"{root}/current.json",
        "commits": f"{root}/commits",
        "releases_root": f"{root}/releases",
        "staging_root": f"{root}/staging",
        "locks_root": f"{root}/locks",
    }


def current_pointer_path(
    bucket: str, prefix: Optional[str], dataset_id: str
) -> str:
    return dataset_paths(bucket, prefix, dataset_id)["current"]


def commit_path(
    bucket: str, prefix: Optional[str], dataset_id: str, revision: int
) -> str:
    """Return the immutable commit object for a pointer revision."""
    revision = int(revision)
    if revision < 1:
        raise ReleaseError(f"commit revision must be positive, got {revision}")
    return f"{dataset_paths(bucket, prefix, dataset_id)['commits']}/{revision:020d}.json"


def release_paths(
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: Optional[str],
    *,
    staging_id: Optional[str] = None,
) -> Dict[str, str]:
    """Return all paths belonging to one release or staging build."""
    dataset = dataset_paths(bucket, prefix, dataset_id)
    root = dataset["dataset_root"]
    if staging_id is not None:
        staging_id = validate_release_id(staging_id)
        if release_id is not None:
            release_id = validate_release_id(release_id)
        base = f"{dataset['staging_root']}/{staging_id}"
    else:
        if release_id is None:
            raise ReleaseError("release_id is required for a release path")
        release_id = validate_release_id(release_id)
        base = f"{dataset['releases_root']}/{release_id}"
    return {
        "dataset_root": root,
        "current": dataset["current"],
        "commits": dataset["commits"],
        "releases_root": dataset["releases_root"],
        "staging_root": dataset["staging_root"],
        "locks_root": dataset["locks_root"],
        "release_root": base,
        "reserved": f"{base}/reserved.json",
        "sealed": f"{base}/sealed.json",
        "failed": f"{base}/failed.json",
        "manifest": f"{base}/manifest.json",
        "basin_index": f"{base}/basins.json",
        "attributes": f"{base}/attributes.zarr",
        "timeseries": f"{base}/timeseries.zarr",
        # Optional auxiliary component (currently LamaH-CE stream topology).
        "stations": f"{base}/stations.zarr",
        "checksums": {
            "attributes": f"{base}/checksums.attributes.json",
            "timeseries": f"{base}/checksums.timeseries.json",
            "stations": f"{base}/checksums.stations.json",
        },
        # Generation-based build lock objects; see PublishLock.  Locks live
        # outside the build tree so a lock never makes a fresh release root
        # look like an existing/unreserved release.
        "locks": (
            f"{dataset['locks_root']}/staging/{staging_id}"
            if staging_id is not None
            else f"{dataset['locks_root']}/releases/{release_id}"
        ),
    }


def read_json(fs, uri: str) -> Optional[Any]:
    """Read a JSON object from an S3 URI, returning ``None`` if absent."""
    path = uri.removeprefix("s3://")
    if not fs.exists(path):
        return None
    with fs.open(path, "rb") as fh:
        raw = fh.read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw)


def _read_bytes(fs, uri: str) -> bytes:
    """Read raw object bytes from an S3 URI."""
    with fs.open(uri.removeprefix("s3://"), "rb") as fh:
        raw = fh.read()
    return raw if isinstance(raw, bytes) else raw.encode("utf-8")


def _list_objects(fs, uri: str) -> list[str]:
    """List all object keys below an S3 URI, sorted for determinism."""
    prefix = str(uri).removeprefix("s3://").rstrip("/")
    if hasattr(fs, "invalidate_cache"):
        fs.invalidate_cache(prefix)
    if hasattr(fs, "find"):
        paths = fs.find(prefix, detail=False)
    elif hasattr(fs, "ls"):
        paths = fs.ls(prefix, detail=False)
    else:
        # Minimal fake filesystems in tests may only implement exists/open.
        return []
    if isinstance(paths, dict):
        paths = list(paths)
    return sorted(str(path) for path in paths)


def _object_key(path: str, bucket: str) -> str:
    """Return an S3 object key relative to the bucket."""
    key = str(path).removeprefix("s3://")
    prefix = f"{bucket}/"
    return key[len(prefix):] if key.startswith(prefix) else key


def write_json(fs, uri: str, payload: Any) -> None:
    """Write a UTF-8 JSON object to an S3 URI."""
    path = uri.removeprefix("s3://")
    with fs.open(path, "wb") as fh:
        fh.write(_json_bytes(payload))


def _json_bytes(payload: Any) -> bytes:
    """Serialize JSON deterministically so checksums match published bytes."""
    return json.dumps(
        payload, ensure_ascii=False, indent=2, sort_keys=True
    ).encode("utf-8")


def read_current_state(
    fs, bucket: str, prefix: Optional[str], dataset_id: str
) -> tuple[Optional[str], int]:
    """Return ``(release_id, revision)`` from the authoritative commit log.

    The highest-numbered commit is authoritative.  ``current.json`` is only a
    cache used when no commit exists, which keeps legacy repositories readable
    (their revision is ``0``).  Listing/reading errors propagate rather than
    silently falling back to a possibly stale cache.
    """
    dataset = dataset_paths(bucket, prefix, dataset_id)
    commits_prefix = dataset["commits"].removeprefix("s3://").rstrip("/")
    revisions = []
    for path in _list_objects(fs, dataset["commits"]):
        relative = path[len(commits_prefix):].lstrip("/")
        match = _COMMIT_FILE_RE.match(relative)
        if match:
            revisions.append(int(match.group(1)))
    if revisions:
        revision = max(revisions)
        commit = read_json(
            fs, commit_path(bucket, prefix, dataset_id, revision)
        )
        if not isinstance(commit, dict):
            raise ReleaseIntegrityError(
                f"Commit object for revision {revision} is missing or "
                "malformed"
            )
        if commit.get("revision") != revision:
            raise ReleaseIntegrityError(
                f"Commit revision mismatch: file={revision}, "
                f"payload={commit.get('revision')!r}"
            )
        if "release_id" not in commit:
            raise ReleaseIntegrityError(
                f"Commit object for revision {revision} has no release_id"
            )
        return validate_release_id(commit["release_id"]), revision

    pointer = read_json(fs, dataset["current"])
    if pointer is None:
        return None, 0
    if not isinstance(pointer, dict) or "release_id" not in pointer:
        raise ReleaseError(
            f"Malformed current pointer at {dataset['current']}"
        )
    revision = pointer.get("revision", 0)
    if (
        isinstance(revision, bool)
        or not isinstance(revision, int)
        or revision < 0
    ):
        raise ReleaseError(
            f"Malformed current pointer revision at {dataset['current']}"
        )
    if revision > 0:
        raise ReleaseIntegrityError(
            f"current.json records revision {revision}, but the commit log "
            "is missing or empty"
        )
    return validate_release_id(pointer["release_id"]), 0


def read_current_release(
    fs, bucket: str, prefix: Optional[str], dataset_id: str
) -> Optional[str]:
    """Return the authoritative current release id, if present."""
    release_id, _revision = read_current_state(fs, bucket, prefix, dataset_id)
    return release_id


def invalidate_release_component(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    kind: str,
    staging_id: str,
) -> Optional[Dict[str, Any]]:
    """Drop a staging component's completed marker before it is rewritten.

    Staging builds are resumable and may overwrite a previously recorded
    component.  Final releases are write-once, so in-place invalidation is
    deliberately limited to staging.
    """
    if staging_id is None:
        raise ReleaseError(
            "Final release components are immutable; resume in a staging "
            "build instead"
        )
    if kind not in ("attributes", "timeseries", "stations"):
        raise ReleaseError(f"unknown release component: {kind!r}")
    paths = release_paths(
        bucket, prefix, dataset_id, release_id, staging_id=staging_id
    )
    manifest = read_json(fs, paths["manifest"])
    if not isinstance(manifest, dict) or not manifest.get(kind):
        return None
    updated = dict(manifest)
    updated[kind] = None
    checksum = updated.get("checksum")
    if isinstance(checksum, dict):
        checksum = dict(checksum)
        components = dict(checksum.get("components") or {})
        components.pop(kind, None)
        if components:
            checksum["components"] = components
        else:
            checksum.pop("components", None)
            checksum.pop("algorithm", None)
            checksum.pop("basins", None)
        updated["checksum"] = checksum or None
    for catalog_name in ("variables", "time_axis"):
        catalog = dict(updated.get(catalog_name) or {})
        catalog.pop(kind, None)
        updated[catalog_name] = catalog
    if not (updated.get("attributes") or updated.get("timeseries")):
        # With neither station-bearing component recorded, the old basins
        # index is stale and may disagree with a resumed rewrite.
        basin_key = paths["basin_index"].removeprefix("s3://")
        if fs.exists(basin_key):
            fs.rm(basin_key)
        updated["basin_index"] = None
        updated["basin_count"] = None
        checksum = updated.get("checksum")
        if isinstance(checksum, dict):
            checksum = dict(checksum)
            checksum.pop("basins", None)
            updated["checksum"] = checksum or None
    write_json(fs, paths["manifest"], updated)
    return updated


def reserve_release(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    build_token: str,
    staging_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically reserve a final release id before its first write.

    The reservation is permanent: a final release id is single-use.  If the
    build is interrupted after this point, the id stays occupied and cannot be
    rewritten or sealed by another process.  Resumable builds should use a
    staging id and reserve the final id only when sealing.
    """
    release_id = validate_release_id(release_id)
    if not build_token:
        raise ReleaseError("build_token is required to reserve a release id")
    paths = release_paths(bucket, prefix, dataset_id, release_id)
    sealed_key = paths["sealed"].removeprefix("s3://")
    failed_key = paths["failed"].removeprefix("s3://")
    if fs.exists(sealed_key):
        raise ReleaseError(
            f"release {release_id} is already sealed and immutable; "
            "publish a new release id"
        )
    if fs.exists(failed_key):
        failed = read_json(fs, paths["failed"])
        detail = (
            f": {failed.get('reason')}"
            if isinstance(failed, dict) and failed.get("reason")
            else ""
        )
        raise ReleaseError(
            f"release {release_id} was burned by an interrupted build"
            f"{detail}; publish a new release id"
        )
    existing = read_json(fs, paths["reserved"])
    if existing is not None:
        if not isinstance(existing, dict):
            raise ReleaseError(
                f"Release reservation {paths['reserved']} is malformed"
            )
        if existing.get("build_token") == build_token:
            return existing
        raise ReleaseError(
            f"release {release_id} is already reserved by another or an "
            "interrupted build; publish a new release id or use a staging "
            "build"
        )
    if fs.exists(paths["release_root"].removeprefix("s3://")):
        raise ReleaseError(
            f"release {release_id} already exists and was not reserved by "
            "this build; publish a new release id"
        )
    payload = {
        "reservation_version": 1,
        "dataset": dataset_id,
        "release_id": release_id,
        "build_token": build_token,
        "staging_id": staging_id,
        "reserved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if _conditional_put_object(
        fs, bucket, _object_key(paths["reserved"], bucket), _json_bytes(payload)
    ):
        return payload
    # Another process may have reserved the same id between our read and PUT.
    existing = read_json(fs, paths["reserved"])
    if isinstance(existing, dict) and existing.get("build_token") == build_token:
        return existing
    raise ReleaseError(
        f"release {release_id} was reserved concurrently by another build; "
        "publish a new release id"
    )


def mark_release_failed(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    reason: str = "",
) -> Optional[Dict[str, Any]]:
    """Permanently mark a reserved final release id as burned."""
    paths = release_paths(bucket, prefix, dataset_id, release_id)
    existing = read_json(fs, paths["failed"])
    if existing is not None:
        return existing
    payload = {
        "failure_version": 1,
        "dataset": dataset_id,
        "release_id": release_id,
        "reason": str(reason)[:500],
        "failed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _conditional_put_object(
        fs,
        bucket,
        _object_key(paths["failed"], bucket),
        _json_bytes(payload),
    )
    return payload


def _manifest_sha256(fs, paths: Dict[str, str]) -> str:
    return "sha256:" + hashlib.sha256(
        _read_bytes(fs, paths["manifest"])
    ).hexdigest()


def _read_lock_directory(
    fs, lock_uri: str
) -> tuple[Dict[int, str], Dict[str, set[int]]]:
    """Return lease objects and release/revoke markers for one lock prefix."""
    leases: Dict[int, str] = {}
    markers: Dict[str, set[int]] = {"released": set(), "revoked": set()}
    for path in _list_objects(fs, lock_uri):
        name = path.rsplit("/", 1)[-1]
        lease_match = _LOCK_LEASE_RE.match(name)
        if lease_match:
            leases[int(lease_match.group(1))] = path
            continue
        marker_match = _LOCK_MARKER_RE.match(name)
        if marker_match:
            kind = marker_match.group(2)
            markers["released" if kind == "decision" else kind].add(
                int(marker_match.group(1))
            )
    return leases, markers


def _lock_expiry(payload: Dict[str, Any]) -> Optional[datetime]:
    raw = payload.get("expires_at")
    if not isinstance(raw, str):
        return None
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except Exception:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def lock_generation_is_held(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: Optional[str] = None,
    staging_id: Optional[str] = None,
    generation: int,
    token: str,
) -> bool:
    """Whether one exact lock generation is still the active lease."""
    paths = release_paths(
        bucket, prefix, dataset_id, release_id, staging_id=staging_id
    )
    leases, markers = _read_lock_directory(fs, paths["locks"])
    if not leases or max(leases) != generation:
        return False
    if (
        generation in markers["released"]
        or generation in markers["revoked"]
    ):
        return False
    try:
        payload = read_json(fs, f"s3://{leases[generation]}")
    except Exception:
        return False
    if not isinstance(payload, dict) or payload.get("token") != token:
        return False
    expires = _lock_expiry(payload)
    return expires is not None and expires > datetime.now(timezone.utc)


def _lock_decision_uri(lock_uri: str, generation: int) -> str:
    return f"{lock_uri}/{generation:020d}.decision.json"


def _seal_lock_decision(marker: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "outcome": "sealed",
        "release_id": marker["release_id"],
        "manifest_sha256": marker["manifest_sha256"],
        "token": marker["lock_token"],
    }


def _commit_seal(fs, bucket, lock_uri, marker) -> None:
    """Make the prepared seal visible by winning the lease decision."""
    uri = _lock_decision_uri(lock_uri, marker["lock_generation"])
    decision = _seal_lock_decision(marker)
    try:
        if _conditional_put_object(
            fs, bucket, _object_key(uri, bucket), _json_bytes(decision)
        ):
            return
    except Exception:
        if read_json(fs, uri) != decision:
            raise
        return
    if read_json(fs, uri) != decision:
        raise ReleaseLockError(
            f"Build lock for release {marker['release_id']} was lost while "
            "writing the completion marker"
        )


def _write_sealed_marker(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    lock_generation: int,
    lock_token: str,
    staging_id: Optional[str] = None,
) -> tuple[Dict[str, Any], bool]:
    paths = release_paths(bucket, prefix, dataset_id, release_id)
    manifest_sha256 = _manifest_sha256(fs, paths)
    existing = read_json(fs, paths["sealed"])
    if existing is not None:
        if (
            isinstance(existing, dict)
            and existing.get("manifest_sha256") == manifest_sha256
        ):
            return existing, False
        raise ReleaseIntegrityError(
            f"Seal marker for release {release_id} does not match the "
            "current manifest"
        )
    payload = {
        "seal_version": 2,
        "dataset": dataset_id,
        "release_id": release_id,
        "manifest_sha256": manifest_sha256,
        "sealed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lock_generation": lock_generation,
        "lock_token": lock_token,
        "staging_id": staging_id,
    }
    try:
        if _conditional_put_object(
            fs, bucket, _object_key(paths["sealed"], bucket), _json_bytes(payload)
        ):
            return payload, True
    except Exception:
        if read_json(fs, paths["sealed"]) != payload:
            raise
        return payload, False
    existing = read_json(fs, paths["sealed"])
    if (
        isinstance(existing, dict)
        and existing.get("manifest_sha256") == manifest_sha256
    ):
        return existing, False
    raise ReleaseIntegrityError(
        f"Seal marker for release {release_id} was written concurrently with "
        "a different manifest"
    )


def read_sealed_marker(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
) -> Optional[Dict[str, Any]]:
    """Read and validate a release completion marker, if present."""
    paths = release_paths(bucket, prefix, dataset_id, release_id)
    payload = read_json(fs, paths["sealed"])
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ReleaseIntegrityError(
            f"Seal marker for release {release_id} is malformed"
        )
    if payload.get("dataset") != dataset_id:
        raise ReleaseIntegrityError(
            f"Seal marker dataset mismatch for release {release_id}"
        )
    if payload.get("release_id") != release_id:
        raise ReleaseIntegrityError(
            f"Seal marker release_id mismatch: {payload.get('release_id')!r}"
        )
    if payload.get("seal_version") == 2:
        generation = payload.get("lock_generation")
        if not isinstance(generation, int) or not payload.get("lock_token"):
            raise ReleaseIntegrityError(f"Invalid seal lease for release {release_id}")
        lock_uri = release_paths(
            bucket, prefix, dataset_id, release_id,
            staging_id=payload.get("staging_id"),
        )["locks"]
        decision = read_json(fs, _lock_decision_uri(lock_uri, generation))
        if decision != _seal_lock_decision(payload):
            return None
    if not fs.exists(paths["manifest"].removeprefix("s3://")):
        raise ReleaseIntegrityError(
            f"Release {release_id} has a seal marker but no manifest"
        )
    expected = _manifest_sha256(fs, paths)
    if payload.get("manifest_sha256") != expected:
        raise ReleaseIntegrityError(
            f"Seal marker for release {release_id} does not match its "
            "manifest; the release was modified after sealing"
        )
    return payload


def seal_release(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    build_token: Optional[str] = None,
    staging_id: Optional[str] = None,
    lock_generation: Optional[int] = None,
    lock_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify a complete build and write its completion marker last.

    With ``staging_id`` the verified staging tree is copied into a freshly
    reserved final release directory (server-side on object stores), verified
    again, then sealed.  A failed final seal burns that final id; the staging
    tree remains intact for a new final id.
    """
    release_id = validate_release_id(release_id)
    if lock_generation is None:
        with PublishLock(
            fs, bucket=bucket, prefix=prefix, dataset_id=dataset_id,
            release_id=release_id, staging_id=staging_id,
        ) as lock:
            return seal_release(
                fs, bucket=bucket, prefix=prefix, dataset_id=dataset_id,
                release_id=release_id, build_token=build_token,
                staging_id=staging_id, lock_generation=lock.generation,
                lock_token=lock.token,
            )
    if not lock_token:
        raise ReleaseLockError("Sealing requires the build lease token")
    decision_started = False

    def _lock_ok() -> bool:
        try:
            return lock_generation_is_held(
                fs,
                bucket=bucket,
                prefix=prefix,
                dataset_id=dataset_id,
                release_id=release_id,
                staging_id=staging_id,
                generation=lock_generation,
                token=lock_token,
            )
        except Exception:
            return False

    def _finish_seal(marker):
        nonlocal decision_started
        if (
            marker.get("lock_generation") != lock_generation
            or marker.get("lock_token") != lock_token
            or marker.get("staging_id") != staging_id
            or not _lock_ok()
        ):
            raise ReleaseLockError(
                f"Build lock for release {release_id} was lost while writing "
                "the completion marker"
            )
        lock_uri = release_paths(
            bucket, prefix, dataset_id, release_id, staging_id=staging_id
        )["locks"]
        decision_started = True
        _commit_seal(fs, bucket, lock_uri, marker)

    final_paths = release_paths(bucket, prefix, dataset_id, release_id)
    existing_sealed = read_json(fs, final_paths["sealed"])
    if existing_sealed is not None:
        if fs.exists(final_paths["failed"].removeprefix("s3://")):
            raise ReleaseError(
                f"release {release_id} was burned by an interrupted build; "
                "publish a new release id"
            )
        marker = read_sealed_marker(
            fs,
            bucket=bucket,
            prefix=prefix,
            dataset_id=dataset_id,
            release_id=release_id,
        )
        if marker is None:
            raise ReleaseError(
                f"release {release_id} has an unfinished seal; publish a new release id"
            )
        return {
            "release_id": release_id,
            "sealed": True,
            "already_sealed": True,
            "manifest_sha256": marker["manifest_sha256"],
        }

    if staging_id is None:
        reserved = read_json(fs, final_paths["reserved"])
        if not isinstance(reserved, dict):
            raise ReleaseError(
                f"release {release_id} must be reserved before sealing"
            )
        if (
            not build_token
            or reserved.get("build_token") != build_token
        ):
            raise ReleaseError(
                f"release {release_id} is reserved by another or an "
                "interrupted build; publish a new release id"
            )
        if fs.exists(final_paths["failed"].removeprefix("s3://")):
            raise ReleaseError(
                f"release {release_id} was burned by an interrupted build; "
                "publish a new release id"
            )
        try:
            verify_release_integrity(
                fs,
                bucket=bucket,
                prefix=prefix,
                dataset_id=dataset_id,
                release_id=release_id,
            )
            if not _lock_ok():
                raise ReleaseLockError(
                    f"Build lock for release {release_id} was lost during "
                    "sealing; refusing to write the completion marker"
                )
            payload, created = _write_sealed_marker(
                fs,
                bucket=bucket,
                prefix=prefix,
                dataset_id=dataset_id,
                release_id=release_id,
                lock_generation=lock_generation,
                lock_token=lock_token,
            )
            _finish_seal(payload)
        except BaseException as exc:
            # The sealed object may have been written even though the client
            # lost the response.  A valid marker means the release is sealed.
            marker = None
            if isinstance(exc, Exception):
                try:
                    marker = read_sealed_marker(
                        fs,
                        bucket=bucket,
                        prefix=prefix,
                        dataset_id=dataset_id,
                        release_id=release_id,
                    )
                except Exception:
                    marker = None
            if marker is not None:
                return {
                    "release_id": release_id,
                    "sealed": True,
                    "already_sealed": True,
                    "manifest_sha256": marker["manifest_sha256"],
                }
            if decision_started and not isinstance(exc, ReleaseLockError):
                # A lost response can leave the decision committed. Never
                # publish a conflicting failure marker for an unknown outcome.
                raise
            try:
                mark_release_failed(
                    fs,
                    bucket=bucket,
                    prefix=prefix,
                    dataset_id=dataset_id,
                    release_id=release_id,
                    reason=f"seal failed: {type(exc).__name__}: {exc}",
                )
            except Exception:
                pass
            raise
        return {
            "release_id": release_id,
            "sealed": True,
            "already_sealed": not created,
            "manifest_sha256": payload["manifest_sha256"],
        }

    staging_id = validate_release_id(staging_id)
    try:
        staging_manifest = read_manifest(
            fs,
            bucket,
            prefix,
            dataset_id,
            release_id,
            staging_id=staging_id,
        )
        if not isinstance(staging_manifest, dict):
            raise ReleaseIntegrityError(
                f"Staging build {staging_id!r} has no manifest"
            )
        staging_release_id = validate_release_id(
            staging_manifest.get("release_id", "")
        )
        # Verify the staging tree as built.  The final id may differ when a
        # previously reserved final id was burned; the copied manifest is
        # rewritten to the new final id before the final verification.
        verify_release_integrity(
            fs,
            bucket=bucket,
            prefix=prefix,
            dataset_id=dataset_id,
            release_id=staging_release_id,
            staging_id=staging_id,
        )
    except Exception:
        # Staging remains resumable; no final id was consumed.
        raise

    if not _lock_ok():
        raise ReleaseLockError(
            f"Staging build lock for {staging_id!r} was lost before the "
            "final release id was reserved"
        )
    if not build_token:
        build_token = uuid.uuid4().hex
    reserve_release(
        fs,
        bucket=bucket,
        prefix=prefix,
        dataset_id=dataset_id,
        release_id=release_id,
        build_token=build_token,
        staging_id=staging_id,
    )
    staging_paths = release_paths(
        bucket, prefix, dataset_id, release_id, staging_id=staging_id
    )
    try:
        _copy_prefix(
            fs,
            bucket,
            staging_paths["release_root"],
            final_paths["release_root"],
            exclude_prefixes=("locks/",),
            exclude_names=("reserved.json", "sealed.json", "failed.json"),
        )
        manifest = read_json(fs, final_paths["manifest"])
        if not isinstance(manifest, dict):
            raise ReleaseIntegrityError(
                f"Staging build for release {release_id} has no manifest"
            )
        if manifest.get("release_id") != release_id:
            manifest = dict(manifest)
            manifest["release_id"] = release_id
            write_json(fs, final_paths["manifest"], manifest)
        verify_release_integrity(
            fs,
            bucket=bucket,
            prefix=prefix,
            dataset_id=dataset_id,
            release_id=release_id,
        )
        if not _lock_ok():
            raise ReleaseLockError(
                f"Staging build lock for {staging_id!r} was lost while "
                "sealing the final release"
            )
        payload, created = _write_sealed_marker(
            fs,
            bucket=bucket,
            prefix=prefix,
            dataset_id=dataset_id,
            release_id=release_id,
            lock_generation=lock_generation,
            lock_token=lock_token,
            staging_id=staging_id,
        )
        _finish_seal(payload)
    except BaseException as exc:
        marker = None
        if isinstance(exc, Exception):
            try:
                marker = read_sealed_marker(
                    fs,
                    bucket=bucket,
                    prefix=prefix,
                    dataset_id=dataset_id,
                    release_id=release_id,
                )
            except Exception:
                marker = None
        if marker is not None:
            return {
                "release_id": release_id,
                "staging_id": staging_id,
                "sealed": True,
                "already_sealed": True,
                "manifest_sha256": marker["manifest_sha256"],
            }
        if decision_started and not isinstance(exc, ReleaseLockError):
            raise
        try:
            mark_release_failed(
                fs,
                bucket=bucket,
                prefix=prefix,
                dataset_id=dataset_id,
                release_id=release_id,
                reason=f"staging seal failed: {type(exc).__name__}: {exc}",
            )
        except Exception:
            pass
        raise
    return {
        "release_id": release_id,
        "staging_id": staging_id,
        "sealed": True,
        "already_sealed": not created,
        "manifest_sha256": payload["manifest_sha256"],
    }


def _write_current_cache(
    fs,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    revision: int,
) -> None:
    """Advance the advisory cache without overwriting a newer revision."""
    uri = current_pointer_path(bucket, prefix, dataset_id)
    uses_s3 = _uses_s3_client(fs)
    endpoint = str(getattr(fs, "endpoint_url", "") or "").lower()
    if uses_s3 and "aliyuncs.com" in endpoint:
        # The OSS create-only header cannot replace an existing cache by ETag.
        # Leave the legacy pointer intact and use the authoritative commit log.
        return
    client = _make_s3_client(fs) if uses_s3 else None
    target_release, target_revision = release_id, revision
    while True:
        payload = {"release_id": target_release, "revision": target_revision}
        if client is None:
            with _IN_MEMORY_CONDITIONAL_PUT_LOCK:
                cached = read_json(fs, uri)
                if _cached_revision(cached) < target_revision:
                    write_json(fs, uri, payload)
        elif not _advance_current_cache_s3(
            client, bucket, _object_key(uri, bucket), payload
        ):
            continue
        latest_release, latest_revision = read_current_state(
            fs, bucket, prefix, dataset_id
        )
        if latest_revision <= target_revision:
            return
        target_release, target_revision = (
            latest_release,
            latest_revision,
        )


def _cached_revision(payload: Any) -> int:
    revision = payload.get("revision") if isinstance(payload, dict) else None
    return revision if type(revision) is int else -1


def _advance_current_cache_s3(client, bucket, key, payload) -> bool:
    from botocore.exceptions import ClientError

    try:
        response = client.get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code not in ("NoSuchKey", "404", "NotFound"):
            raise
        response = None

    if response is None:
        header, value = "If-None-Match", "*"
    else:
        with response["Body"] as body:
            try:
                cached = json.loads(body.read())
            except (UnicodeDecodeError, ValueError):
                cached = None
        if _cached_revision(cached) >= payload["revision"]:
            return True
        header, value = "If-Match", response["ETag"]

    def add_precondition(request, **_kwargs):
        request.headers[header] = value

    event = "before-sign.s3.PutObject"
    client.meta.events.register(event, add_precondition)
    try:
        client.put_object(
            Bucket=bucket, Key=key, Body=_json_bytes(payload),
            ContentType="application/json",
        )
    except ClientError as exc:
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if status in (409, 412):
            return False
        raise
    finally:
        client.meta.events.unregister(event, add_precondition)
    return True


def promote_release(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    expected_revision: int,
) -> Dict[str, Any]:
    """Atomically point a dataset at a sealed release using commit CAS.

    The only write to ``current.json`` happens here.  A caller that passes
    ``expected_revision`` gets a conflict if another publication advanced the
    pointer.  Retrying after a lost response is idempotent because the target
    release is already the current commit.
    """
    release_id = validate_release_id(release_id)
    if (
        isinstance(expected_revision, bool)
        or not isinstance(expected_revision, int)
        or expected_revision < 0
    ):
        raise ReleaseError(
            "expected_revision must be a non-negative integer"
        )
    failed = read_json(
        fs, release_paths(bucket, prefix, dataset_id, release_id)["failed"]
    )
    if failed is not None:
        raise ReleaseError(
            f"release {release_id} was burned by an interrupted build; "
            "publish a new release id"
        )
    sealed = read_sealed_marker(
        fs,
        bucket=bucket,
        prefix=prefix,
        dataset_id=dataset_id,
        release_id=release_id,
    )
    if sealed is None:
        raise ReleaseNotReadyError(
            f"release {release_id} is not sealed; run seal_release() before "
            "promote_release()"
        )
    verify_release_integrity(
        fs,
        bucket=bucket,
        prefix=prefix,
        dataset_id=dataset_id,
        release_id=release_id,
    )
    current_release, current_revision = read_current_state(
        fs, bucket, prefix, dataset_id
    )
    if current_release == release_id:
        _write_current_cache(
            fs, bucket, prefix, dataset_id, release_id, current_revision
        )
        return {
            "release_id": release_id,
            "revision": current_revision,
            "previous_release_id": current_release,
            "previous_revision": current_revision,
            "promoted": False,
            "already_current": True,
        }
    if expected_revision != current_revision:
        raise ReleaseConflictError(
            f"Cannot promote release {release_id}: expected pointer revision "
            f"{expected_revision}, but current is release {current_release!r} "
            f"at revision {current_revision}"
        )

    new_revision = current_revision + 1
    commit = {
        "revision": new_revision,
        "release_id": release_id,
        "previous_release_id": current_release,
        "promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    commit_uri = commit_path(bucket, prefix, dataset_id, new_revision)
    if _conditional_put_object(
        fs,
        bucket,
        _object_key(commit_uri, bucket),
        _json_bytes(commit),
    ):
        _write_current_cache(
            fs, bucket, prefix, dataset_id, release_id, new_revision
        )
        return {
            "release_id": release_id,
            "revision": new_revision,
            "previous_release_id": current_release,
            "previous_revision": current_revision,
            "promoted": True,
            "already_current": False,
        }

    # The commit already exists.  It may be our own write whose response was
    # lost, or a concurrent publisher's commit.  The commit log decides.
    latest_release, latest_revision = read_current_state(
        fs, bucket, prefix, dataset_id
    )
    if latest_release == release_id:
        _write_current_cache(
            fs, bucket, prefix, dataset_id, release_id, latest_revision
        )
        return {
            "release_id": release_id,
            "revision": latest_revision,
            "previous_release_id": current_release,
            "previous_revision": current_revision,
            "promoted": False,
            "already_current": True,
        }
    raise ReleaseConflictError(
        f"Cannot promote release {release_id} at revision {new_revision}: "
        f"the commit already belongs to release {latest_release!r} "
        f"(current revision {latest_revision})"
    )


@lru_cache(maxsize=1)
def _repo_git_state() -> tuple[Optional[str], Optional[bool]]:
    repo = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo,
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
        )
        return commit or None, dirty
    except Exception:
        return None, None


def _build_info_git_state() -> tuple[Optional[str], Optional[bool], Optional[str]]:
    """Read provenance generated at build/image time, if present."""
    candidates = []
    env_path = os.environ.get("HYDRODATASET_BUILD_INFO")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(Path(__file__).with_name("_build_info.json"))
    for path in candidates:
        try:
            if not path.is_file():
                continue
            info = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(info, dict):
            continue
        commit = info.get("git_commit") or info.get("commit")
        if not commit:
            continue
        dirty = info.get("git_dirty", info.get("dirty"))
        return str(commit), dirty if isinstance(dirty, bool) else None, "build_info"
    return None, None, None


def _git_provenance() -> tuple[Optional[str], Optional[bool], Optional[str]]:
    """Return git provenance, preferring explicit publication metadata.

    Source archives (for example the deployment directory on a server without
    ``.git``) can provide the revision through ``HYDRODATASET_GIT_COMMIT`` and
    ``HYDRODATASET_GIT_DIRTY``.  The environment is checked on every call so a
    publication process can set it after importing the package.  A packaged
    ``_build_info.json`` (or ``HYDRODATASET_BUILD_INFO``) is the next source,
    followed by the git checkout itself.
    """
    env_commit = os.environ.get("HYDRODATASET_GIT_COMMIT")
    if env_commit:
        raw_dirty = os.environ.get("HYDRODATASET_GIT_DIRTY")
        if raw_dirty is None or raw_dirty == "":
            dirty = None
        elif raw_dirty.strip().lower() in {"1", "true", "yes", "y", "on"}:
            dirty = True
        elif raw_dirty.strip().lower() in {"0", "false", "no", "n", "off"}:
            dirty = False
        else:
            dirty = None
        return env_commit.strip(), dirty, "env"
    build_commit, build_dirty, build_source = _build_info_git_state()
    if build_commit:
        return build_commit, build_dirty, build_source
    repo_commit, repo_dirty = _repo_git_state()
    return repo_commit, repo_dirty, ("git" if repo_commit else None)


def _git_state() -> tuple[Optional[str], Optional[bool]]:
    commit, dirty, _source = _git_provenance()
    return commit, dirty


@lru_cache(maxsize=1)
def _package_versions() -> tuple[Optional[str], Optional[str]]:
    try:
        from hydrodataset import __version__ as hd_version
    except Exception:
        hd_version = None
    try:
        import aqua_fetch

        af_version = getattr(aqua_fetch, "__version__", None)
    except Exception:
        af_version = None
    return hd_version, af_version


def build_manifest(
    *,
    dataset: str,
    release_id: str,
    upstream_version: Optional[str] = None,
    schema_version: int = ZARR_SCHEMA_VERSION,
    attributes: Optional[str] = None,
    timeseries: Optional[str] = None,
    stations: Optional[str] = None,
    basin_index: Optional[str] = None,
    checksum: Optional[Dict[str, Any]] = None,
    variables: Optional[Dict[str, Any]] = None,
    time_axis: Optional[Dict[str, Any]] = None,
    basin_count: Optional[int] = None,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a manifest payload; callers may preserve an earlier created_at."""
    hd_version, af_version = _package_versions()
    git_commit, git_dirty, git_source = _git_provenance()
    return {
        "manifest_version": 2,
        "dataset": dataset,
        "release_id": validate_release_id(release_id),
        "upstream_version": upstream_version,
        "schema_version": schema_version,
        "hydrodataset_version": hd_version,
        "aqua_fetch_version": af_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "git_source": git_source,
        "created_at": created_at
        or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "attributes": attributes,
        "timeseries": timeseries,
        "stations": stations,
        "basin_index": basin_index,
        "basin_count": basin_count,
        "variables": variables or {},
        "time_axis": time_axis or {},
        "checksum": checksum,
    }


def collect_zarr_tree_checksum(
    fs, store_uri: str, *, chunk_size: int = 8 * 1024 * 1024
) -> Dict[str, Any]:
    """Compute a deterministic object-tree checksum for one Zarr store.

    The tree digest is::

        sha256(b"sha256-tree-v1\\n" + sorted(
            f"{relative_path}\\t{size}\\t{object_sha256}\\n"
        ))

    Every stored object (metadata and data chunks) participates.  Directory
    markers are ignored.
    """
    prefix = str(store_uri).removeprefix("s3://").rstrip("/")
    if not prefix:
        raise ReleaseIntegrityError("Zarr store URI cannot be empty")
    if hasattr(fs, "invalidate_cache"):
        fs.invalidate_cache(prefix)
    paths = fs.find(prefix, detail=False)
    if isinstance(paths, dict):
        paths = list(paths)

    sorted_paths = sorted(str(p) for p in paths)
    object_paths = []
    for path in sorted_paths:
        if path.endswith("/"):
            continue
        relative = path[len(prefix):].lstrip("/")
        if not relative:
            continue
        object_paths.append((path, relative))

    def _hash_object(item):
        path, relative = item
        digest = hashlib.sha256()
        size = 0
        with fs.open(path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
                size += len(chunk)
        return {
            "path": relative,
            "size": size,
            "sha256": digest.hexdigest(),
        }

    # Object-tree hashing is dominated by per-object GET latency on cloud
    # stores.  Publishers can opt into bounded concurrency; the default stays
    # sequential for deterministic behavior in minimal test/fake filesystems.
    try:
        workers = int(os.environ.get("HYDRODATASET_CHECKSUM_WORKERS", "1"))
    except ValueError:
        workers = 1
    if workers > 1 and len(object_paths) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            objects = list(pool.map(_hash_object, object_paths))
    else:
        objects = [_hash_object(item) for item in object_paths]

    objects.sort(key=lambda item: item["path"])
    tree_lines = [
        f"{item['path']}\t{item['size']}\t{item['sha256']}\n"
        for item in objects
    ]
    tree_bytes = b"sha256-tree-v1\n" + "".join(tree_lines).encode("utf-8")
    value = "sha256:" + hashlib.sha256(tree_bytes).hexdigest()
    return {
        "format": "sha256-tree-v1",
        "store": prefix.rsplit("/", 1)[-1],
        "object_count": len(objects),
        "size_bytes": sum(item["size"] for item in objects),
        "value": value,
        "objects": objects,
    }


def write_component_checksum(
    fs, store_uri: str, sidecar_uri: str
) -> Dict[str, Any]:
    """Compute a component checksum and persist its object-level sidecar."""
    payload = collect_zarr_tree_checksum(fs, store_uri)
    sidecar_bytes = _json_bytes(payload)
    with fs.open(sidecar_uri.removeprefix("s3://"), "wb") as fh:
        fh.write(sidecar_bytes)
    return {
        "algorithm": "sha256-tree-v1",
        "value": payload["value"],
        "object_count": payload["object_count"],
        "size_bytes": payload["size_bytes"],
        "checksums_file": sidecar_uri.rsplit("/", 1)[-1],
        "checksums_sha256": "sha256:" + hashlib.sha256(sidecar_bytes).hexdigest(),
    }


def verify_component_checksum(
    fs,
    store_uri: str,
    sidecar_uri: str,
    expected: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Recompute one component tree and compare it with manifest metadata."""
    if not isinstance(expected, dict):
        raise ReleaseIntegrityError(
            f"Manifest has no component checksum for {store_uri}"
        )
    sidecar_key = sidecar_uri.removeprefix("s3://")
    try:
        with fs.open(sidecar_key, "rb") as fh:
            sidecar_bytes = fh.read()
    except Exception as exc:
        raise ReleaseIntegrityError(
            f"Component checksum sidecar is missing: {sidecar_uri}"
        ) from exc
    actual_sidecar_sha = "sha256:" + hashlib.sha256(sidecar_bytes).hexdigest()
    if expected.get("checksums_sha256") != actual_sidecar_sha:
        raise ReleaseIntegrityError(
            f"Checksum sidecar digest mismatch for {store_uri}"
        )
    try:
        sidecar_payload = json.loads(sidecar_bytes.decode("utf-8"))
    except Exception as exc:
        raise ReleaseIntegrityError(
            f"Checksum sidecar is not valid JSON: {sidecar_uri}"
        ) from exc
    computed = collect_zarr_tree_checksum(fs, store_uri)
    if sidecar_payload != computed:
        raise ReleaseIntegrityError(
            f"Zarr object tree changed since sidecar was written: {store_uri}"
        )
    for field in ("value", "object_count", "size_bytes"):
        if expected.get(field) != computed[field]:
            raise ReleaseIntegrityError(
                f"Component checksum mismatch for {store_uri} ({field})"
            )
    return {
        "value": computed["value"],
        "object_count": computed["object_count"],
        "size_bytes": computed["size_bytes"],
        "checksums_file": expected.get("checksums_file"),
        "checksums_sha256": actual_sidecar_sha,
    }


def verify_release_integrity(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    staging_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify Zarr tree checksums, sidecars, basins index and manifest fields."""
    paths = release_paths(
        bucket, prefix, dataset_id, release_id, staging_id=staging_id
    )
    manifest = read_manifest(
        fs, bucket, prefix, dataset_id, release_id, staging_id=staging_id
    )
    if not isinstance(manifest, dict):
        raise ReleaseIntegrityError(
            f"Manifest not found for release {release_id}"
        )
    if manifest.get("dataset") != dataset_id:
        raise ReleaseIntegrityError(
            f"Manifest dataset mismatch: {manifest.get('dataset')!r}"
        )
    if manifest.get("release_id") != release_id:
        raise ReleaseIntegrityError(
            f"Manifest release_id mismatch: {manifest.get('release_id')!r}"
        )
    missing_components = [
        component
        for component in ("attributes", "timeseries")
        if not manifest.get(component)
    ]
    if missing_components:
        raise ReleaseIntegrityError(
            f"Release {release_id} is incomplete; missing components: "
            f"{missing_components}"
        )
    checksum = manifest.get("checksum")
    components = checksum.get("components") if isinstance(checksum, dict) else None
    if not isinstance(components, dict) or not components:
        raise ReleaseIntegrityError(
            "Manifest has no Zarr tree checksums; republish this release "
            "with checksum support to verify it"
        )

    report: Dict[str, Any] = {
        "dataset": dataset_id,
        "release_id": release_id,
        "components": {},
    }
    component_kinds = ["attributes", "timeseries"]
    if "stations" in components or manifest.get("stations"):
        component_kinds.append("stations")
    for kind in component_kinds:
        store_uri = paths[kind]
        if not fs.exists(store_uri.removeprefix("s3://")):
            raise ReleaseIntegrityError(
                f"Release component is missing: {store_uri}"
            )
        report["components"][kind] = verify_component_checksum(
            fs,
            store_uri,
            paths["checksums"][kind],
            components.get(kind),
        )

    basins_value = checksum.get("basins") if isinstance(checksum, dict) else None
    if basins_value:
        basin_uri = paths["basin_index"]
        with fs.open(basin_uri.removeprefix("s3://"), "rb") as fh:
            basin_bytes = fh.read()
        actual = hashlib.sha256(basin_bytes).hexdigest()
        if actual != basins_value:
            raise ReleaseIntegrityError(
                f"basins.json checksum mismatch for release {release_id}"
            )
        report["basins"] = {
            "value": "sha256:" + actual,
            "count": manifest.get("basin_count"),
        }
    report["verified"] = True
    return report


def update_release_metadata(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    kind: str,
    stations: Optional[Iterable[str]] = None,
    upstream_version: Optional[str] = None,
    schema_version: int = ZARR_SCHEMA_VERSION,
    variables: Optional[Dict[str, Any]] = None,
    time_axis: Optional[Dict[str, Any]] = None,
    staging_id: Optional[str] = None,
    build_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Record one completed component in ``manifest.json``.

    ``kind`` is ``"attributes"``, ``"timeseries"`` or the optional auxiliary
    ``"stations"`` component.  This function is called after a component's
    writer has completed, so the supplied ``kind`` is recorded as completed in
    the manifest.  Other components are trusted only from the previous
    manifest, never from the mere existence of a Zarr directory: a writer that
    created only ``.zgroup`` and then crashed must not be treated as done.
    This function never touches ``current.json``; pointer changes are
    exclusive to :func:`promote_release`.
    """
    if kind not in ("attributes", "timeseries", "stations"):
        raise ReleaseError(f"unknown release component: {kind!r}")
    paths = release_paths(
        bucket, prefix, dataset_id, release_id, staging_id=staging_id
    )
    if staging_id is None:
        if fs.exists(paths["sealed"].removeprefix("s3://")):
            raise ReleaseError(
                f"release {release_id} is sealed and immutable; publish a "
                "new release id"
            )
        if fs.exists(paths["failed"].removeprefix("s3://")):
            raise ReleaseError(
                f"release {release_id} was burned by an interrupted build; "
                "publish a new release id"
            )
        reserved = read_json(fs, paths["reserved"])
        if not isinstance(reserved, dict):
            raise ReleaseError(
                f"release {release_id} must be reserved before its metadata "
                "can be written"
            )
        if (
            build_token is not None
            and reserved.get("build_token") != build_token
        ):
            raise ReleaseError(
                f"release {release_id} is reserved by another or an "
                "interrupted build; publish a new release id"
            )
    previous = read_json(fs, paths["manifest"]) or {}
    store_exists = {
        component: fs.exists(paths[component].removeprefix("s3://"))
        for component in ("attributes", "timeseries", "stations")
    }
    if not store_exists[kind]:
        raise ReleaseError(
            f"Cannot record {kind!r} for release {release_id}: store "
            f"{paths[kind]} does not exist"
        )
    if staging_id is None and previous.get(kind):
        raise ReleaseError(
            f"release {release_id} component {kind!r} is already recorded "
            "and immutable; final release components are write-once"
        )
    # A component pointer in the manifest is the persistent record that its
    # writer finished and its metadata callback ran.  Only the component being
    # updated now may become recorded from the store; existing directories for
    # other components are not evidence of a completed write.
    recorded = {
        component: bool(previous.get(component))
        for component in ("attributes", "timeseries", "stations")
    }
    if store_exists[kind]:
        recorded[kind] = True
    has_attrs = recorded["attributes"]
    has_ts = recorded["timeseries"]
    has_stations = recorded["stations"]

    station_list = None
    basin_index = None
    basin_path = paths["basin_index"].removeprefix("s3://")
    basin_exists = fs.exists(basin_path)
    existing_stations = (
        read_json(fs, paths["basin_index"]) if basin_exists else None
    )
    if basin_exists and not isinstance(existing_stations, list):
        raise ReleaseError(
            f"Existing station index {paths['basin_index']} is malformed"
        )
    if stations is not None:
        requested_stations = sorted({str(s) for s in stations})
        if existing_stations is not None:
            existing_list = sorted({str(s) for s in existing_stations})
            if existing_list != requested_stations:
                raise ReleaseError(
                    f"Release {release_id} already has a different station "
                    "index; attributes/timeseries station sets must match"
                )
        else:
            write_json(fs, paths["basin_index"], requested_stations)
            basin_exists = True
        station_list = requested_stations
        basin_index = "basins.json"
    elif basin_exists:
        basin_index = "basins.json"
        station_list = sorted({str(s) for s in existing_stations})

    previous_checksum = previous.get("checksum")
    checksum = (
        dict(previous_checksum)
        if isinstance(previous_checksum, dict)
        else {}
    )
    components_checksum = dict(checksum.get("components") or {})
    for component_kind, present in (
        ("attributes", has_attrs),
        ("timeseries", has_ts),
        ("stations", has_stations),
    ):
        if present and (
            component_kind == kind
            or component_kind not in components_checksum
        ):
            components_checksum[component_kind] = write_component_checksum(
                fs,
                paths[component_kind],
                paths["checksums"][component_kind],
            )
    if components_checksum:
        checksum["components"] = components_checksum
    if basin_exists:
        with fs.open(basin_path, "rb") as fh:
            basin_bytes = fh.read()
        checksum["algorithm"] = "sha256"
        checksum["basins"] = hashlib.sha256(basin_bytes).hexdigest()
    elif not checksum:
        checksum = None

    variables_catalog = dict(previous.get("variables") or {})
    if variables is not None:
        variables_catalog[kind] = variables
    time_axis_catalog = dict(previous.get("time_axis") or {})
    if time_axis is not None:
        time_axis_catalog[kind] = time_axis
    basin_count = (
        len(station_list)
        if station_list is not None
        else previous.get("basin_count")
    )

    manifest = build_manifest(
        dataset=dataset_id,
        release_id=release_id,
        upstream_version=upstream_version
        if upstream_version is not None
        else previous.get("upstream_version", UPSTREAM_VERSIONS.get(dataset_id)),
        schema_version=schema_version,
        attributes="attributes.zarr" if has_attrs else None,
        timeseries="timeseries.zarr" if has_ts else None,
        stations="stations.zarr" if has_stations else None,
        basin_index=basin_index,
        basin_count=basin_count,
        checksum=checksum,
        variables=variables_catalog,
        time_axis=time_axis_catalog,
        created_at=previous.get("created_at"),
    )
    write_json(fs, paths["manifest"], manifest)
    return manifest


def read_manifest(
    fs,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    staging_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    return read_json(
        fs,
        release_paths(
            bucket, prefix, dataset_id, release_id, staging_id=staging_id
        )["manifest"],
    )


def _conditional_put_object(fs, bucket: str, key: str, data: bytes) -> bool:
    """Create an S3 object only if it does not already exist.

    AWS S3/MinIO use ``If-None-Match: *``.  Alibaba Cloud OSS rejects that
    conditional header and instead supports ``x-oss-forbid-overwrite: true``;
    both are injected before signing so they participate in authentication.
    """
    import botocore.exceptions

    endpoint = str(getattr(fs, "endpoint_url", "") or "")
    is_oss = "aliyuncs.com" in endpoint.lower()
    if not _uses_s3_client(fs):
        # Minimal in-memory filesystems used by tests do not have an S3 client.
        # Emulate create-only semantics; serialize in-process callers so a
        # thread race cannot grant the same fake lock twice.
        full_key = f"{bucket}/{key}"
        with _IN_MEMORY_CONDITIONAL_PUT_LOCK:
            if fs.exists(full_key):
                return False
            with fs.open(full_key, "wb") as fh:
                fh.write(data)
            return True
    client = _make_s3_client(fs)

    def _add_conditional_header(request, **_kwargs):
        if is_oss:
            request.headers["x-oss-forbid-overwrite"] = "true"
        else:
            request.headers["If-None-Match"] = "*"

    client.meta.events.register(
        "before-sign.s3.PutObject", _add_conditional_header
    )
    try:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=data,
            ContentType="application/json",
        )
        return True
    except botocore.exceptions.ClientError as exc:
        response = getattr(exc, "response", {}) or {}
        code = str((response.get("Error") or {}).get("Code", ""))
        status = (response.get("ResponseMetadata") or {}).get(
            "HTTPStatusCode"
        )
        if code in {
            "FileAlreadyExists",
            "PreconditionFailed",
            "ConditionalRequestConflict",
        } or status in (409, 412):
            return False
        raise ReleaseError(
            f"Could not create object conditionally (S3 code={code or status})"
        ) from exc
    except Exception as exc:
        raise ReleaseError(
            f"Could not create object conditionally: {type(exc).__name__}"
        ) from exc


def _uses_s3_client(fs) -> bool:
    try:
        import s3fs

        return isinstance(fs, s3fs.S3FileSystem)
    except Exception:
        return hasattr(fs, "endpoint_url") and hasattr(fs, "key")


def _make_s3_client(fs):
    """Create a botocore S3 client matching an s3fs filesystem."""
    import botocore.session
    from botocore.config import Config

    endpoint = str(getattr(fs, "endpoint_url", "") or "")
    config_kwargs = dict(getattr(fs, "config_kwargs", {}) or {})
    if "aliyuncs.com" in endpoint.lower():
        config_kwargs.setdefault("signature_version", "s3")
    client_kwargs = dict(getattr(fs, "client_kwargs", {}) or {})
    try:
        return botocore.session.get_session().create_client(
            "s3",
            aws_access_key_id=getattr(fs, "key", None),
            aws_secret_access_key=getattr(fs, "secret", None),
            aws_session_token=getattr(fs, "token", None),
            endpoint_url=endpoint or None,
            config=Config(**config_kwargs),
            region_name=client_kwargs.get("region_name"),
        )
    except Exception as exc:
        raise ReleaseError(
            f"Could not create S3 client: {type(exc).__name__}"
        ) from exc


def _copy_object(
    fs, bucket: str, source_key: str, dest_key: str, *, client=None
) -> None:
    """Copy one object, using server-side copy on real S3-compatible stores."""
    if client is not None or _uses_s3_client(fs):
        client = client or _make_s3_client(fs)
        source_key = _object_key(source_key, bucket)
        dest_key = _object_key(dest_key, bucket)
        try:
            client.copy_object(
                Bucket=bucket,
                Key=dest_key,
                CopySource={"Bucket": bucket, "Key": source_key},
            )
        except Exception as exc:
            raise ReleaseError(
                f"Could not copy {source_key} to {dest_key}: "
                f"{type(exc).__name__}"
            ) from exc
        return
    with fs.open(source_key, "rb") as source:
        data = source.read()
    with fs.open(dest_key, "wb") as dest:
        dest.write(data)


def _copy_prefix(
    fs,
    bucket: str,
    source_uri: str,
    dest_uri: str,
    *,
    exclude_prefixes: Iterable[str] = (),
    exclude_names: Iterable[str] = (),
) -> int:
    """Copy a release tree, excluding build locks and completion markers."""
    source_prefix = str(source_uri).removeprefix("s3://").rstrip("/")
    dest_prefix = str(dest_uri).removeprefix("s3://").rstrip("/")
    excluded_prefixes = tuple(exclude_prefixes)
    excluded_names = set(exclude_names)
    client = _make_s3_client(fs) if _uses_s3_client(fs) else None
    copied = 0
    for path in _list_objects(fs, source_uri):
        relative = path[len(source_prefix):].lstrip("/")
        if not relative or relative.endswith("/"):
            continue
        if relative in excluded_names:
            continue
        if any(relative.startswith(prefix) for prefix in excluded_prefixes):
            continue
        _copy_object(
            fs,
            bucket,
            path,
            f"{dest_prefix}/{relative}",
            client=client,
        )
        copied += 1
    return copied


class PublishLock:
    """Generation-based lease lock for one release or staging build.

    Each acquisition creates an immutable ``locks/<generation>.json`` lease
    with a create-only PUT.  Release and takeover never delete a lock object:
    release, revocation and sealing compete for one create-only decision per
    generation. Release and revocation also retain their diagnostic markers.
    """

    def __init__(
        self,
        fs,
        *,
        bucket: str,
        prefix: Optional[str],
        dataset_id: str,
        release_id: Optional[str] = None,
        staging_id: Optional[str] = None,
        owner: Optional[str] = None,
        ttl_seconds: int = 3600,
        poll_interval: float = 2.0,
    ):
        if release_id is None and staging_id is None:
            raise ReleaseError(
                "PublishLock requires a release_id or staging_id"
            )
        self.fs = fs
        self.bucket = bucket
        self.prefix = prefix
        self.dataset_id = dataset_id
        self.staging_id = (
            validate_release_id(staging_id)
            if staging_id is not None
            else None
        )
        self.release_id = (
            validate_release_id(release_id)
            if release_id is not None
            else None
        )
        self.scope = "staging" if self.staging_id is not None else "release"
        paths = release_paths(
            bucket,
            prefix,
            dataset_id,
            self.release_id,
            staging_id=self.staging_id,
        )
        self.lock_uri = paths["locks"]
        self.lock_path = self.lock_uri.removeprefix("s3://")
        self.subject = (
            f"staging {self.staging_id}"
            if self.scope == "staging"
            else f"release {self.release_id}"
        )
        self.unlock_hint = (
            f"force_unlock_staging({self.staging_id!r})"
            if self.scope == "staging"
            else f"force_unlock_release({self.release_id!r})"
        )
        self.owner = owner or (
            f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"
        )
        self.token = uuid.uuid4().hex
        self.ttl_seconds = max(1, int(ttl_seconds))
        self.poll_interval = max(0.01, float(poll_interval))
        self.generation: Optional[int] = None
        self._acquired = False

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _lease_uri(self, generation: int) -> str:
        return f"{self.lock_uri}/{generation:020d}.json"

    def _marker_uri(self, generation: int, kind: str) -> str:
        return f"{self.lock_uri}/{generation:020d}.{kind}.json"

    def _new_payload(self, generation: int) -> Dict[str, Any]:
        now = self._now()
        return {
            "lock_version": 2,
            "dataset": self.dataset_id,
            "release_id": self.release_id,
            "staging_id": self.staging_id,
            "generation": generation,
            "owner": self.owner,
            "token": self.token,
            "acquired_at": now.isoformat(timespec="seconds"),
            "expires_at": (
                now + timedelta(seconds=self.ttl_seconds)
            ).isoformat(timespec="seconds"),
        }

    def _lock_state(self) -> tuple[Dict[int, str], Dict[str, set[int]]]:
        return _read_lock_directory(self.fs, self.lock_uri)

    def _read_lease(self, path: str) -> Dict[str, Any]:
        try:
            payload = read_json(self.fs, f"s3://{path}")
        except Exception as exc:
            raise ReleaseLockError(
                f"Publish lock is malformed: {path}"
            ) from exc
        if not isinstance(payload, dict):
            raise ReleaseLockError(f"Publish lock is malformed: {path}")
        return payload

    @staticmethod
    def _expiry(payload: Dict[str, Any]) -> Optional[datetime]:
        return _lock_expiry(payload)

    def acquire(
        self, *, timeout: float = 0.0, force: bool = False
    ) -> "PublishLock":
        if self._acquired:
            return self
        if force:
            self.force_unlock()
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            leases, markers = self._lock_state()
            if leases:
                generation = max(leases)
                payload = self._read_lease(leases[generation])
                if (
                    generation not in markers["released"]
                    and generation not in markers["revoked"]
                ):
                    expires = self._expiry(payload)
                    if expires is not None and expires <= self._now():
                        raise ReleaseLockError(
                            f"Stale publish lock for {self.subject} "
                            f"(owner={payload.get('owner')!r}, "
                            f"expired={payload.get('expires_at')!r}); use "
                            f"{self.unlock_hint} after confirming no "
                            "publisher is still running"
                        )
                    if payload.get("token") == self.token:
                        # Our create succeeded despite a lost response; the
                        # lease is ours and no other holder can own this token.
                        self.generation = generation
                        self._acquired = True
                        return self
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ReleaseLockError(
                            f"Publish lock for {self.subject} is locked by "
                            f"{payload.get('owner')!r} until "
                            f"{payload.get('expires_at')!r}"
                        )
                    time.sleep(min(self.poll_interval, remaining))
                    continue
                next_generation = generation + 1
            else:
                next_generation = 1

            payload = self._new_payload(next_generation)
            if _conditional_put_object(
                self.fs,
                self.bucket,
                _object_key(self._lease_uri(next_generation), self.bucket),
                _json_bytes(payload),
            ):
                self.generation = next_generation
                self._acquired = True
                return self
            # Another process created the next generation; inspect it again.

    def refresh(self) -> "PublishLock":
        if not self._acquired or self.generation is None:
            raise ReleaseLockError("Publish lock is not held by this instance")
        leases, markers = self._lock_state()
        if not leases or max(leases) != self.generation:
            raise ReleaseLockError(
                "Publish lock ownership changed; refusing to refresh"
            )
        if (
            self.generation in markers["released"]
            or self.generation in markers["revoked"]
        ):
            raise ReleaseLockError(
                "Publish lock was released or revoked; refusing to refresh"
            )
        existing = self._read_lease(leases[self.generation])
        if existing.get("token") != self.token:
            raise ReleaseLockError(
                "Publish lock ownership changed; refusing to refresh"
            )
        if (self._expiry(existing) or self._now()) <= self._now():
            raise ReleaseLockError(
                "Publish lock expired; refusing to refresh"
            )
        payload = dict(existing)
        now = self._now()
        payload["expires_at"] = (
            now + timedelta(seconds=self.ttl_seconds)
        ).isoformat(timespec="seconds")
        payload["refreshed_at"] = now.isoformat(timespec="seconds")
        write_json(
            self.fs,
            f"s3://{leases[self.generation]}",
            payload,
        )
        if not self.is_held():
            raise ReleaseLockError(
                "Publish lock ownership changed while refreshing"
            )
        return self

    def is_held(self) -> bool:
        if not self._acquired or self.generation is None:
            return False
        try:
            leases, markers = self._lock_state()
            if not leases or max(leases) != self.generation:
                return False
            if (
                self.generation in markers["released"]
                or self.generation in markers["revoked"]
            ):
                return False
            payload = self._read_lease(leases[self.generation])
            if payload.get("token") != self.token:
                return False
            expires = self._expiry(payload)
            return expires is not None and expires > self._now()
        except Exception:
            return False

    def _decide(self, generation: int, outcome: str, token: str) -> bool:
        uri = _lock_decision_uri(self.lock_uri, generation)
        payload = {"outcome": outcome, "token": token}
        try:
            return _conditional_put_object(
                self.fs, self.bucket, _object_key(uri, self.bucket),
                _json_bytes(payload),
            )
        except ReleaseError:
            if read_json(self.fs, uri) != payload:
                raise
            return True

    def release(self) -> None:
        if not self._acquired:
            return
        generation = self.generation
        try:
            if generation is None:
                return
            leases, markers = self._lock_state()
            if (
                not leases
                or max(leases) != generation
                or generation in markers["revoked"]
                or generation in markers["released"]
            ):
                return
            if not self._decide(generation, "released", self.token):
                return
            marker_uri = self._marker_uri(generation, "released")
            if not self.fs.exists(marker_uri.removeprefix("s3://")):
                try:
                    _conditional_put_object(
                        self.fs,
                        self.bucket,
                        _object_key(marker_uri, self.bucket),
                        _json_bytes(
                            {
                                "released_at": self._now().isoformat(
                                    timespec="seconds"
                                ),
                                "generation": generation,
                                "token": self.token,
                            }
                        ),
                    )
                except ReleaseError:
                    if not self.fs.exists(
                        marker_uri.removeprefix("s3://")
                    ):
                        raise
        finally:
            self._acquired = False
            self.generation = None

    def force_unlock(self) -> None:
        """Revoke the currently highest lock generation.

        The revocation is a create-only marker for the generation inspected
        here.  A newer generation created later is a different object and is
        never deleted or revoked by this call.
        """
        self._acquired = False
        leases, markers = self._lock_state()
        if not leases:
            return
        generation = max(leases)
        if (
            generation in markers["released"]
            or generation in markers["revoked"]
        ):
            return
        lease = self._read_lease(leases[generation])
        if not self._decide(generation, "revoked", lease["token"]):
            return
        marker_uri = self._marker_uri(generation, "revoked")
        if self.fs.exists(marker_uri.removeprefix("s3://")):
            return
        try:
            _conditional_put_object(
                self.fs,
                self.bucket,
                _object_key(marker_uri, self.bucket),
                _json_bytes(
                    {
                        "revoked_at": self._now().isoformat(
                            timespec="seconds"
                        ),
                        "generation": generation,
                        "owner": self.owner,
                    }
                ),
            )
        except ReleaseError:
            if not self.fs.exists(marker_uri.removeprefix("s3://")):
                raise

    def __enter__(self) -> "PublishLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.release()
        except Exception:
            if exc_type is None:
                raise
