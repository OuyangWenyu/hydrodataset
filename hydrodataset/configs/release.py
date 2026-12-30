"""Release-version helpers for published cloud Zarr stores.

The published layout for release-aware datasets is::

    s3://<bucket>/zarr/<dataset>/
    ├── current.json
    └── releases/
        └── <release_id>/
            ├── manifest.json
            ├── basins.json
            ├── attributes.zarr
            └── timeseries.zarr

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
_POINTER_LOCK_TIMEOUT = 60.0
_POINTER_LOCK_POLL_INTERVAL = 0.2
_IN_MEMORY_CONDITIONAL_PUT_LOCK = threading.Lock()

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


def current_pointer_path(
    bucket: str, prefix: Optional[str], dataset_id: str
) -> str:
    return f"{dataset_root(bucket, prefix, dataset_id)}/current.json"


def release_paths(
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
) -> Dict[str, str]:
    """Return all paths belonging to one immutable release."""
    release_id = validate_release_id(release_id)
    root = dataset_root(bucket, prefix, dataset_id)
    base = f"{root}/releases/{release_id}"
    return {
        "dataset_root": root,
        "current": f"{root}/current.json",
        "pointer_lock": f"{root}/current.lock.json",
        "release_root": base,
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
        # Recovery journal for a complete manifest whose current.json pointer
        # update was interrupted.
        "pending": f"{base}/publish.pending.json",
        "lock": f"{base}/publish.lock.json",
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


def read_current_release(
    fs, bucket: str, prefix: Optional[str], dataset_id: str
) -> Optional[str]:
    """Read ``current.json`` and return its release id, if present."""
    pointer = read_json(fs, current_pointer_path(bucket, prefix, dataset_id))
    if pointer is None:
        return None
    if not isinstance(pointer, dict) or "release_id" not in pointer:
        raise ReleaseError(
            f"Malformed current pointer at "
            f"{current_pointer_path(bucket, prefix, dataset_id)}"
        )
    return validate_release_id(pointer["release_id"])


def invalidate_release_component(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    kind: str,
) -> Optional[Dict[str, Any]]:
    """Drop a component's completed marker before it is rewritten.

    A writer may resume an incomplete release and overwrite an already
    recorded component.  Clearing its manifest pointer, checksum entry and
    metadata catalog before the first write prevents a failed rewrite from
    leaving a stale "completed" record behind.
    """
    if kind not in ("attributes", "timeseries", "stations"):
        raise ReleaseError(f"unknown release component: {kind!r}")
    paths = release_paths(bucket, prefix, dataset_id, release_id)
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


def finalize_release_if_pending(
    fs,
    *,
    bucket: str,
    prefix: Optional[str],
    dataset_id: str,
    release_id: str,
    manifest: Optional[Dict[str, Any]] = None,
) -> bool:
    """Repair a completed release whose ``current.json`` write was interrupted.

    Returns ``True`` when this call finalized the release or cleaned up a
    pending marker for an already-current release.  A complete manifest with
    no current pointer, or with the pending journal left by a failed pointer
    write, is safe to finalize because the component completion records were
    written only after the corresponding writers finished.
    """
    paths = release_paths(bucket, prefix, dataset_id, release_id)
    if manifest is None:
        manifest = read_json(fs, paths["manifest"])
    if not isinstance(manifest, dict) or not (
        manifest.get("attributes") and manifest.get("timeseries")
    ):
        return False
    pending_key = paths["pending"].removeprefix("s3://")

    def _inspect():
        current = read_current_release(fs, bucket, prefix, dataset_id)
        pending_exists = fs.exists(pending_key)
        payload = (
            read_json(fs, paths["pending"]) if pending_exists else None
        )
        previous_current = (
            payload.get("previous_current")
            if isinstance(payload, dict)
            else None
        )
        return current, pending_exists, previous_current

    def _classify(current, pending, previous_current) -> str:
        if current == release_id:
            return "already"
        if pending:
            # If another publication advanced the pointer after this release,
            # the journal is stale; never roll current backwards.
            return "stale" if previous_current != current else "proceed"
        return "proceed" if current is None else "immutable"

    def _handle_non_proceed(action: str, pending: bool) -> bool:
        if action == "already":
            if pending:
                fs.rm(pending_key)
                return True
            return False
        if action == "stale" and pending:
            fs.rm(pending_key)
        return False

    # Phase 1: check pointer/journal without holding the lock during a possibly
    # expensive object-tree verification.  A transient read failure propagates
    # and leaves the journal intact for a later retry.
    with PublishLock(
        fs,
        bucket=bucket,
        prefix=prefix,
        dataset_id=dataset_id,
        release_id=release_id,
        scope="dataset",
        ttl_seconds=3600,
        poll_interval=_POINTER_LOCK_POLL_INTERVAL,
    ).acquire(timeout=_POINTER_LOCK_TIMEOUT):
        current, pending, previous_current = _inspect()
        action = _classify(current, pending, previous_current)
        if action != "proceed":
            return _handle_non_proceed(action, pending)

    if not (
        fs.exists(paths["attributes"].removeprefix("s3://"))
        and fs.exists(paths["timeseries"].removeprefix("s3://"))
    ):
        return False
    # Never promote a release whose object trees or metadata no longer match
    # the manifest.  This also rejects legacy manifests without component
    # checksums instead of treating mere component names / .zgroup as proof.
    verify_release_integrity(
        fs,
        bucket=bucket,
        prefix=prefix,
        dataset_id=dataset_id,
        release_id=release_id,
    )

    # Phase 3: re-check and update the shared current pointer under the same
    # dataset-scoped lock, so a concurrent publication cannot be rolled back.
    with PublishLock(
        fs,
        bucket=bucket,
        prefix=prefix,
        dataset_id=dataset_id,
        release_id=release_id,
        scope="dataset",
        ttl_seconds=3600,
        poll_interval=_POINTER_LOCK_POLL_INTERVAL,
    ).acquire(timeout=_POINTER_LOCK_TIMEOUT):
        current, pending, previous_current = _inspect()
        action = _classify(current, pending, previous_current)
        if action != "proceed":
            return _handle_non_proceed(action, pending)
        if not pending:
            write_json(
                fs,
                paths["pending"],
                {"release_id": release_id, "previous_current": current},
            )
        write_json(fs, paths["current"], {"release_id": release_id})
        fs.rm(pending_key)
        return True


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
) -> Dict[str, Any]:
    """Verify Zarr tree checksums, sidecars, basins index and manifest fields."""
    paths = release_paths(bucket, prefix, dataset_id, release_id)
    manifest = read_manifest(fs, bucket, prefix, dataset_id, release_id)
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
) -> Dict[str, Any]:
    """Update ``manifest.json`` / ``current.json`` after a Zarr write.

    ``kind`` is ``"attributes"``, ``"timeseries"`` or the optional auxiliary
    ``"stations"`` component.  This function is called after a component's
    writer has completed, so the supplied ``kind`` is recorded as completed in
    the manifest.  Other components are trusted only from the previous
    manifest, never from the mere existence of a Zarr directory: a writer that
    created only ``.zgroup`` and then crashed must not be treated as done.
    ``current.json`` is written only after both attributes and timeseries have
    been recorded as completed.
    """
    if kind not in ("attributes", "timeseries", "stations"):
        raise ReleaseError(f"unknown release component: {kind!r}")
    paths = release_paths(bucket, prefix, dataset_id, release_id)
    previous = read_json(fs, paths["manifest"]) or {}
    store_exists = {
        component: fs.exists(paths[component].removeprefix("s3://"))
        for component in ("attributes", "timeseries", "stations")
    }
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
    current = read_current_release(fs, bucket, prefix, dataset_id)
    previous_complete = bool(
        previous.get("attributes") and previous.get("timeseries")
    )
    if previous_complete and previous.get(kind):
        if finalize_release_if_pending(
            fs,
            bucket=bucket,
            prefix=prefix,
            dataset_id=dataset_id,
            release_id=release_id,
            manifest=previous,
        ):
            return read_manifest(
                fs, bucket, prefix, dataset_id, release_id
            ) or previous
    if has_attrs and has_ts and (
        current == release_id or previous_complete
    ):
        raise ReleaseError(
            f"release {release_id} is immutable and already published; "
            "publish a new release id instead of updating its manifest"
        )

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
    pending_key = paths["pending"].removeprefix("s3://")
    if has_attrs and has_ts:
        # All current.json updates share one dataset-scoped lock.  Re-read the
        # pointer under that lock so a concurrent publication is never rolled
        # back by a slower finalizer.
        with PublishLock(
            fs,
            bucket=bucket,
            prefix=prefix,
            dataset_id=dataset_id,
            release_id=release_id,
            scope="dataset",
            ttl_seconds=3600,
            poll_interval=_POINTER_LOCK_POLL_INTERVAL,
        ).acquire(timeout=_POINTER_LOCK_TIMEOUT):
            current_now = read_current_release(fs, bucket, prefix, dataset_id)
            if current_now != current:
                raise ReleaseError(
                    f"current release pointer changed concurrently for "
                    f"{dataset_id}; refusing to overwrite it with "
                    f"release {release_id}"
                )
            # Journal the finalization before touching manifest/current so a
            # failed current write can be recovered by retrying publication.
            write_json(
                fs,
                paths["pending"],
                {"release_id": release_id, "previous_current": current_now},
            )
            write_json(fs, paths["manifest"], manifest)
            write_json(fs, paths["current"], {"release_id": release_id})
            if fs.exists(pending_key):
                fs.rm(pending_key)
        return manifest
    write_json(fs, paths["manifest"], manifest)
    return manifest


def read_manifest(
    fs, bucket: str, prefix: Optional[str], dataset_id: str, release_id: str
) -> Optional[Dict[str, Any]]:
    return read_json(
        fs, release_paths(bucket, prefix, dataset_id, release_id)["manifest"]
    )


def _conditional_put_object(fs, bucket: str, key: str, data: bytes) -> bool:
    """Create an S3 object only if it does not already exist.

    AWS S3/MinIO use ``If-None-Match: *``.  Alibaba Cloud OSS rejects that
    conditional header and instead supports ``x-oss-forbid-overwrite: true``;
    both are injected before signing so they participate in authentication.
    """
    import botocore.exceptions
    import botocore.session
    from botocore.config import Config

    endpoint = str(getattr(fs, "endpoint_url", "") or "")
    config_kwargs = dict(getattr(fs, "config_kwargs", {}) or {})
    is_oss = "aliyuncs.com" in endpoint.lower()
    try:
        import s3fs

        uses_s3_client = isinstance(fs, s3fs.S3FileSystem)
    except Exception:
        uses_s3_client = hasattr(fs, "endpoint_url") and hasattr(fs, "key")
    if not uses_s3_client:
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
    if is_oss:
        config_kwargs.setdefault("signature_version", "s3")
    client_kwargs = dict(getattr(fs, "client_kwargs", {}) or {})
    try:
        client = botocore.session.get_session().create_client(
            "s3",
            aws_access_key_id=getattr(fs, "key", None),
            aws_secret_access_key=getattr(fs, "secret", None),
            aws_session_token=getattr(fs, "token", None),
            endpoint_url=endpoint or None,
            config=Config(**config_kwargs),
            region_name=client_kwargs.get("region_name"),
        )
    except Exception as exc:
        raise ReleaseLockError(
            f"Could not create S3 client for publish lock: {type(exc).__name__}"
        ) from exc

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
        raise ReleaseLockError(
            f"Could not create publish lock (S3 code={code or status})"
        ) from exc
    except Exception as exc:
        raise ReleaseLockError(
            f"Could not create publish lock: {type(exc).__name__}"
        ) from exc


class PublishLock:
    """Lease-based distributed lock for a release or dataset pointer."""

    def __init__(
        self,
        fs,
        *,
        bucket: str,
        prefix: Optional[str],
        dataset_id: str,
        release_id: str,
        scope: str = "release",
        owner: Optional[str] = None,
        ttl_seconds: int = 3600,
        poll_interval: float = 2.0,
    ):
        if scope not in ("release", "dataset"):
            raise ReleaseError(f"unknown publish lock scope: {scope!r}")
        self.fs = fs
        self.bucket = bucket
        self.prefix = prefix
        self.dataset_id = dataset_id
        self.scope = scope
        self.release_id = validate_release_id(release_id)
        paths = release_paths(
            bucket, prefix, dataset_id, self.release_id
        )
        self.lock_uri = (
            paths["pointer_lock"] if scope == "dataset" else paths["lock"]
        )
        self.subject = (
            f"dataset {dataset_id} pointer"
            if scope == "dataset"
            else f"release {self.release_id}"
        )
        self.lock_path = self.lock_uri.removeprefix("s3://")
        bucket_prefix = f"{bucket}/"
        self.lock_key = (
            self.lock_path[len(bucket_prefix):]
            if self.lock_path.startswith(bucket_prefix)
            else self.lock_path
        )
        self.owner = owner or (
            f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"
        )
        self.token = uuid.uuid4().hex
        self.ttl_seconds = max(1, int(ttl_seconds))
        self.poll_interval = max(0.01, float(poll_interval))
        self._acquired = False

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _new_payload(self) -> Dict[str, Any]:
        now = self._now()
        return {
            "lock_version": 1,
            "dataset": self.dataset_id,
            "release_id": self.release_id,
            "owner": self.owner,
            "token": self.token,
            "acquired_at": now.isoformat(timespec="seconds"),
            "expires_at": (
                now + timedelta(seconds=self.ttl_seconds)
            ).isoformat(timespec="seconds"),
        }

    def _read_lock(self) -> Optional[Any]:
        try:
            return read_json(self.fs, self.lock_uri)
        except Exception as exc:
            raise ReleaseLockError(
                f"Publish lock is malformed: {self.lock_uri}"
            ) from exc

    @staticmethod
    def _expiry(payload: Dict[str, Any]) -> Optional[datetime]:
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

    def acquire(self, *, timeout: float = 0.0, force: bool = False) -> "PublishLock":
        if self._acquired:
            return self
        if force:
            self.force_unlock()
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            payload = self._new_payload()
            if _conditional_put_object(
                self.fs, self.bucket, self.lock_key, _json_bytes(payload)
            ):
                self._acquired = True
                return self

            existing = self._read_lock()
            if existing is not None and not isinstance(existing, dict):
                raise ReleaseLockError(
                    f"Publish lock is malformed: {self.lock_uri}"
                )
            if isinstance(existing, dict):
                expires = self._expiry(existing)
                if expires is not None and expires <= self._now():
                    raise ReleaseLockError(
                        f"Stale publish lock for {self.subject} "
                        f"(owner={existing.get('owner')!r}, "
                        f"expired={existing.get('expires_at')}); "
                        "use force_unlock_release() after confirming no "
                        "publisher is still running"
                    )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if isinstance(existing, dict):
                    raise ReleaseLockError(
                        f"Publish lock for {self.subject} is locked by "
                        f"{existing.get('owner')!r} until "
                        f"{existing.get('expires_at')!r}"
                    )
                raise ReleaseLockError(
                    f"Could not acquire publish lock for {self.subject}"
                )
            time.sleep(min(self.poll_interval, remaining))

    def refresh(self) -> "PublishLock":
        if not self._acquired:
            raise ReleaseLockError("Publish lock is not held by this instance")
        existing = self._read_lock()
        if not isinstance(existing, dict) or existing.get("token") != self.token:
            raise ReleaseLockError(
                "Publish lock ownership changed; refusing to refresh"
            )
        payload = self._new_payload()
        payload["acquired_at"] = existing.get(
            "acquired_at", payload["acquired_at"]
        )
        write_json(self.fs, self.lock_uri, payload)
        return self

    def release(self) -> None:
        if not self._acquired:
            return
        existing = self._read_lock()
        if existing is None:
            self._acquired = False
            return
        if not isinstance(existing, dict) or existing.get("token") != self.token:
            raise ReleaseLockError(
                "Publish lock ownership changed; refusing to delete it"
            )
        self.fs.rm(self.lock_path)
        self._acquired = False

    def force_unlock(self) -> None:
        """Delete the lock object without checking ownership (admin recovery)."""
        if self.fs.exists(self.lock_path):
            self.fs.rm(self.lock_path)
        self._acquired = False

    def __enter__(self) -> "PublishLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
