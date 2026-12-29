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
import os
import re
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from hydrodataset.exceptions import DatasetNotReadyError, HydroDatasetError


ZARR_SCHEMA_VERSION = 2
_RELEASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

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
        "release_root": base,
        "manifest": f"{base}/manifest.json",
        "basin_index": f"{base}/basins.json",
        "attributes": f"{base}/attributes.zarr",
        "timeseries": f"{base}/timeseries.zarr",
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
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    with fs.open(path, "wb") as fh:
        fh.write(data.encode("utf-8"))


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


@lru_cache(maxsize=1)
def _git_state() -> tuple[Optional[str], Optional[bool]]:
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
    basin_index: Optional[str] = None,
    checksum: Optional[str] = None,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a manifest payload; callers may preserve an earlier created_at."""
    hd_version, af_version = _package_versions()
    git_commit, git_dirty = _git_state()
    return {
        "manifest_version": 1,
        "dataset": dataset,
        "release_id": validate_release_id(release_id),
        "upstream_version": upstream_version,
        "schema_version": schema_version,
        "hydrodataset_version": hd_version,
        "aqua_fetch_version": af_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "created_at": created_at
        or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "attributes": attributes,
        "timeseries": timeseries,
        "basin_index": basin_index,
        "checksum": checksum,
    }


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
) -> Dict[str, Any]:
    """Update ``manifest.json`` / ``current.json`` after a Zarr write.

    ``kind`` is ``"attributes"`` or ``"timeseries"``.  The manifest lists both
    components as they currently exist in this release, so a partially built
    release is visible and its missing component remains explicit.
    """
    if kind not in ("attributes", "timeseries"):
        raise ReleaseError(f"unknown release component: {kind!r}")
    paths = release_paths(bucket, prefix, dataset_id, release_id)
    previous = read_json(fs, paths["manifest"]) or {}
    has_attrs = fs.exists(paths["attributes"].removeprefix("s3://"))
    has_ts = fs.exists(paths["timeseries"].removeprefix("s3://"))
    basin_index = None
    if stations is not None:
        station_list = sorted({str(s) for s in stations})
        write_json(fs, paths["basin_index"], station_list)
        basin_index = "basins.json"
    elif fs.exists(paths["basin_index"].removeprefix("s3://")):
        basin_index = "basins.json"

    manifest = build_manifest(
        dataset=dataset_id,
        release_id=release_id,
        upstream_version=upstream_version
        if upstream_version is not None
        else previous.get("upstream_version", UPSTREAM_VERSIONS.get(dataset_id)),
        schema_version=schema_version,
        attributes="attributes.zarr" if has_attrs else None,
        timeseries="timeseries.zarr" if has_ts else None,
        basin_index=basin_index,
        checksum=previous.get("checksum"),
        created_at=previous.get("created_at"),
    )
    write_json(fs, paths["manifest"], manifest)
    # current.json represents a complete release: both attributes and
    # timeseries must exist, otherwise a normal read could latch onto a
    # half-built release and refuse to generate the missing component.
    if has_attrs and has_ts:
        write_json(fs, paths["current"], {"release_id": release_id})
    return manifest


def read_manifest(
    fs, bucket: str, prefix: Optional[str], dataset_id: str, release_id: str
) -> Optional[Dict[str, Any]]:
    return read_json(
        fs, release_paths(bucket, prefix, dataset_id, release_id)["manifest"]
    )
