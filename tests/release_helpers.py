"""Small builders for release-protocol tests.

The helpers operate on any s3fs-like fake that exposes ``add``, ``exists``,
``find`` and ``open``.  They intentionally follow the public protocol:
reserve the final id first, record components, seal, then optionally promote.
"""

from __future__ import annotations

from hydrodataset.configs import release

DEFAULT_STATIONS = ("01013500",)
DEFAULT_TOKEN = "build-token"


def add_component(
    fs,
    *,
    dataset_id: str,
    release_id: str,
    kind: str = "attributes",
    staging_id: str | None = None,
    marker: bytes = b'{"zarr_format": 2}',
    chunks: dict[str, bytes] | None = None,
):
    base = release.release_paths(
        "bucket", "", dataset_id, release_id, staging_id=staging_id
    )["release_root"].removeprefix("s3://")
    fs.add(f"{base}/{kind}.zarr/.zgroup", marker)
    for relative, data in (chunks or {}).items():
        fs.add(f"{base}/{kind}.zarr/{relative}", data)
    return base


def record_component(
    fs,
    *,
    dataset_id: str,
    release_id: str,
    kind: str = "attributes",
    staging_id: str | None = None,
    build_token: str | None = None,
    stations=DEFAULT_STATIONS,
    variables=None,
    time_axis=None,
):
    return release.update_release_metadata(
        fs,
        bucket="bucket",
        prefix="",
        dataset_id=dataset_id,
        release_id=release_id,
        kind=kind,
        stations=None if kind == "stations" else stations,
        variables=variables,
        time_axis=time_axis,
        staging_id=staging_id,
        build_token=build_token,
    )


def build_release(
    fs,
    *,
    dataset_id: str,
    release_id: str,
    build_token: str = DEFAULT_TOKEN,
    staging_id: str | None = None,
    stations_component: bool = False,
    seal: bool = True,
    promote: bool = False,
    expected_revision: int | None = None,
):
    """Build a complete release on a fake filesystem and return its reports."""
    if staging_id is None:
        release.reserve_release(
            fs,
            bucket="bucket",
            prefix="",
            dataset_id=dataset_id,
            release_id=release_id,
            build_token=build_token,
        )
    components = ["attributes", "timeseries"]
    if stations_component:
        components.insert(0, "stations")
    for kind in components:
        add_component(
            fs,
            dataset_id=dataset_id,
            release_id=release_id,
            kind=kind,
            staging_id=staging_id,
        )
        record_component(
            fs,
            dataset_id=dataset_id,
            release_id=release_id,
            kind=kind,
            staging_id=staging_id,
            build_token=build_token,
        )
    result = {}
    if seal:
        result["seal"] = release.seal_release(
            fs,
            bucket="bucket",
            prefix="",
            dataset_id=dataset_id,
            release_id=release_id,
            build_token=build_token,
            staging_id=staging_id,
        )
    if promote:
        if expected_revision is None:
            raise ValueError(
                "build_release(promote=True) requires expected_revision"
            )
        result["promote"] = release.promote_release(
            fs,
            bucket="bucket",
            prefix="",
            dataset_id=dataset_id,
            release_id=release_id,
            expected_revision=expected_revision,
        )
    return result
