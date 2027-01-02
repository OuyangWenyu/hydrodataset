# Changelog

## Unreleased

**Breaking Changes**:

-   `resolve_data_path` no longer accepts flat keyword arguments (`project_root`,
    `local_root`, `storage`, `registry`, `extra_registry_dicts`,
    `extra_reader_aliases`).  Pass a `ResolverContext` object to the `ctx`
    parameter instead.
-   The `hydro_setting.yml` config key `local_data_path` has been replaced by
    `storage.local.root` (and optionally `storage.s3.*` for cloud access).
-   Read methods now raise `StationNotFoundError` instead of silently skipping
    missing stations. `VariableNotFoundError`, `DatasetPermissionError` and
    `DatasetNotReadyError` complete the read-error taxonomy.
-   An explicit cloud `release` is now a strict read: missing stores raise
    `ReleaseNotReadyError` even when `read_only=True` is omitted. Explicit
    `attributes_uri` / `timeseries_uri` cannot be combined with `release`.
-   Legacy flat Zarr paths now include the bound `storage.s3.prefix` (or the
    prefix parsed from the instance URI), i.e.
    `s3://<bucket>/<prefix>/zarr/...`.
-   Cloud release publication is now two-phase. `cache_*_to_zarr()` only
    builds components and never writes `current.json`; publishers must call
    `seal_release()` after all components are complete and
    `promote_release(release_id, expected_revision=...)` to switch the current
    pointer. Final release components are write-once. `force_unlock_release()`
    now revokes only the specified release build lock; use
    `force_unlock_staging()` for staging builds. The old pointer lock,
    `publish.pending.json` recovery journal and automatic current-pointer
    writes were removed.

**New Features**:

-   `ResolverContext` dataclass — consolidates all resolver configuration
    (project root, storage, registry, extra dicts, extra aliases) into a single
    typed object.  Exported directly from the top-level `hydrodataset` package.
-   `Source = Literal["local", "cloud"]` type alias for the `source` parameter
    of `resolve_data_path` (defined in `configs/data_resolver.py`; import it
    from there, not from the top-level package).
-   `resolve_data_path` now supports cloud (S3) resolution via
    `source="cloud"` and a `ResolverContext` with `storage.s3.*` configured.
-   New `hydrodataset` CLI (`hydrodataset list|resolve|info|ids|read-ts|read-attr|config`)
    exposing resolver, dataset inspection and data reads from the command line.
-   Added native `CAMELS-PE` support via `CamelsPe`, wrapping
    `aqua_fetch.CAMELS_PE` (introduced in aqua-fetch 1.1.0).

-   `CamelsUs` now supports immutable, versioned cloud Zarr releases under
    `s3://<bucket>/zarr/camels_us/releases/<release_id>/` with `manifest.json`,
    `sealed.json`, `basins.json` and the dataset-level commit log.
    `open_dataset("camels_us",
    source="cloud", release="...", read_only=True)` pins a release, reads
    station ids from the Zarr coordinate and never generates, deletes or
    overwrites data. The manifest records upstream/schema/hydrodataset/
    aqua-fetch versions, git state and timestamps.
-   Release versioning is now enabled for every cloud Zarr dataset wrapper
    (`_use_release_versioning = True`), not only CAMELS-US. The base class
    automatically wraps `cache_attributes_to_zarr`, `cache_timeseries_to_zarr`,
    `cache_stations_to_zarr` and `read_object_ids` so writers take the publish
    lock and install `manifest.json` / component checksums, and station
    listings read the published `basins` coordinate. All constructors accept
    `release`, `read_only`, `storage_options`, `attributes_uri` and
    `timeseries_uri`. Datasets without a `current.json` retain a code-level
    fallback to their legacy flat Zarr stores; the published bucket has since
    been migrated to release stores (CAMELS-US `2026.12.3`, the other 26
    published roots `2026.12.0`), and its legacy flat stores were removed.
    CAMELS-NZ daily (`camels_nz_d`) has no cloud cache yet.
-   Added an optional `stations.zarr` release component for LamaH-CE stream
    topology (`stations` in `manifest.json`, checksums and
    `verify_release()`), and fixed LamaH-CE attributes to share the 859
    timeseries stations instead of the 882-row raw attribute index.
-   Instance-level cloud binding: `open_dataset(..., uri="s3://bucket/prefix")`
    binds the release layout to that root, `storage_options` can override
    bucket/prefix and now forwards all connection options to both s3fs and
    Zarr, and `attributes_uri` / `timeseries_uri` bind exact read-only stores.
-   Release manifests now include `variables` (units, dimensions, standard
    names, sources, missing counts and actual Zarr fill values), `basins.json`
    SHA-256 checksums, `time_axis`, `basin_count`, `git_source`, and can record
    provenance from `HYDRODATASET_GIT_COMMIT` or `_build_info.json`.
-   Release manifests now include `checksum.components` with full
    `sha256-tree-v1` checksums over every Zarr object. Object-level sidecars
    are written as `checksums.<kind>.json`, and `ds.verify_release()` verifies
    trees, sidecars, `basins.json` and manifest fields, raising
    `ReleaseIntegrityError` on mismatch.
-   Release publication separates **build**, **seal** and **promote**. A final
    release id is reserved with a create-only object before the first write;
    an interrupted final build permanently burns that id, and retries must use
    a new id or a resumable staging build. `ds.staging_publication(id)`,
    `ds.seal_release()`, `ds.promote_release(release_id,
    expected_revision=...)`, `ds.current_revision`, `ds.reserve_release()` and
    `ds.force_unlock_staging(id)` are available to every release-aware cloud
    reader.
-   The current pointer is an append-only commit log under
    `zarr/<dataset>/commits/`. Each promotion creates the next numbered commit
    with an atomic conditional PUT; `current.json` is only a cache of the
    highest commit. `promote_release()` verifies the sealed release, is
    idempotent when the target is already current (including a lost response)
    and raises `ReleaseConflictError` when another publication advanced the
    pointer. There is no dataset pointer lock, so an old process that lost its
    build lock cannot overwrite a newer pointer.
-   Build locks are generation leases under
    `zarr/<dataset>/locks/releases/<release_id>/` and
    `.../locks/staging/<staging_id>/`, created with an atomic conditional PUT
    (S3/MinIO `If-None-Match`, Aliyun OSS `x-oss-forbid-overwrite`). Release
    and administrator revocation are create-only `.released` / `.revoked`
    markers bound to one generation; lock objects are never deleted across
    generations, and revoking one lock cannot touch another release, staging
    or pointer object.

**Improvements**:

-   Release component pointers are recorded only after the corresponding
    writer finishes and its metadata callback runs. A direct final build is
    write-once; staging builds invalidate only the rewritten component's
    completion record. `seal_release()` requires complete components, full
    tree/integrity verification and a successful manifest digest now, so
    checksum-less legacy manifests and tampered trees cannot be sealed or
    promoted. `verify_release()` additionally validates `sealed.json` when a
    release has one; legacy releases without a seal marker remain verifiable
    and readable.
-   Sealing and revocation compete for one create-only lease decision. A seal
    record becomes eligible for promotion when the seal decision wins; a
    pending `sealed.json` without the matching decision is not promotable, and
    lock decision objects must be retained for sealed releases.
    `KeyboardInterrupt` and `SystemExit` during final component writes or
    sealing burn the reserved id. Staging reads require a completed component
    in the same staging manifest. The `current.json` cache uses
    ETag-conditional replacement (`If-Match`/`If-None-Match`) on AWS S3 and
    MinIO and is left unchanged on Alibaba Cloud OSS endpoints, where the
    commit log is authoritative.
-   CAMELS-US was rebuilt from the raw OSS inputs and published as sealed
    release `2027.01.0` (commit revision 1). The earlier `2026.12.3` release
    remains immutable and readable as a legacy unsealed release; strict
    consumers such as HydroSystem should pin `2027.01.0`.
-   Explicit `attributes_uri` / `timeseries_uri` reads now serve
    `read_object_ids()` without requiring a repository-level `current.json`.
    LamaH-CE station topology re-resolves its target after lazy publication
    and is no longer routed to `timeseries_uri`.
-   `read_only=True` is enforced by every `cache_*_to_zarr()` writer via
    `write=True` path resolution; CamelsUs checks the release target before
    reading raw S3 objects and uses create-only Zarr opens (`mode="w-"`).
-   `resolve_data_path` refactored into focused private helpers
    (`_load_registry`, `_lookup_relative_path`, `_resolve_local`,
    `_resolve_cloud`) for better readability and testability.
-   Reader-alias and path-safety validation moved to `_load_registry` so errors
    surface at load time rather than on the first path resolution call.
-   Upgraded `aqua-fetch` dependency to `>=1.2.1`.
-   Fixed streamflow unit metadata from `mm^3/s` to `m^3/s` and corrected
    temperature-unit mojibake (`掳C` → `°C`) across dataset wrappers.
-   Updated dataset defaults for aqua-fetch 1.2.1:
    CAMELS-GB v2, CAMELS-BR 1.2, CAMELS-CL 2022, CAMELS-CH 0.9,
    CAMELS-COL 2026, CAMELS-FI 1.2.0, CAMELS-FR 3.2, CAMELS-IND 2.2,
    CAMELS-LUX 2.1, CAMELS-NZ release 5, and LamaHIce 1.5.
-   Standardized radiation names and units following aqua-fetch 1.2.1:
    `solrad_wm2*` → `swdownrad_wm2*`, `solradnet_wm2*` → `swnetrad_wm2*`,
    and net thermal radiation uses `lwnetrad_wm2*` where applicable.
    Added `SOLAR_RADIATION_DAYLIGHT` and `SOLAR_RADIATION_STD` standard
    variables.
-   Simplified dataset wrappers that duplicated aqua-fetch download or
    reading logic, including CAMELS-CH, CAMELS-BR, CAMELS-IND, CAMELS-NZ,
    and GRDCCaravan. Feature names and units now follow the cleaned names
    returned by aqua-fetch 1.2.1.
-   Fixed cloud/local consistency issues for datasets whose upstream release
    did not change but whose Zarr schema did:
    - GRDCCaravan cloud Zarr now derives `q_cms_obs` from `q_mm_obs` and
      catchment area, matching the local aqua-fetch path; its SWE unit is
      `mm` and pressure unit is `kPa`.
    - BULL and Caravan_DK streamflow is exposed under its raw `streamflow`
      variable with the truthful `mm/day` unit instead of being mislabelled
      as `q_cms_obs` in `m^3/s`; their pressure metadata is `kPa`.
    - LamaHCE converts the `-999` discharge sentinel to NaN in the cloud
      cache and labels pressure as `hPa`.
    - CAMELS-SE and CAMELS-DE standardized names now match the cached
      variables (`airtemp_c_mean`, `water_level_obs`); CAMELS-DE water level is
      labelled `cm`, matching its source documentation.
    - CAMELS-DK converts EPSG:25832 gauge coordinates to WGS84 and `catch_area`
      from m² to km² in both the local attribute cache (now
      `camels_dk_v2_attributes.nc`) and cloud Zarr.
    - EStreams exposes surface pressure as `sp_mean`; HYSETS, EStreams and
      CAMELSH no longer reference stale radiation names in cloud Zarr.
    - CAMELS-PE attributes store missing object values as empty strings, not
      the literal `"nan"`; CAMELS-US vapor pressure is converted from Pa to
      hPa, SWE is labelled `mm`, and its unimplemented `maurer`/`nldas` sources were
      removed.
    - CAMELSH cloud attributes are restricted to the 5767 hourly stations,
      its hourly time axis includes the last 23 hours of 2024-12-31, and its
      chunk size was reduced; HYSETS cloud time series includes all 20 native
      variables again.
-   Resumable cloud time-series writers now add arrays missing from an older
    Zarr store and reset `_progress`, instead of silently leaving the new
    variables absent when using append mode.
-   Fixed the remaining name/unit mismatches found in the unit audit:
    CAMELS-US `vp_hpa` converts Daymet Pa -> hPa in the local, legacy and Zarr
    paths; HYSETS `airpres_hpa` converts source Pa -> hPa in local caches and
    the Zarr writer; CAMELS-FR `q_cms_obs` converts HydroPortail L/s -> m^3/s;
    CAMELS-FI `snowdepth_m` now declares `m` (values were already converted);
    CAMELSH `pet_mm` now declares `mm/h` (NLDAS hourly kg/m^2 is numerically
    equivalent to mm/h). Corresponding local caches were updated/relabelled.
-   `CamelsNz` now defaults to the daily time step (`timestep="D"`); pass
    `timestep="H"` explicitly for hourly data. Cache filenames include the
    time step (`camels_nz_v5_d_*` / `camels_nz_v5_h_*`).
-   Versioned cache filenames were added for several updated datasets
    (CAMELS-BR, CAMELS-CH, CAMELS-CL, CAMELS-COL, CAMELS-FI, CAMELS-FR,
    CAMELS-LUX, CAMELS-NZ) so stale caches from previous dataset releases are not
    silently reused. Delete old local caches and republish cloud Zarr stores
    under a new release id when upgrading; a completed release must not be
    overwritten.
-   Normal non-pinned cloud reads on a dataset without a release pointer may
    still create (or delete and rebuild) a legacy flat Zarr store. An explicit
    `release=...` is a strict read and never generates or deletes data; use
    `read_only=True` for read-only credentials.

## v0.3.1 (dev)

Unreleased; see the entries above for changes accumulated since the last
published release.
