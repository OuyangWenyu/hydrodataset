# Usage Guide

This guide provides comprehensive examples for using hydrodataset in your projects.

## Basic Setup

### Configuration File

First, ensure you have a `hydro_setting.yml` file in your home directory:

**Windows**: `C:\Users\YourUsername\hydro_setting.yml`
**Linux/Mac**: `~/hydro_setting.yml`

```yaml
storage:
  local:
    root: D:/data/hydrodatasets   # root directory that contains all dataset folders
  cache: cache                    # relative to local.root, or an absolute path
```

### Import and Initialize

Use `resolve_data_path` to turn a dataset identifier into an absolute path, then
pass that path to the dataset class:

```python
from hydrodataset import resolve_data_path
from hydrodataset.camels_us import CamelsUs

# Resolve the path from your hydro_setting.yml
data_path = resolve_data_path("camels_us")

# Initialize the dataset
ds = CamelsUs(data_path)
```

`resolve_data_path` reads `storage.local.root` from `~/hydro_setting.yml` and
appends the dataset's registered sub-path automatically.  No need to construct
paths by hand.

## Local vs Cloud Data Access

hydrodataset can read the same datasets from local disk or from cloud object storage (S3-compatible, e.g. Alibaba Cloud OSS). The backend is selected per call with `source="local" | "cloud"`; when omitted, `storage.default_source` in `~/hydro_setting.yml` is used (default: `local`).

Both backends share one configuration file, `~/hydro_setting.yml`:

```yaml
storage:
  default_source: local         # local | cloud — used when `source` is omitted
  local:
    root: D:/data/hydrodatasets # absolute local path; must exist
  cache: data/cache             # optional; relative paths resolve against local.root
  s3:
    bucket: hydrodataset        # required for cloud access
    prefix: ""                  # optional prefix inside the bucket
    endpoint_url: https://oss-cn-beijing.aliyuncs.com
    access_key_id: <your-access-key>
    secret_access_key: <your-secret-key>
```

**Local**

- `resolve_data_path("camels_us", source="local")` returns an absolute local path under `storage.local.root`.
- Readers cache analysis-ready data as NetCDF files (`{dataset}_timeseries.nc`, `{dataset}_attributes.nc`) in the cache directory; missing caches are generated automatically on first read.

**Cloud**

- `resolve_data_path("camels_us", source="cloud")` returns an S3 URI such as `s3://hydrodataset/`.
- All cloud Zarr readers are release-aware and publish immutable releases under `s3://<bucket>/[prefix/]zarr/<dataset>/releases/<release_id>/` with `attributes.zarr`, `timeseries.zarr`, `manifest.json` and `basins.json`, plus an authoritative commit log under `commits/` and an advisory `current.json` cache (maintained on AWS S3/MinIO; left untouched on Alibaba Cloud OSS). Releases are built, sealed through a lease decision (`sealed.json` plus `decision.json`) and promoted in separate steps. LamaH-CE additionally stores its auxiliary stream topology as `stations.zarr`.
- Releases are selected through the highest commit under `commits/` or an explicit `release=...`. In the published bucket all 27 release roots are populated (`camels_us` at `2027.01.0`, sealed and promoted at revision 1; the other 26 roots at `2026.12.0`) and legacy flat stores were removed; the older CAMELS-US `2026.12.x` releases remain readable as legacy unsealed releases. CAMELS-NZ daily (`camels_nz_d`) has no cloud cache yet (only hourly `camels_nz_h` is published). The code retains a legacy flat fallback for repositories whose datasets have no commits or `current.json`.
- For an unpublished dataset, an existing legacy flat store remains readable. If no store exists, a normal non-pinned read enters the cache-generation path; for release-aware readers that path builds a reserved release under the default id in the same process but does not seal or promote it. Use an explicit `release` plus build/seal/promote (or staging) for a release that other processes can read. Once a release pointer exists, a missing release component raises `ReleaseNotReadyError`. A `read_only=True` instance never generates, deletes or overwrites anything.

```python
from hydrodataset import resolve_data_path, open_dataset

# Local
local_uri = resolve_data_path("camels_us", source="local")
ds = open_dataset("camels_us", source="local")

# Cloud
cloud_uri = resolve_data_path("camels_us", source="cloud")
ds_cloud = open_dataset("camels_us", source="cloud")
ts_cloud = ds_cloud.read_ts_xrdataset(
    gage_id_lst=["01013500"],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=["streamflow"],
)
```

### Versioned and strictly read-only cloud reads

Every cloud Zarr wrapper (`CamelsUs`, `CamelsFi`, `CamelsFr`, `Hysets`,
`Camelsh`, `Caravan`, `Estreams`, `LamahCe`, and the other datasets listed
under [Supported Datasets](index.md#supported-datasets)) supports the release layout
agreed in issue #34. A release is identified by an immutable, human-readable
`release_id` (for example `2027.01.0`); software and dataset provenance live
in `manifest.json`:

```text
s3://<bucket>/[prefix/]zarr/<dataset>/
├── current.json                   # advisory cache: {"release_id", "revision"} (AWS/MinIO only)
├── commits/
│   └── 00000000000000000001.json  # authoritative, append-only pointer revisions
├── staging/
│   └── <staging_id>/               # resumable build area
│       ├── manifest.json
│       ├── basins.json
│       ├── attributes.zarr
│       ├── timeseries.zarr
│       └── stations.zarr           # optional (LamaH-CE)
├── releases/
│   └── <release_id>/
│       ├── reserved.json           # create-only id reservation
│       ├── sealed.json             # seal record finalized by the lease decision
│       ├── manifest.json
│       ├── basins.json
│       ├── attributes.zarr
│       ├── timeseries.zarr
│       └── stations.zarr           # optional (LamaH-CE)
└── locks/
    ├── releases/<release_id>/
    │   ├── 00000000000000000001.json            # lease
    │   ├── 00000000000000000001.decision.json   # released/revoked/sealed outcome
    │   └── ...
    └── staging/<staging_id>/...
```

The published bucket currently has 27 release roots: `camels_us` at
`2027.01.0`, and the other 26 published roots at `2026.12.0`. The older
CAMELS-US `2026.12.0`–`2026.12.3` releases predate sealed markers and commit
logs and remain readable only as legacy unsealed releases; HydroSystem's
strict release verifier requires the sealed `2027.01.0` release. CAMELS-NZ daily
(`camels_nz_d`) has no cloud cache yet; only hourly `camels_nz_h` is published.

The highest-numbered commit under `commits/` is authoritative. On AWS S3 and
MinIO, promotion updates the advisory `current.json` cache with a conditional
write so an older revision cannot replace a newer cached revision. For Alibaba
Cloud OSS endpoints the publisher leaves `current.json` untouched, so clients
that only read `current.json` must use the commit log on OSS. Repositories
created before the commit log existed only have `current.json` (without a
`revision` field); they remain readable and are treated as revision `0`.
Production and reproducible runs should pin the release:

```python
from hydrodataset import open_dataset

ds = open_dataset(
    "camels_us",
    source="cloud",
    release="2027.01.0",
    read_only=True,
)

ids = ds.read_object_ids()          # read from the release Zarr coordinate
print(ds.release_id, ds.manifest)   # resolved version and provenance
area = ds.read_attr_xrdataset(gage_id_lst=ids[:5], var_lst=["area"])
ts = ds.read_ts_xrdataset(
    gage_id_lst=ids[:5],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=["streamflow", "precipitation"],
)
```

With `read_only=True` or an explicit `release`, missing Zarr groups raise
`ReleaseNotReadyError`; the reader never falls back to another release, never
downloads raw data and never creates/deletes objects. Station ids are read
from the release's `basin` coordinate, so no raw-directory permission is
needed.

#### Binding an isolated repository

For release-aware readers, the instance `uri` itself binds the bucket and
prefix used by the release layout. Pass `uri=...` to `open_dataset` (or
construct a reader directly) to avoid the global `storage.s3` location:

```python
ds = open_dataset(
    "camels_us",
    source="cloud",
    uri="s3://my-bucket/team-a/exp-1",
    release="2027.01.0",
    read_only=True,
    storage_options={
        "endpoint_url": "https://oss-cn-beijing.aliyuncs.com",
        "access_key_id": "<read-only-key>",
        "secret_access_key": "<read-only-secret>",
    },
)
```

The resulting release path is
`s3://my-bucket/team-a/exp-1/zarr/camels_us/releases/2027.01.0/`. Explicit
`storage_options["bucket"]` / `storage_options["prefix"]` override the URI
binding; otherwise URI > global `storage.s3` configuration. A bound reader
never falls back to the global bucket or another release.

#### Explicit attributes/timeseries locations

If attributes and timeseries already live in caller-managed stores, pass both
locations explicitly. They can be S3 URIs or bound store objects understood by
`xarray.open_zarr`:

```python
ds = open_dataset(
    "camels_us",
    source="cloud",
    attributes_uri="s3://my-bucket/releases/2027.01.0/attributes.zarr",
    timeseries_uri="s3://my-bucket/releases/2027.01.0/timeseries.zarr",
    read_only=True,
)
```

Both arguments must be supplied together. Explicit component locations are
always read-only and never fall back to the release layout, the default
bucket, or a generated cache. They cannot be combined with `release=...`
because the release id would otherwise describe a different root; in this
mode `release_id` and `manifest` are `None`.

#### Error types

Read APIs distinguish the following failure modes:

| Situation | Exception |
|---|---|
| Station is absent from attributes/timeseries | `StationNotFoundError` |
| Variable or source is unknown/absent | `VariableNotFoundError` |
| Local ACL or S3 access denied | `DatasetPermissionError` |
| No current release commit/pointer in strict/read-only mode | `ReleaseNotFoundError` (subclass of `DatasetNotReadyError`) |
| Selected release exists but a component is missing/not ready | `ReleaseNotReadyError` (subclass of `DatasetNotReadyError`) |
| Release manifest/tree/seal checksum mismatch | `ReleaseIntegrityError` |
| A concurrent publication advanced the pointer revision | `ReleaseConflictError` |
| A build lock is held, stale or lost | `ReleaseLockError` |
| Other missing/not-ready caches | `DatasetNotReadyError` |

`StationNotFoundError` and `VariableNotFoundError` also derive from
`ValueError`; `DatasetPermissionError` derives from `PermissionError`; all
derive from `HydroDatasetError`. Missing stations are an error by default
instead of being silently skipped.

To publish a new release explicitly, use a writable instance with an explicit
`release` value. Publication has three separate steps:

1. **Build** — `cache_*_to_zarr()` writes components into the final release
   directory (or into a staging directory). It records only component
   metadata and checksums; it never writes `current.json`. Before the first
   final-directory write the release id is reserved atomically. Final release
   components are write-once, and an interrupted final build permanently burns
   that id; this includes `KeyboardInterrupt` and `SystemExit` after the
   reservation. Use a new release id, or build in staging, to retry.
2. **Seal** — `seal_release()` verifies the complete manifest, component
   checksums/sidecars and `basins.json`, writes a pending `sealed.json` bound
   to the lease generation/token, and commits the generation's decision.
   Sealing and revocation compete to create that single decision object: if
   revocation wins, the final id is burned and the pending seal is not
   promotable; if sealing wins, a later revocation cannot replace the
   decision. A release becomes eligible for promotion only once the seal
   decision exists, even if the original publisher exits before receiving its
   response.
3. **Promote** — `promote_release()` appends an immutable commit object with a
   create-only conditional PUT on `commits/`. The commit sequence is the
   authoritative current pointer. On AWS S3/MinIO it also advances
   `current.json` with an ETag-conditional write; on OSS `current.json` is left
   untouched and consumers must read the commit log.

```python
ds = open_dataset("camels_fr", source="cloud", release="2026.12.1")
expected = ds.current_revision
with ds.publish_lock():
    ds.cache_timeseries_to_zarr()
    ds.cache_attributes_to_zarr()
    ds.seal_release()
ds.promote_release("2026.12.1", expected_revision=expected)
```

Sealing does not change the current release. The current pointer moves only
when `promote_release()` succeeds. Callers must pass the revision they
observed (`expected_revision=ds.current_revision`). If another publisher
advanced the pointer first, promotion raises `ReleaseConflictError` and leaves
the newer pointer intact. If the target is already current — including after a
lost response where the commit succeeded — promotion returns an idempotent
success with `already_current=True`. A retry after a failed `current.json`
cache write also succeeds because the commit is authoritative.

`sealed.json` alone is not proof of a sealed release: it is a pending seal
record. `read_sealed_marker()` and `promote_release()` accept it only when the
matching generation decision has outcome `sealed`. The decision objects under
`locks/` are therefore part of the seal record and must be retained for as long
as the release may be promoted.

### Resumable staging builds

Use a staging id when a build may be interrupted and resumed:

```python
ds = open_dataset("camels_fr", source="cloud", release="2026.12.1")
with ds.staging_publication("build-2026-12-01"):
    ds.cache_timeseries_to_zarr()
    ds.cache_attributes_to_zarr()

# A later process may resume the same staging id. Re-entering a staging
# component writer invalidates that staging component's old completion record
# before overwriting its store.
resumed = open_dataset("camels_fr", source="cloud", release="2026.12.1")
with resumed.staging_publication("build-2026-12-01"):
    resumed.cache_attributes_to_zarr()

sealed = resumed.seal_release("2026.12.1", staging_id="build-2026-12-01")
resumed.promote_release("2026.12.1", expected_revision=resumed.current_revision)
```

Staging writers read dependencies from completed components recorded in the same
staging manifest. An interrupted component must finish before a dependent writer
can read it; a staging Zarr directory without a manifest completion record
raises `ReleaseNotReadyError` and is never read from the final release or a
legacy flat store. Staging builds never move `current.json`. Sealing copies the verified staging
tree into a freshly reserved final directory (server-side copy on object
stores), verifies the final tree and commits the seal decision. If the intended
final id was already burned, open a new instance with a fresh release id and
seal the same staging id; the copied manifest is rewritten to the new final
id before verification. A failed final seal burns only that final id; the
staging tree remains intact.

An explicit `release` makes reads strict; the explicit `cache_*_to_zarr()`
call remains the writer action, runs only on a writable instance and is
rejected for a sealed release or an already-recorded final component.

Some attribute builders derive `p_mean` from the precipitation timeseries;
`GrdcCaravan`'s timeseries writer reads attributes. While a new release is
being built, those cross-component reads resolve against the build target:
staging builds read the same staging directory and do not fall back to the
final release or a legacy flat store. Direct final builds may fall back to a
legacy flat store only if one still exists. The published bucket no longer has
flat stores, so publish in the safe order: `cache_timeseries_to_zarr()` before
`cache_attributes_to_zarr()`; for `LamahCe` publish `cache_stations_to_zarr()`
first, and for `GrdcCaravan` publish `cache_attributes_to_zarr()` first.

`manifest.json` records `dataset`, `release_id`, `upstream_version`,
`schema_version`, `hydrodataset_version`, `aqua_fetch_version`, `git_commit`,
`git_dirty`, `git_source`, `created_at`, `attributes`, `timeseries`, `stations`,
`basin_index`, `basin_count`, `variables`, `time_axis` and `checksum`.
`variables` lists each stored variable's dtype, dimensions, units,
standard names and source entries, plus missing-value count/fraction and the
actual Zarr fill value; `time_axis` records start/end, length and step;
`checksum` contains the SHA-256 of `basins.json` and a `components` block
with each Zarr store's full object-tree checksum and sidecar metadata.
`basins.json` is the station index. A component pointer (`attributes`,
`timeseries`, `stations`) is written only after that component's writer
finished and its metadata callback ran; an interrupted writer that left only
`.zgroup` is never sealed or promoted, and `verify_release()` rejects
incomplete releases. Final component stores are write-once; only staging
components may be rewritten. If no current release exists and `release` is
omitted, the first publication uses the current UTC month as `YYYY.MM.0`
(override with `HYDRODATASET_RELEASE_ID`); republishing once a current release
exists requires passing an explicit release id.

When publishing from a source archive without `.git`, set
`HYDRODATASET_GIT_COMMIT` (and optionally `HYDRODATASET_GIT_DIRTY=0|1`) before
writing the release, or provide a packaged `_build_info.json` /
`HYDRODATASET_BUILD_INFO` file, so the manifest records the actual revision
instead of `null`.

### Full Zarr object-tree checksums

Publishing a release computes a deterministic `sha256-tree-v1` digest over
**every stored object** in `attributes.zarr` and `timeseries.zarr` (metadata
and data chunks). Per-object `{path, size, sha256}` entries are written to
`checksums.attributes.json` / `checksums.timeseries.json`; `manifest.json`
records each component's tree digest, object count, total size, sidecar file
name and sidecar SHA-256:

```json
"checksum": {
  "algorithm": "sha256",
  "basins": "<sha256 of basins.json>",
  "components": {
    "attributes": {
      "algorithm": "sha256-tree-v1",
      "value": "sha256:<tree digest>",
      "object_count": 183,
      "size_bytes": 123456,
      "checksums_file": "checksums.attributes.json",
      "checksums_sha256": "sha256:<sha256 of sidecar>"
    },
    "timeseries": { "...": "..." }
  }
}
```

Verify a release explicitly (this recomputes the full tree and can be slow):

```python
ds = open_dataset(
    "camels_us",
    source="cloud",
    release="2027.01.0",
    read_only=True,
)
report = ds.verify_release()
print(report["verified"], report["components"])
```

The verifier checks both stores, their sidecars, `basins.json`, and the
manifest fields. When a seal marker is present, its matching lease decision is
validated as well; a pending `sealed.json` without the winning decision is
reported as not sealed. Any mismatch raises `ReleaseIntegrityError`. Manifests
published before tree checksums were introduced do not contain the
`checksum.components` block and cannot be verified with this method; publish a
new release to get full verification metadata.

### Build locks and pointer commits

Build locks live outside the release and staging trees:

```text
zarr/<dataset>/locks/releases/<release_id>/00000000000000000001.json
zarr/<dataset>/locks/releases/<release_id>/00000000000000000001.decision.json
zarr/<dataset>/locks/releases/<release_id>/00000000000000000001.released.json
zarr/<dataset>/locks/releases/<release_id>/00000000000000000001.revoked.json
zarr/<dataset>/locks/staging/<staging_id>/...
```

Each acquisition creates an immutable generation lease with an atomic
conditional PUT (AWS S3/MinIO `If-None-Match: *`, Alibaba Cloud OSS
`x-oss-forbid-overwrite: true`), so two publishers cannot hold the same build
lock at the same time. Sealing, release and revocation compete for one
create-only `.decision.json` object per generation. The winning decision ends
that lease. Release and revocation also record `.released` and `.revoked`
markers for diagnostics; sealing records the winning outcome in the decision and
uses the pending `sealed.json` plus that decision as the release seal.

`cache_attributes_to_zarr()` and `cache_timeseries_to_zarr()` acquire the lock
automatically. To keep a multi-step publication under one lock, wrap the whole
build and seal:

```python
ds = open_dataset("camels_fr", source="cloud", release="2026.12.1")
with ds.publish_lock(ttl_seconds=3600, timeout=0):
    ds.cache_timeseries_to_zarr()
    ds.cache_attributes_to_zarr()
    ds.seal_release()
```

- `timeout` controls how long to wait for an existing lock; `0` fails fast.
- The lease payload records owner, token, generation, acquisition time and
  expiry.
- If a process crashes, a later publisher sees a stale lock and raises
  `ReleaseLockError`. After confirming no publisher is still running, an
  administrator must revoke only the specified lock:

```python
ds.force_unlock_release("2026.12.4")     # one release build lock
ds.force_unlock_staging("build-2026-12-01")  # one staging build lock
```

- Revocation targets the generation inspected by the admin call and never
  touches another release lock, another staging lock, or a newer generation.
  There is no dataset pointer lock: the current pointer is changed only by
  append-only commit CAS, so an old process cannot overwrite a newer commit
  even if its build lock expired or was taken over. If a seal decision has
  already won, `force_unlock_release()`/`force_unlock_staging()` cannot revoke
  that decision.
- `seal_release()` revalidates the exact lease generation before preparing
  `sealed.json` and again before committing the generation decision. If the
  lock was revoked or taken over during verification, sealing raises
  `ReleaseLockError` and the final id is burned. A pending `sealed.json` without
  the matching `sealed` decision is not promotable; `promote_release()` rejects
  burned releases.
- On AWS S3 and MinIO, `promote_release()` updates the advisory `current.json`
  cache with `If-Match` (or `If-None-Match: *` when it is absent) and retries
  on a 412/409 ETag conflict. On Alibaba Cloud OSS it leaves `current.json`
  untouched; authoritative reads use the highest commit. `current.json` is
  never used as authority once any commit object exists.
- `publish_lock` is available for every release-aware cloud reader. Readers
  and `promote_release()` never need a build lock; `seal_release()` uses the
  same build lock as the writers (or reuses an outer `publish_lock`). Normal
  single-publisher workflows are safe without manual lock handling because the
  cache writers and `seal_release()` acquire it themselves.

## Release-aware cloud Zarr layout

The release helpers live in `hydrodataset.configs.release`. The base
`HydroDataset` exposes `release_id` and `manifest` properties and accepts
`release`, `read_only` and optional `storage_options` (S3 connection/bucket
settings), `uri` binding and explicit `attributes_uri` / `timeseries_uri`
locations. Every cloud Zarr wrapper sets `_use_release_versioning = True`.
The base class automatically wraps its `cache_attributes_to_zarr`,
`cache_timeseries_to_zarr`, `cache_stations_to_zarr` and `read_object_ids`
methods: writers acquire the build lock, reserve the final id when needed and
install manifest/checksum metadata, while `seal_release()` and
`promote_release()` implement the seal decision and pointer steps.
`promote_release()` appends an immutable commit and updates the advisory
`current.json` cache only on AWS S3/MinIO; OSS consumers read the commit log.
The base also
exposes `current_revision` (the authoritative commit revision) and legacy
`release_id` / `manifest` properties; station listings prefer the release Zarr
coordinate. Legacy flat Zarr paths also respect the bound prefix
(`s3://<bucket>/<prefix>/zarr/...`) and remain a code-level fallback for
repositories whose datasets have no commits or `current.json`; they were removed from the
published bucket.

The CLI exposes the same `--source` switch:

```bash
hydrodataset config                          # show effective config (secrets masked)
hydrodataset resolve camels_us --source local
hydrodataset resolve camels_us --source cloud
hydrodataset info camels_us --source cloud
```

> **Note**: `storage.s3.*` contains credentials — never commit it to a repository.

!!! warning "Non-pinned reads on unpublished datasets can write to OSS"
    A dataset without an existing release pointer can write during a normal
    non-pinned cloud read. For release-aware readers, cache generation builds a
    reserved release under the default release id in the current process but
    does not seal or promote it; other processes will not see it as current
    until explicit `seal_release()`/`promote_release()` (or a staging build)
    publishes it. This is independent of the wrapper's `download` flag. Use
    writable credentials for cache generation or pre-build the stores. An
    explicit `release` is strict even without `read_only=True`; combining it
    with `read_only=True` is recommended for all read-only credentials.

### Selected dataset versions and time scales

The wrappers follow the default dataset releases in aqua-fetch 1.2.1. The
table below lists representative wrappers, including the multi-scale ones; see
the README [Supported Datasets](index.md#supported-datasets) table for all 27
datasets.

| Dataset | Version | Time scales |
|---|---|---|
| CAMELS-GB | v2 | `D`, `H` |
| CAMELS-BR | 1.2 | `D` |
| CAMELS-CL | 2022 | `D` |
| CAMELS-CH | 0.9 | `D`, `H` |
| CAMELS-COL | 2026 | `D` |
| CAMELS-DE | 1.1 | `D`, `H` |
| CAMELS-FI | 1.2.0 | `D` |
| CAMELS-FR | 3.2 | `D` |
| CAMELS-IND | 2.2 | `D` |
| CAMELS-LUX | 2.1 | `D`, `H`, `15Min` |
| CAMELS-NZ | release 5 | `D`, `H` |
| CAMELS-US | v1.2 | `D` |
| CAMELSH | 6+3+2 | `H` |
| CAMELSH-KR | 1 | `H` |
| LamaH-CE | 1.0 | `D`, `H` |
| LamaHIce | 1.5 | `D`, `H` |

Only `CamelsNz` currently exposes a `timestep` constructor argument in
`hydrodataset`:

```python
ds_daily = CamelsNz(data_path)                  # default: "D"
ds_hourly = CamelsNz(data_path, timestep="H")   # explicit hourly request
```

For datasets whose native aqua-fetch class supports a `timestep` parameter but
the hydrodataset wrapper does not expose one yet, the wrapper uses its current
default time scale. Use the native aqua-fetch class directly if you need
another time scale before wrapper-level support is added.

### After upgrading from an older release

Dataset versions and variable names changed in aqua-fetch 1.2.1. Caches built
by an older release are not automatically invalidated for every dataset:

- delete the old local `*_attributes.nc` / `*_timeseries.nc` caches if the
  dataset version or schema changed;
- datasets with versioned cache names (for example CAMELS-CH
  `camels_ch_v0.9_*` or CAMELS-NZ `camels_nz_v5_d_*`) use a new cache file
  automatically, while older caches remain on disk until removed;
- republish affected cloud caches under a new release id, seal and promote the
  new release, then run `verify_release()`; do not overwrite a sealed release.
  Keep the old raw data until the new release is checked.

## Exploring Available Data

### Check Available Features

```python
# List all static (attribute) features
print("Static features:")
print(ds.available_static_features)

# List all dynamic (timeseries) features
print("Dynamic features:")
print(ds.available_dynamic_features)
```

### Get Basin/Station IDs

```python
# Get all available basin IDs
basin_ids = ds.read_object_ids()
print(f"Total basins: {len(basin_ids)}")
print(f"First 5 basins: {basin_ids[:5]}")
```

## Reading Data

### Read Static Attributes

Static attributes are catchment characteristics that don't change over time:

```python
# Read specific attributes for selected basins
attr_data = ds.read_attr_xrdataset(
    gage_id_lst=["01013500", "01022500"],  # Basin IDs
    var_lst=["area", "p_mean", "elev_mean"]  # Attribute names
)

print(attr_data)
# Output is an xarray.Dataset with dimensions [basin, variable]
```

### Read Timeseries Data

Timeseries data includes streamflow, precipitation, temperature, etc.:

```python
# Read timeseries for specific basins and time period
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=["01013500", "01022500"],
    t_range=["1990-01-01", "1995-12-31"],  # Start and end dates
    var_lst=["streamflow", "precipitation", "temperature_max", "temperature_min"]
)

print(ts_data)
# Output is an xarray.Dataset with dimensions [basin, time, variable]
```

## Advanced Usage

### Using Multiple Data Sources

Some datasets provide the same variable from different sources:

```python
from hydrodataset.camels_aus import CamelsAus

ds_aus = CamelsAus(data_path)

# Use default streamflow source (BOM)
ts_data_bom = ds_aus.read_ts_xrdataset(
    gage_id_lst=["A4260522"],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=["streamflow"]  # Uses default source
)

# Explicitly specify GR4J model output
ts_data_gr4j = ds_aus.read_ts_xrdataset(
    gage_id_lst=["A4260522"],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=["streamflow"],
    sources={"streamflow": "gr4j"}  # Explicit source selection
)
```

### Reading All Basins

```python
# Read all available basins
all_basin_ids = ds.read_object_ids()

# Read attributes for all basins
all_attrs = ds.read_attr_xrdataset(
    gage_id_lst=all_basin_ids,
    var_lst=["area", "p_mean"]
)
```

### Selective Basin Filtering

```python
import numpy as np

# Get all basins
all_basins = ds.read_object_ids()

# Read areas for all basins
areas = ds.read_attr_xrdataset(
    gage_id_lst=all_basins,
    var_lst=["area"]
)

# Filter basins by area (e.g., > 1000 km²)
large_basins = all_basins[areas['area'].values > 1000]

# Read timeseries only for large basins
ts_large = ds.read_ts_xrdataset(
    gage_id_lst=large_basins.tolist(),
    t_range=["1990-01-01", "2000-12-31"],
    var_lst=["streamflow"]
)
```

## Working with xarray Datasets

hydrodataset returns data as `xarray.Dataset` objects, which provide powerful data manipulation capabilities:

### Basic Operations

```python
# Select specific basin
basin_data = ts_data.sel(basin="01013500")

# Select time range
period_data = ts_data.sel(time=slice("1992-01-01", "1993-12-31"))

# Access specific variable
streamflow = ts_data["streamflow"]

# Convert to numpy array
streamflow_array = streamflow.values

# Convert to pandas DataFrame
streamflow_df = streamflow.to_dataframe()
```

### Computations

```python
# Calculate mean streamflow for each basin
mean_flow = ts_data["streamflow"].mean(dim="time")

# Calculate annual maximum streamflow
annual_max = ts_data["streamflow"].resample(time="1Y").max()

# Correlation between variables
import xarray as xr
correlation = xr.corr(
    ts_data["streamflow"],
    ts_data["precipitation"],
    dim="time"
)
```

## Integration with Deep Learning

### Converting to NumPy/PyTorch

```python
import torch
import numpy as np

# Get timeseries data
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:10],
    t_range=["1990-01-01", "2000-12-31"],
    var_lst=["streamflow", "precipitation", "temperature_max", "temperature_min"]
)

# Convert to numpy
data_np = ts_data.to_array().values  # Shape: (variables, basins, time)

# Convert to PyTorch tensor
data_tensor = torch.from_numpy(data_np).float()

# Reshape for deep learning (e.g., [batch, time, features])
data_dl = data_tensor.permute(1, 2, 0)  # [basins, time, variables]
```

### Creating Training/Test Splits

```python
# Split by time
train_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids,
    t_range=["1990-01-01", "2005-12-31"],  # Training period
    var_lst=["streamflow", "precipitation"]
)

test_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids,
    t_range=["2006-01-01", "2010-12-31"],  # Test period
    var_lst=["streamflow", "precipitation"]
)
```

## Working Across Multiple Datasets

```python
from hydrodataset.camels_us import CamelsUs
from hydrodataset.camels_aus import CamelsAus

# Initialize multiple datasets
ds_us = CamelsUs(data_path)
ds_aus = CamelsAus(data_path)

# Read the same variables from different datasets using standardized names
us_data = ds_us.read_ts_xrdataset(
    gage_id_lst=["01013500"],
    t_range=["1990-01-01", "2000-12-31"],
    var_lst=["streamflow", "precipitation"]
)

aus_data = ds_aus.read_ts_xrdataset(
    gage_id_lst=["A4260522"],
    t_range=["1990-01-01", "2000-12-31"],
    var_lst=["streamflow", "precipitation"]  # Same variable names!
)
```

## Cache Management

### Understanding the Cache

hydrodataset caches processed data as NetCDF files for faster subsequent access:

```python
# First access: slow (processes raw data and creates cache)
ts_data = ds.read_ts_xrdataset(...)  # May take minutes

# Subsequent access: fast (reads from .nc cache)
ts_data = ds.read_ts_xrdataset(...)  # Instant!
```

With `source="cloud"`, analysis-ready data is stored as release-versioned Zarr
on OSS. In the published bucket all 27 release roots are populated
(`camels_us` at `2027.01.0`, the other 26 roots at `2026.12.0`) and legacy flat
stores were removed; CAMELS-NZ daily (`camels_nz_d`) has no cloud cache yet.
The code retains a legacy flat fallback for repositories whose datasets have
no commits or `current.json`; for such unpublished datasets a normal
non-pinned read may trigger cache generation. For release-aware readers that
creates a reserved release in the current process without sealing or promoting
it; a version-pinned/read-only instance never generates anything.

### Cloud Zarr Caches

When `source="cloud"`, analysis-ready data is cached as Zarr stores on the bucket:

```
s3://<bucket>/[prefix/]zarr/<dataset>/
├── current.json
├── commits/<revision>.json
├── staging/<staging_id>/          # resumable build area
├── releases/<release_id>/
│   ├── reserved.json
│   ├── sealed.json                # pending seal record
│   ├── manifest.json
│   ├── basins.json
│   ├── attributes.zarr
│   ├── timeseries.zarr
│   └── stations.zarr              # optional (LamaH-CE)
└── locks/                         # leases, decisions and diagnostics
```

The highest commit under `commits/` selects the default release, and
`current.json` caches it on AWS S3/MinIO (OSS leaves it untouched); an explicit
`release=...` pins an immutable one.
Release stores are built by the cache writers, sealed with `seal_release()`
and made current with `promote_release()` (see [Versioned and strictly
read-only cloud
reads](#versioned-and-strictly-read-only-cloud-reads)). Legacy flat stores
`zarr/{dataset}_{attributes,timeseries}.zarr` are only a code-level fallback
for repositories whose datasets have no `current.json`; they were removed from
the published `hydrodataset` bucket.

#### The `cache_*_to_zarr` methods

Every dataset reader implements two methods that build these caches from the
raw data; LamaH-CE also implements a third for its stream topology:

- `cache_attributes_to_zarr()` — builds the static-attribute Zarr store
- `cache_timeseries_to_zarr()` — builds the timeseries Zarr store
- `cache_stations_to_zarr()` — builds LamaH-CE's `stations.zarr`

You normally do not call them yourself: a non-pinned first cloud read on a
dataset without a current release generates the cache automatically. In the
published bucket all published roots already have releases, so to refresh
data you must publish a new immutable release id (CAMELS-NZ daily still has no
cloud cache). Calling the writers with an explicit `release` is useful for
**pre-generating** that release (e.g. on a cloud VM):

```python
from hydrodataset import open_dataset

ds = open_dataset("bull", source="cloud", release="2026.12.1")

# Pre-generate the next release before it becomes current
ds.cache_timeseries_to_zarr(batch_size=50)   # batch to bound memory
ds.cache_attributes_to_zarr()
```

For large datasets, `cache_timeseries_to_zarr` on several readers accepts a
`batch_size` argument that processes stations in batches to bound memory usage:

| Dataset | `batch_size` default |
|---------|----------------------|
| `bull` | 50 |
| `caravan_dk` | 60 |
| `grdc_caravan` | 200 |
| `hysets` | 200 |
| `caravan` | 300 |
| `estreams` | 500 |
| `camelsh` | 1200 |

All other datasets (the CAMELS series, LamaH, Simbi, …) write the full
timeseries cache in one pass and take no `batch_size` argument.

Once published, `read_ts_xrdataset` / `read_attr_xrdataset` read directly from
the release selected by the highest commit (cached in `current.json` on AWS
S3/MinIO) or by `release=...`. A sealed release is never silently overwritten;
publish a new release id to refresh the data.

#### Cloud configuration

Cloud access requires a `storage.s3` block in `~/hydro_setting.yml`
(`bucket`, `endpoint_url`, `access_key_id`, `secret_access_key`); see the
[Local vs Cloud Data Access](index.md#local-vs-cloud-data-access) section of
the README for the full configuration format.

### Regenerating Cache

If you need to regenerate the cache (e.g., after data updates):

```bash
# Navigate to cache directory (from hydro_setting.yml)
cd ~/data/cache

# Remove cache files for CAMELS-US
rm camels_us_timeseries.nc
rm camels_us_attributes.nc

# Next Python access will regenerate the cache
```

For cloud releases, never delete or overwrite a component of a published
release to force a rebuild. Publish a new release id instead:

```python
ds = open_dataset("camels_fr", source="cloud", release="2026.12.1")
ds.cache_timeseries_to_zarr()
ds.cache_attributes_to_zarr()
```

The new release becomes `current` only after both required components are
published, and `ds.verify_release()` can be used to validate it.

## Best Practices

### 1. Start Small, Scale Up

```python
# Test with few basins first
test_basins = basin_ids[:5]
test_data = ds.read_ts_xrdataset(
    gage_id_lst=test_basins,
    t_range=["2000-01-01", "2000-12-31"],
    var_lst=["streamflow"]
)

# Once working, scale to full dataset
```

### 2. Check Data Availability

```python
# Always check what's available before requesting
print(ds.available_dynamic_features)
print(ds.available_static_features)

# Check default time range
print(ds.default_t_range)
```

### 3. Handle Missing Data

```python
# Check for NaN values
has_nan = ts_data["streamflow"].isnull().any()

# Fill or drop NaN values
filled_data = ts_data.fillna(0)
dropped_data = ts_data.dropna(dim="time")
```

## Next Steps

- Explore the [API Reference](api/hydrodataset.md) for detailed method documentation
- Check the [FAQ](faq.md) for common questions and troubleshooting
- See [examples](https://github.com/OuyangWenyu/hydrodataset/tree/main/examples) in the repository
- Integrate with [torchhydro](https://github.com/OuyangWenyu/torchhydro) for deep learning workflows
