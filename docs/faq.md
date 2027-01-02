# FAQ

## General Questions

### What is hydrodataset?

hydrodataset is a Python package that provides a unified API for accessing 27 hydrological datasets. It serves as a data-adapting layer on top of AquaFetch, standardizing diverse datasets into a consistent NetCDF format optimized for deep learning workflows.

### How is hydrodataset different from AquaFetch?

- **AquaFetch**: Handles downloading and reading raw data from public hydrological datasets
- **hydrodataset**: Takes AquaFetch data and standardizes it into a consistent format with unified variable names, NetCDF caching, and ML-ready outputs

Think of AquaFetch as the data fetcher and hydrodataset as the data standardizer.

### Which Python versions are supported?

hydrodataset requires Python 3.10 or higher.

## Installation & Setup

### Where should I create the `hydro_setting.yml` file?

The `hydro_setting.yml` file should be placed in your **home directory** (`~/hydro_setting.yml`):
- **Windows**: `C:\Users\YourUsername\hydro_setting.yml`
- **Linux/Mac**: `/home/username/hydro_setting.yml` or `~/hydro_setting.yml`

A project-level `.hydro_setting.yml` in the project root is also supported and
overrides user-level settings.

### What should be in `hydro_setting.yml`?

```yaml
storage:
  default_source: local          # local | cloud — used when `source` is omitted
  local:
    root: D:/data/hydrodatasets  # Your root data directory (absolute path)
  cache: data/cache              # optional; relative to local.root
  s3:                            # optional — only needed for cloud access
    bucket: hydrodataset
    prefix: ""
    endpoint_url: https://oss-cn-beijing.aliyuncs.com
    access_key_id: <your-access-key>
    secret_access_key: <your-secret-key>
```

Adjust paths according to your system and preferences.

### I'm getting an error about missing `hydro_setting.yml`. What should I do?

1. Create the file in your home directory (see above)
2. Ensure the paths in the file exist and are writable
3. Use absolute paths or proper forward slashes on Windows

## Data Access

### How do I know which datasets are available?

Check the [Supported Datasets](https://github.com/OuyangWenyu/hydrodataset#supported-datasets) section in the README or browse the [API documentation](https://OuyangWenyu.github.io/hydrodataset/api/hydrodataset/).

### What are standardized variable names?

Standardized variable names allow you to request the same type of data across different datasets using a common name:
- `streamflow` - works for CAMELS-US, CAMELS-AUS, etc.
- `precipitation` - consistent across all datasets
- `temperature_max` / `temperature_min` - temperature extremes

This eliminates the need to learn each dataset's specific naming conventions.

### How do I see what variables are available for a dataset?

```python
from hydrodataset.camels_us import CamelsUs
ds = CamelsUs(data_path)

print(ds.available_static_features)   # Static attributes
print(ds.available_dynamic_features)  # Timeseries variables
```

## Caching & Performance

### Where are the NetCDF cache files stored?

Cache files are stored in the `cache` directory specified in your `hydro_setting.yml`:
```
{cache_directory}/{dataset}_timeseries.nc
{cache_directory}/{dataset}_attributes.nc
```

Newer dataset wrappers may add a version or time-step token to the name, for
example `camels_ch_v0.9_attributes.nc`, `camels_lux_v2.1_timeseries.nc`, or
`camels_nz_v5_d_timeseries.nc`. Check the files in your cache directory rather
than assuming the plain `{dataset}_*` pattern.

### The first data access is slow. Is this normal?

Yes! The first access:
1. Fetches raw data via AquaFetch
2. Standardizes variable names and units
3. Saves to NetCDF cache files

All subsequent reads are instant as they load from the fast `.nc` cache.

### How do I regenerate the cache?

Simply delete the corresponding `.nc` files in your cache directory:
```bash
# Delete cache for CAMELS-US
rm ~/data/cache/camels_us_timeseries.nc
rm ~/data/cache/camels_us_attributes.nc
```

Next access will regenerate the cache.

### Do I need to delete caches after upgrading aqua-fetch or hydrodataset?

Yes, when the dataset version or feature schema changed. Old caches are not
invalidated automatically for every dataset, so they can silently return old
feature names, units, values, or time ranges. Delete the relevant local
`*_attributes.nc` and `*_timeseries.nc` caches after upgrading, or use the
versioned filenames introduced for updated datasets. Cloud Zarr caches must be
republished under a new release id from the new raw data; do not overwrite a
sealed release. Seal and promote the new release, then run `verify_release()`
after publishing.

## Cloud Access

### How do I read data from the cloud (OSS/S3)?

1. Add the `storage.s3` block to `~/hydro_setting.yml` (bucket, endpoint, access key).
2. Pass `source="cloud"` to `resolve_data_path` / `open_dataset`, or use the CLI with `--source cloud`:

```python
from hydrodataset import open_dataset

ds = open_dataset("camels_us", source="cloud")
ts = ds.read_ts_xrdataset(gage_id_lst=["01013500"], var_lst=["streamflow"])
```

```bash
hydrodataset resolve camels_us --source cloud
```

### Where are the cloud Zarr caches stored?

With `source="cloud"`, analysis-ready data is cached as release-versioned Zarr
stores on the bucket:

```
s3://<bucket>/[prefix/]zarr/<dataset>/
├── current.json
├── commits/<revision>.json          # authoritative pointer revisions
├── staging/<staging_id>/            # resumable build area
├── releases/<release_id>/
│   ├── reserved.json                # create-only id reservation
│   ├── sealed.json                  # pending seal record finalized by decision
│   ├── attributes.zarr
│   ├── timeseries.zarr
│   ├── stations.zarr                # optional, LamaH-CE
│   ├── manifest.json
│   └── basins.json
└── locks/                           # leases, decisions and diagnostics
```

The release layout records provenance and full object-tree checksums in
`manifest.json` and is selected with `release=...` or the highest commit under
`commits/`. `current.json` is only a cache of that commit: it is updated with
ETag-conditional writes on AWS S3/MinIO and left untouched on Alibaba Cloud
OSS, where consumers must read the commit log. Legacy flat stores
(`zarr/{dataset}_timeseries.zarr` / `..._attributes.zarr`) remain a code-level
fallback only when a dataset has neither commits nor a `current.json` yet. In the published
`hydrodataset` bucket, legacy flat stores were removed and 27 release roots are
available (`camels_us` at `2027.01.0`, sealed and promoted at revision 1; the
other 26 at `2026.12.0`). The older CAMELS-US `2026.12.x` releases remain
readable as legacy unsealed releases; HydroSystem's strict release verifier
requires the sealed `2027.01.0` release. CAMELS-NZ daily (`camels_nz_d`) has no
cloud cache yet (only hourly `camels_nz_h` is published).

### Can I use cloud reads with a read-only OSS account?

Use an explicit release and `read_only=True`:

```python
ds = open_dataset(
    "camels_us", source="cloud", release="2027.01.0", read_only=True
)
```

In this mode a missing Zarr group raises `ReleaseNotReadyError`; station ids
come from the release Zarr and no download, generation, deletion or fallback
to another release is performed. An explicit `release` is already a strict
read; adding `read_only=True` is recommended. To bind an isolated bucket/prefix
or caller-managed stores, pass `uri=...` and/or
`attributes_uri=...` / `timeseries_uri=...` (both component URIs together);
these never fall back to the global bucket. Missing station, variable,
permission and readiness failures raise `StationNotFoundError`,
`VariableNotFoundError`, `DatasetPermissionError` and
`DatasetNotReadyError` respectively.

All cloud Zarr readers expose `release` and `read_only`. For a dataset without
commits or `current.json`, existing legacy flat stores remain readable; a
normal non-pinned read that finds no store enters the cache-generation path.
For release-aware readers that path builds a reserved release under the default
id in the same process but does not seal or promote it; use explicit
`release` + `seal_release()`/`promote_release()` (or staging) to publish it for
other processes. Once a release pointer exists, a missing release component is
an error rather than an implicit regeneration. Use writable credentials when
publishing or pre-build the store.

### How do I verify a release wasn't altered?

New releases carry a full `sha256-tree-v1` checksum for every object in both
Zarr stores, with per-object sidecars (`checksums.attributes.json`,
`checksums.timeseries.json`; LamaH-CE also has `checksums.stations.json`).
Verify explicitly with:

```python
ds = open_dataset(
    "camels_us", source="cloud", release="2027.01.0", read_only=True
)
report = ds.verify_release()
```

This recomputes the object trees and checks the sidecars, `basins.json` and
manifest; a mismatch raises `ReleaseIntegrityError`. When a seal marker is
present, its matching lease decision is required as well; `sealed.json` without
the winning `sealed` decision is only a pending seal record and is not
promotable. Releases published before this metadata was added do not have
`checksum.components`; publish a new release to get verifiable checksums.

### Can two publishers write the same release at once?

No. A build acquires a generation lease under
`locks/releases/<release_id>/` (or `locks/staging/<staging_id>/`) with an
atomic conditional PUT (S3/MinIO or Aliyun OSS). `cache_*_to_zarr()` acquire it
automatically; wrap the build, `seal_release()` and promote sequence in
`with ds.publish_lock():` to hold one lock across the whole build. A crashed
publisher leaves a lease that must be revoked explicitly with
`ds.force_unlock_release(release_id)` (or `force_unlock_staging(staging_id)`)
after confirming no publisher is still running. Release, revocation and sealing
compete for one create-only decision object per generation; only the winner
ends that lease. Revocation is bound to the inspected generation and never
touches another release/staging lock. If a seal decision has already won,
`force_unlock_*` cannot revoke it.

`current.json` has no lock: `promote_release()` appends an immutable commit
with create-only CAS and, on AWS S3/MinIO, advances the cache with an
ETag-conditional write; on OSS the cache is left untouched. A stale process can
only attempt the next revision; because that object already exists, it receives
`ReleaseConflictError` instead of overwriting the newer current release.

### The first cloud read is slow. Is this normal?

Published releases are pre-built, so a read does not regenerate the cache; the
first read still fetches metadata and needed data chunks from OSS, which can
take longer than later reads. Only a dataset without a release pointer may
enter the cache-generation path on a non-pinned first read; for release-aware
readers this creates a reserved, unsealed release in the current process, not
a published cache.

## Usage & Examples

### How do I read data for specific basins?

```python
ds = CamelsUs(data_path)
basin_ids = ds.read_object_ids()

# Read for first 5 basins
attr_data = ds.read_attr_xrdataset(
    gage_id_lst=basin_ids[:5],
    var_lst=["area", "p_mean"]
)
```

### How do I specify a time range?

```python
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=["01013500"],
    t_range=["1990-01-01", "1995-12-31"],  # YYYY-MM-DD format
    var_lst=["streamflow", "precipitation"]
)
```

### Can I use this with deep learning frameworks?

Yes! The data is returned as `xarray.Dataset` objects which can be easily converted to numpy arrays or PyTorch tensors:

```python
import torch

ts_data = ds.read_ts_xrdataset(...)
streamflow_array = ts_data['streamflow'].values  # numpy array
streamflow_tensor = torch.from_numpy(streamflow_array)  # PyTorch tensor
```

For integration with deep learning workflows, check out [torchhydro](https://github.com/OuyangWenyu/torchhydro).

## Troubleshooting

### I'm getting import errors. What should I check?

1. Ensure hydrodataset is installed: `pip install hydrodataset`
2. Check your Python version: `python --version` (must be 3.10+)
3. Try reinstalling: `pip install --upgrade hydrodataset`

### Data is not being cached. What's wrong?

1. Check that the `cache` path in `hydro_setting.yml` exists
2. Verify write permissions for the cache directory
3. Check disk space availability

### I'm getting "FileNotFoundError" when reading data. Help!

1. Ensure raw data exists under `storage.local.root` (or in the cloud bucket when using `source="cloud"`)
2. Some datasets require manual download - check AquaFetch documentation
3. Verify paths in `hydro_setting.yml` are correct

### Where can I get help?

- 📖 Read the [Documentation](https://OuyangWenyu.github.io/hydrodataset)
- 🐛 Check [GitHub Issues](https://github.com/OuyangWenyu/hydrodataset/issues)
- 💬 Open a new issue with your question
