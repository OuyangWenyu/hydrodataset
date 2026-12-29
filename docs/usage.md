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
- Release-aware readers (currently `CamelsUs`, the first milestone of issue #34) publish immutable releases under `s3://<bucket>/zarr/<dataset>/releases/<release_id>/` with `attributes.zarr`, `timeseries.zarr`, `manifest.json` and `basins.json`, plus a `current.json` pointer.
- Other readers still use the legacy flat stores `s3://<bucket>/zarr/{dataset}_timeseries.zarr` and `..._attributes.zarr` (with consolidated metadata).
- Legacy cloud reads generate a missing Zarr store automatically on first read. A `read_only=True` instance never generates, deletes or overwrites anything.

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

### Versioned and strictly read-only CAMELS-US cloud reads

CAMELS-US supports the release layout agreed in issue #34. A release is
identified by an immutable, human-readable `release_id` (for example
`2026.12.0`); software and dataset provenance live in `manifest.json`:

```text
s3://<bucket>/zarr/camels_us/
├── current.json
└── releases/
    └── 2026.12.0/
        ├── manifest.json
        ├── basins.json
        ├── attributes.zarr
        └── timeseries.zarr
```

`current.json` stores only `{"release_id": "..."}` and is used when no explicit
`release` is passed. Production and reproducible runs should pin the release:

```python
from hydrodataset import open_dataset

ds = open_dataset(
    "camels_us",
    source="cloud",
    release="2026.12.0",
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

To publish a new release explicitly, use a writable instance with an explicit
`release` value:

```python
ds = open_dataset("camels_us", source="cloud", release="2026.12.0")
ds.cache_attributes_to_zarr()
ds.cache_timeseries_to_zarr()
```

`manifest.json` records `dataset`, `release_id`, `upstream_version`,
`schema_version`, `hydrodataset_version`, `aqua_fetch_version`, `git_commit`,
`git_dirty`, `created_at`, `attributes`, `timeseries`, `basin_index` and an
optional `checksum`. `basins.json` is the station index. If no current release
exists and `release` is omitted, the first publication uses the current UTC
month as `YYYY.MM.0` (override with `HYDRODATASET_RELEASE_ID`); republishing
once `current.json` exists requires passing an explicit release id.

## Release-aware cloud Zarr layout

The release helpers live in `hydrodataset.configs.release`. The base
`HydroDataset` exposes `release_id` and `manifest` properties and accepts
`release`, `read_only` and optional `storage_options` (S3 connection/bucket
settings). `CamelsUs` is the first wrapper enabling this layout; its
`cache_*_to_zarr` methods update `manifest.json` and `current.json`. Other
wrappers retain the legacy flat layout until migrated.

The CLI exposes the same `--source` switch:

```bash
hydrodataset config                          # show effective config (secrets masked)
hydrodataset resolve camels_us --source local
hydrodataset resolve camels_us --source cloud
hydrodataset info camels_us --source cloud
```

> **Note**: `storage.s3.*` contains credentials — never commit it to a repository.

!!! warning "Cloud reads can write to OSS"
    Normal cloud reads are not strictly read-only. If the target Zarr group is
    missing or cannot be opened as a group, `_load_attr_dataset()` /
    `_load_ts_dataset()` will call the corresponding `cache_*_to_zarr()`
    method; if the target prefix already exists it may be removed first. This
    happens independently of the wrapper's `download` flag. Use writable
    credentials for cache generation, or pre-build the Zarr stores before
    granting read-only access. For CAMELS-US, pass an explicit `release` and
    `read_only=True` to guarantee that a read cannot write or switch versions;
    the broader issue #34 read-only API is still under development.

### Current dataset versions and time scales

The wrappers follow the default dataset releases in aqua-fetch 1.2.1:

| Dataset | Version | Time scales supported by aqua-fetch |
|---|---|---|
| CAMELS-GB | v2 | `D`, `H` |
| CAMELS-BR | 1.2 | `D` |
| CAMELS-CL | 2022 | `D` |
| CAMELS-CH | 0.9 | `D`, `H` |
| CAMELS-COL | 2026 | `D` |
| CAMELS-FI | 1.2.0 | `D` |
| CAMELS-FR | 3.2 | `D` |
| CAMELS-IND | 2.2 | `D` |
| CAMELS-LUX | 2.1 | `D`, `H`, `15Min` |
| CAMELS-NZ | release 5 | `D`, `H` |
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
- regenerate cloud Zarr stores from the new raw data before relying on them,
  and keep old raw/Zarr data until the new stores have been checked.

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
    var_lst=["streamflow", "precipitation", "temperature_mean"]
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
    var_lst=["streamflow", "precipitation", "temperature_mean"]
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

With `source="cloud"`, the same cache is stored as Zarr on OSS. CAMELS-US uses
the release layout (`s3://<bucket>/zarr/camels_us/releases/<release_id>/`);
other datasets currently use the legacy flat layout
(`s3://<bucket>/zarr/{dataset}_timeseries.zarr` / `..._attributes.zarr`).
Legacy readers generate a missing store automatically on first read; a
version-pinned CAMELS-US instance with `read_only=True` does not.

### Cloud Zarr Caches

When `source="cloud"`, analysis-ready data is cached as Zarr stores on the bucket:

```
s3://<bucket>/zarr/{dataset}_timeseries.zarr
s3://<bucket>/zarr/{dataset}_attributes.zarr
```

They are stored with consolidated metadata (`.zmetadata`), so subsequent reads
only fetch the chunks they need. Legacy flat stores are generated automatically
on first read; release-aware CAMELS-US stores are published explicitly and
selected by `release_id` (see [Versioned and strictly read-only CAMELS-US cloud
reads](#versioned-and-strictly-read-only-camels-us-cloud-reads)).

#### The `cache_*_to_zarr` methods

Every dataset reader implements two methods that build these caches from the
raw data:

- `cache_attributes_to_zarr()` — builds the static-attribute Zarr store
- `cache_timeseries_to_zarr()` — builds the timeseries Zarr store

You normally do not call them yourself: the first cloud read generates the
cache automatically. Manually calling them is useful for **pre-generating** a
cache ahead of time (e.g. on a cloud VM) so that later reads never hit the
one-off build cost:

```python
from hydrodataset import open_dataset

ds = open_dataset("bull", source="cloud")

# Pre-generate the Zarr caches before the first read
ds.cache_attributes_to_zarr()
ds.cache_timeseries_to_zarr(batch_size=50)   # batch to bound memory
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

Once a Zarr cache exists, `read_ts_xrdataset` / `read_attr_xrdataset` read
directly from it — the manual `cache_*_to_zarr` call only pre-builds what the
first read would have generated anyway.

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
