# CAMELS-US

## Overview

**CAMELS-US** is the United States hydrological dataset implementation. United States CAMELS dataset, one of the largest and most comprehensive hydrological datasets.

## Dataset Information

- **Region**: United States
- **Module**: `hydrodataset.camels_us`
- **Class**: `CamelsUs`

## Features

### Static Attributes
Static catchment attributes include:
- Basin area
- Mean precipitation
- Topographic characteristics
- Land cover information
- Soil properties
- Climate indices

### Dynamic Variables
Standardized dynamic variables available (see `ds.available_dynamic_features`):
`streamflow`, `precipitation`, `temperature_max`, `temperature_min`, `daylight_duration`, `solar_radiation`, `solar_radiation_daylight`, `snow_water_equivalent`, `vapor_pressure`, `potential_evapotranspiration`, `evapotranspiration`

### Daymet vapor pressure

Daymet reports vapor pressure as `vp(Pa)`. The local reader, legacy
`Camels.read_forcing_gage` path and `cache_timeseries_to_zarr()` all convert
it to hPa before exposing it as `vapor_pressure` / `vp_hpa` (for example
`800 Pa -> 8 hPa`). If an older local or Zarr cache still contains Pa numbers
under `vp_hpa`, rebuild the cache from the original text files.

## Usage

### Versioned cloud reads

The same `release`, `read_only`, `uri`, `attributes_uri` / `timeseries_uri`,
and `verify_release()` API is available on every cloud Zarr dataset wrapper;
`camels_us` is used as the example here.

```python
from hydrodataset import open_dataset

ds = open_dataset(
    "camels_us",
    source="cloud",
    release="2026.12.3",
    read_only=True,
)
print(ds.release_id, ds.manifest)
basin_ids = ds.read_object_ids()
```

To bind an isolated bucket/prefix (or caller-managed attributes/timeseries
stores), pass `uri` and/or both `attributes_uri` / `timeseries_uri` to
`open_dataset`:

```python
ds = open_dataset(
    "camels_us",
    source="cloud",
    uri="s3://my-bucket/team-a/exp-1",
    release="2026.12.3",
    read_only=True,
)

# Exact, read-only component locations (release must be omitted):
ds = open_dataset(
    "camels_us",
    source="cloud",
    attributes_uri="s3://my-bucket/releases/2026.12.3/attributes.zarr",
    timeseries_uri="s3://my-bucket/releases/2026.12.3/timeseries.zarr",
)
```

Missing stations/variables and permission/readiness failures are reported as
`StationNotFoundError`, `VariableNotFoundError`, `DatasetPermissionError` and
`DatasetNotReadyError` (`ReleaseNotReadyError` for release stores). Explicit
`release` reads are strict and never auto-generate or fall back to another
version.

### Integrity verification and publish lock

```python
ds = open_dataset(
    "camels_us", source="cloud", release="2026.12.3", read_only=True
)
report = ds.verify_release()
assert report["verified"]
```

`verify_release()` recomputes the full Zarr object-tree checksum for the
published components and checks their sidecars, `basins.json`, and the
manifest; a mismatch raises `ReleaseIntegrityError`.

Publishers can hold one lock across both cache writers and the seal step:

```python
publisher = open_dataset(
    "camels_us", source="cloud", release="2026.12.4"
)
expected = publisher.current_revision
with publisher.publish_lock(ttl_seconds=3600, timeout=0):
    publisher.cache_attributes_to_zarr()
    publisher.cache_timeseries_to_zarr()
    publisher.seal_release()
publisher.promote_release("2026.12.4", expected_revision=expected)
```

The build lock is stored under `locks/releases/<release_id>/` as a
generation lease created by atomic conditional object creation.
`force_unlock_release(release_id)` revokes only that release's inspected
generation; staging builds use `force_unlock_staging(staging_id)`.
`seal_release()` verifies the complete release and writes the completion
marker; `promote_release()` is the only writer of `current.json` and appends an
immutable commit with create-only CAS. It returns an idempotent success when
the target is already current and raises `ReleaseConflictError` when another
publication advanced the pointer.

The release layout and manifest/current-pointer scheme are described in
[Local vs Cloud Data Access](../usage.md#versioned-and-strictly-read-only-cloud-reads).

### Basic Usage

```python
from hydrodataset.camels_us import CamelsUs
from hydrodataset import resolve_data_path

# Initialize dataset
data_path = resolve_data_path("camels_us")
ds = CamelsUs(data_path)

# Get basin IDs
basin_ids = ds.read_object_ids()
print(f"Number of basins: {len(basin_ids)}")

# Check available features
print("Static features:", ds.available_static_features)
print("Dynamic features:", ds.available_dynamic_features)

# Read timeseries data
timeseries = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=ds.default_t_range,
    var_lst=["streamflow", "precipitation"]
)
print(timeseries)

# Read attribute data
attributes = ds.read_attr_xrdataset(
    gage_id_lst=basin_ids[:5],
    var_lst=["area", "p_mean"]
)
print(attributes)
```

### Reading Specific Variables

```python
# Read with specific time range
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:10],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=["streamflow", "precipitation", "temperature_max", "temperature_min"]
)

# Read basin area
areas = ds.read_area(gage_id_lst=basin_ids[:10])

# Read mean precipitation
mean_precip = ds.read_mean_prcp(gage_id_lst=basin_ids[:10])
```

## Data Sources

Each standardized variable has a single default source, so no `sources` override is needed:

```python
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=['streamflow', 'precipitation'],
)
```

## API Reference

::: hydrodataset.camels_us.CamelsUs
    options:
      show_root_heading: true
      show_source: true
      heading_level: 3
      members:
        - __init__
        - read_object_ids
        - read_ts_xrdataset
        - read_attr_xrdataset
        - available_static_features
        - available_dynamic_features
        - default_t_range
