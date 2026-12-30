# CAMELS-NZ

## Overview

**CAMELS-NZ** provides daily and hourly hydrometeorological data and catchment
attributes for 369 catchments in New Zealand. The dataset wrapper follows
aqua-fetch 1.2.1 and reads **release 5**.

## Dataset Information

- **Region**: New Zealand
- **Module**: `hydrodataset.camels_nz`
- **Class**: `CamelsNz`
- **Data version**: release 5
- **Time scales**: daily (`D`, default) and hourly (`H`)
- **Time span**: 1972-01-01 to 2024-08-02 (daily; meteorology starts 1972-01-03)
- **Streamflow**: 1972-01-01 to 2024-04-01
- **Hourly time zone**: New Zealand standard time (UTC+12)

## Features

### Static Attributes

Static catchment attributes include, among others:

- Basin area (`area`)
- Mean precipitation (`p_mean`)
- Topographic, land-cover, soil, climate and anthropogenic attributes

### Dynamic Variables

The standardized dynamic variables are:

- `streamflow`
- `precipitation`
- `temperature_mean`
- `potential_evapotranspiration`
- `relative_humidity`

Precipitation and potential evapotranspiration are reported in **mm per time
step**: mm/day for daily data and mm/timestep (mm/hour) for hourly data.
Temperature is served in degrees Celsius (converted from Kelvin by
aqua-fetch). Relative humidity is in percent.

## Usage

### Basic Usage (Daily, Default)

```python
from hydrodataset import resolve_data_path
from hydrodataset.camels_nz import CamelsNz

data_path = resolve_data_path("camels_nz")
ds = CamelsNz(data_path)  # default timestep="D"

# List available features
basin_ids = ds.read_object_ids()
print(f"Number of basins: {len(basin_ids)}")
print("Static features:", ds.available_static_features)
print("Dynamic features:", ds.available_dynamic_features)

# Read daily timeseries
timeseries = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=ds.default_t_range,
    var_lst=["streamflow", "precipitation", "potential_evapotranspiration"],
)

# Read attributes
attributes = ds.read_attr_xrdataset(
    gage_id_lst=basin_ids[:5],
    var_lst=["area", "p_mean"],
)
```

### Hourly Data

Pass `timestep="H"` explicitly. Hourly data requires the release-5 hourly
archives (about 4.9 GB), which are separate from the daily archives.

```python
ds_hourly = CamelsNz(data_path, timestep="H")

hourly = ds_hourly.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["2000-01-01", "2000-01-03"],
    var_lst=["streamflow", "precipitation"],
)
```

The daily and hourly caches are stored separately using versioned filenames:

```text
camels_nz_v5_d_attributes.nc / camels_nz_v5_d_timeseries.nc
camels_nz_v5_h_attributes.nc / camels_nz_v5_h_timeseries.nc
```

Cloud releases use timestep-specific dataset roots:

```text
s3://<bucket>/zarr/camels_nz_d/releases/<release_id>/
s3://<bucket>/zarr/camels_nz_h/releases/<release_id>/
```

Published hourly data can be read with
`open_dataset("camels_nz", source="cloud", timestep="H", release="2026.12.0",
read_only=True)`. The daily dataset has no published cloud cache yet; a
read-only daily read fails until a release under `camels_nz_d` is published.
To force one time scale, use `timestep="D"` or `timestep="H"`; the two caches
never overwrite each other.

## Data Sources

CAMELS-NZ has one source for each standardized dynamic variable, so explicit
source selection is not needed. Use the standard variable names listed above.

## API Reference

::: hydrodataset.camels_nz.CamelsNz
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
