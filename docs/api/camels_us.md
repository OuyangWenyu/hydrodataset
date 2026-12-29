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
Timeseries variables available (varies by dataset):
- Streamflow
- Precipitation
- Temperature (min, max, mean)
- Potential evapotranspiration
- Solar radiation
- Daymet vapor pressure (`vapor_pressure`, hPa)
- And more...

### Refreshing Daymet vapor pressure

Older CAMELS-US caches can contain Pa values under the name `vp_hpa`.
Compare one day with the raw forcing file. For example, 800 Pa should
read as 8 hPa. If the values match the raw Pa numbers, rebuild the
time-series cache from the original text files, including any intermediate
AquaFetch NetCDF or legacy `camels_daymet_forcing.npy` cache. For a shared
Zarr store, the store owner should rerun `cache_timeseries_to_zarr()`.

## Usage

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
    var_lst=["streamflow", "precipitation", "temperature_mean"]
)

# Read basin area
areas = ds.read_area(gage_id_lst=basin_ids[:10])

# Read mean precipitation
mean_precip = ds.read_mean_prcp(gage_id_lst=basin_ids[:10])
```

## Data Sources

The dataset supports multiple data sources for certain variables. Check the class documentation for available sources and use tuple notation to specify:

```python
# Request specific data source
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=[
        ("precipitation", "era5land"),  # Specify ERA5-Land source
        "streamflow"  # Use default source
    ]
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
