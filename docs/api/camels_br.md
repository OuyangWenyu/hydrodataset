# CAMELS-BR

## Overview

**CAMELS-BR** is the Brazil hydrological dataset implementation. Brazilian CAMELS dataset containing hydrological data from Brazilian catchments with diverse climate conditions.

## Dataset Information

- **Region**: Brazil
- **Module**: `hydrodataset.camels_br`
- **Class**: `CamelsBr`
- **Data version**: release 1.2
- **Time range**: 1980-01-01 to 2024-12-31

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
The 26 dynamic features of release 1.2 use aqua-fetch canonical names after
lower-casing and removing punctuation. Standardized interface variables include:
- Streamflow (`m3s` and `mm` sources)
- Precipitation (`era5land`, `mswep`, `cpc`, `chirps`, `brdwgd` sources)
- Actual evapotranspiration (`era5land`, `gleam`, `mgb` sources)
- Potential evapotranspiration (`era5land`, `gleam` sources)
- Temperature minimum/maximum/mean (`era5land`, `cpc`, `brdwgd` sources)
- Surface/root-zone soil moisture and four ERA5-Land soil-moisture layers

The canonical `eto_mm_brdwgd` reference evapotranspiration variable is included
in the cached Zarr/NetCDF data but has no `StandardVariable` wrapper entry.

## Usage

### Basic Usage

```python
from hydrodataset.camels_br import CamelsBr
from hydrodataset import resolve_data_path

# Initialize dataset
data_path = resolve_data_path("camels_br")
ds = CamelsBr(data_path)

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

The dataset supports multiple data sources for certain variables. Check the
class documentation for available sources and pass `sources=`:

```python
# Request specific data source
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=["precipitation", "streamflow"],
    sources={"precipitation": "era5land"},  # Specify ERA5-Land source
)
```

## API Reference

::: hydrodataset.camels_br.CamelsBr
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
