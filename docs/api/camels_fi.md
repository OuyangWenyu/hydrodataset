# CAMELS-FI

## Overview

**CAMELS-FI** is the Finland hydrological dataset implementation. Finnish CAMELS dataset covering boreal climate catchments.

## Dataset Information

- **Region**: Finland
- **Module**: `hydrodataset.camels_fi`
- **Class**: `CamelsFi`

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
`streamflow`, `precipitation`, `potential_evapotranspiration`, `snow_water_equivalent`, `temperature_min`, `temperature_mean`, `temperature_max`, `relative_humidity`, `solar_radiation`, `snow_depth`

**Unit note:** `snow_depth` is served as `snowdepth_m` in metres (`m`);
aqua-fetch converts the published centimetre values with a factor of `0.01`.
The local and cloud cache unit labels were corrected from `cm` to `m`.

## Usage

### Basic Usage

```python
from hydrodataset.camels_fi import CamelsFi
from hydrodataset import resolve_data_path

# Initialize dataset
data_path = resolve_data_path("camels_fi")
ds = CamelsFi(data_path)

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

Some standardized variables have multiple sources. Pass a `sources` mapping from standard variable name to source key; for example:

```python
# Request streamflow from the 'SYKE' source (other keys: 'depth_based')
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=['streamflow', 'precipitation', 'temperature_mean'],
    sources={'streamflow': 'SYKE'},
)
```

Variables without an entry in `sources` use their default source. See `ds.available_dynamic_features` / the class documentation for all source keys.

## API Reference

::: hydrodataset.camels_fi.CamelsFi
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
