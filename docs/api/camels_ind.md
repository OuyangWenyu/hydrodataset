# CAMELS-IND

## Overview

**CAMELS-IND** is the India hydrological dataset implementation. Indian CAMELS dataset with monsoon-influenced catchments.

## Dataset Information

- **Region**: India
- **Module**: `hydrodataset.camels_ind`
- **Class**: `CamelsInd`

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
`streamflow`, `precipitation`, `temperature_max`, `temperature_min`, `temperature_mean`, `solar_radiation`, `longwave_solar_radiation`, `wind_speed`, `v_wind_speed`, `u_wind_speed`, `relative_humidity`, `potential_evapotranspiration`, `evapotranspiration`, `evaporation`, `volumetric_soil_water_layer1`, `volumetric_soil_water_layer2`, `volumetric_soil_water_layer3`, `volumetric_soil_water_layer4`

## Usage

### Basic Usage

```python
from hydrodataset.camels_ind import CamelsInd
from hydrodataset import resolve_data_path

# Initialize dataset
data_path = resolve_data_path("camels_ind")
ds = CamelsInd(data_path)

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
# Request potential_evapotranspiration from the 'default' source (other keys: 'gleam')
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=['potential_evapotranspiration', 'streamflow', 'precipitation'],
    sources={'potential_evapotranspiration': 'default'},
)
```

Variables without an entry in `sources` use their default source. See `ds.available_dynamic_features` / the class documentation for all source keys.

## API Reference

::: hydrodataset.camels_ind.CamelsInd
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
