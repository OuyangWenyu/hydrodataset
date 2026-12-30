# CAMELS-LUX

## Overview

**CAMELS-LUX** is the Luxembourg hydrological dataset implementation. Luxembourg CAMELS dataset for small European catchments.

## Dataset Information

- **Region**: Luxembourg
- **Module**: `hydrodataset.camels_lux`
- **Class**: `CamelsLux`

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
`streamflow`, `precipitation`, `temperature_mean`, `potential_evapotranspiration`, `relative_humidity`, `specific_humidity`, `wind_speed`, `low_level_wind_shear`, `deep_level_wind_shear`, `cape`, `cin`, `max_rain_rate`, `min_rain_rate`, `total_column_water_vapour`, `volumetric_soil_water_layer1`, `volumetric_soil_water_layer2`, `volumetric_soil_water_layer3`, `volumetric_soil_water_layer4`

## Usage

### Basic Usage

```python
from hydrodataset.camels_lux import CamelsLux
from hydrodataset import resolve_data_path

# Initialize dataset
data_path = resolve_data_path("camels_lux")
ds = CamelsLux(data_path)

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
# Request streamflow from the 'observations' source (other keys: 'depth_based')
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=['streamflow', 'precipitation', 'temperature_mean'],
    sources={'streamflow': 'observations'},
)
```

Variables without an entry in `sources` use their default source. See `ds.available_dynamic_features` / the class documentation for all source keys.

## API Reference

::: hydrodataset.camels_lux.CamelsLux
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
