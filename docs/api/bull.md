# BULL

## Overview

**BULL** is a hydrological dataset for Spain. Spanish hydrological dataset covering catchments in Spain with diverse climate conditions from Mediterranean to Atlantic influences.

## Dataset Information

- **Region**: Spain
- **Module**: `hydrodataset.bull`
- **Class**: `BULL`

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
`streamflow`, `precipitation`, `temperature_max`, `temperature_min`, `temperature_mean`, `potential_evapotranspiration`, `evaporation`, `snow_water_equivalent`, `snow_water_equivalent_min`, `snow_water_equivalent_max`, `solar_radiation`, `solar_radiation_min`, `solar_radiation_max`, `thermal_radiation`, `thermal_radiation_min`, `thermal_radiation_max`, `surface_pressure`, `surface_pressure_min`, `surface_pressure_max`, `u_wind_speed`, `u_wind_speed_min`, `u_wind_speed_max`, `v_wind_speed`, `v_wind_speed_min`, `v_wind_speed_max`, `volumetric_soil_water_layer1`, `volumetric_soil_water_layer1_min`, `volumetric_soil_water_layer1_max`, `volumetric_soil_water_layer2`, `volumetric_soil_water_layer2_min`, `volumetric_soil_water_layer2_max`, `volumetric_soil_water_layer3`, `volumetric_soil_water_layer3_min`, `volumetric_soil_water_layer3_max`, `volumetric_soil_water_layer4`, `volumetric_soil_water_layer4_min`, `volumetric_soil_water_layer4_max`

## Usage

### Basic Usage

```python
from hydrodataset.bull import BULL
from hydrodataset import resolve_data_path

# Initialize dataset
data_path = resolve_data_path("bull")
ds = BULL(data_path)

# Get basin IDs
basin_ids = ds.read_object_ids()
print(f"Number of basins: {len(basin_ids)}")

# Check available features
print("Static features:", ds.available_static_features)
print("Dynamic features:", ds.available_dynamic_features)

# Check default time range
print(f"Default time range: {ds.default_t_range}")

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
    t_range=["1990-01-01", "2020-12-31"],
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
# Request precipitation from the 'aemet' source (other keys: 'bull', 'era5land', 'emo1arc')
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=['precipitation', 'streamflow', 'temperature_mean'],
    sources={'precipitation': 'aemet'},
)
```

Variables without an entry in `sources` use their default source. See `ds.available_dynamic_features` / the class documentation for all source keys.

## API Reference

::: hydrodataset.bull.BULL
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
