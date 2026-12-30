# E-STREAMS

## Overview

**E-STREAMS** is a hydrological dataset for Europe, providing
hydrometeorological timeseries across multiple European countries with
standardized processing.

## Dataset Information

- **Region**: Europe
- **Module**: `hydrodataset.estreams`
- **Class**: `Estreams`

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
`precipitation`, `temperature_mean`, `temperature_min`, `temperature_max`, `surface_pressure`, `relative_humidity`, `wind_speed`, `solar_radiation`, `potential_evapotranspiration`

## Usage

### Basic Usage

```python
from hydrodataset.estreams import Estreams
from hydrodataset import resolve_data_path

# Initialize dataset
data_path = resolve_data_path("estreams")
ds = Estreams(data_path)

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
    var_lst=["precipitation", "temperature_mean"]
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
    var_lst=["precipitation", "temperature_mean", "potential_evapotranspiration"]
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
    var_lst=['precipitation', 'temperature_mean'],
)
```

## API Reference

::: hydrodataset.estreams.Estreams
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
