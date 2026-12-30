# CAMELS-FR

## Overview

**CAMELS-FR** is the France hydrological dataset implementation. French CAMELS dataset for diverse catchments across France.

## Dataset Information

- **Region**: France
- **Module**: `hydrodataset.camels_fr`
- **Class**: `CamelsFr`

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
`streamflow`, `precipitation`, `temperature_mean`, `temperature_min`, `temperature_max`, `potential_evapotranspiration`, `wind_speed`, `solar_radiation`, `longwave_solar_radiation`, `snow_water_equivalent`, `soil_moisture`, `specific_humidity`

**Unit note:** the default `hydroportail` streamflow source is stored as
`q_cms_obs` in `m^3/s`; the raw `tsd_q_l` values (L/s) are multiplied by
`0.001` in the local cache and Zarr writer. `q_mm_obs` remains `mm/day`.

## Usage

### Basic Usage

```python
from hydrodataset.camels_fr import CamelsFr
from hydrodataset import resolve_data_path

# Initialize dataset
data_path = resolve_data_path("camels_fr")
ds = CamelsFr(data_path)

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
# Request streamflow from the 'hydroportail' source (other keys: 'camelsfr')
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["1990-01-01", "1995-12-31"],
    var_lst=['streamflow', 'precipitation', 'temperature_mean'],
    sources={'streamflow': 'hydroportail'},
)
```

Variables without an entry in `sources` use their default source. See `ds.available_dynamic_features` / the class documentation for all source keys.

## API Reference

::: hydrodataset.camels_fr.CamelsFr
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
