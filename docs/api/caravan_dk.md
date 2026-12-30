# Caravan-DK

## Overview

**Caravan-DK** is the Denmark dataset from the Caravan project. Danish subset of the global Caravan dataset, providing standardized hydrological data for Danish catchments.

## Dataset Information

- **Region**: Denmark
- **Project**: Caravan
- **Module**: `hydrodataset.caravan_dk`
- **Class**: `CaravanDK`

## About Caravan

The Caravan project provides a global, standardized dataset of catchment attributes and meteorological forcings for large-sample hydrology. It combines data from multiple sources to create a unified dataset for hydrological modeling and analysis.

### Key Characteristics
- Standardized variable naming across regions
- Quality-controlled data
- Comprehensive catchment attributes
- Multiple meteorological data sources
- Suitable for machine learning applications

## Features

### Static Attributes
Static catchment attributes include:
- Basin area and geometry
- Topographic characteristics
- Land cover information
- Soil properties
- Climate indices
- Human impact indicators

### Dynamic Variables
Standardized dynamic variables available (see `ds.available_dynamic_features`):
`streamflow`, `precipitation`, `temperature_max`, `temperature_min`, `temperature_mean`, `potential_evapotranspiration`, `snow_water_equivalent`, `snow_water_equivalent_min`, `snow_water_equivalent_max`, `solar_radiation`, `solar_radiation_min`, `solar_radiation_max`, `thermal_radiation_min`, `thermal_radiation_max`, `thermal_radiation`, `surface_pressure_min`, `surface_pressure_max`, `surface_pressure`, `u_wind_speed_min`, `u_wind_speed_max`, `u_wind_speed`, `v_wind_speed_min`, `v_wind_speed_max`, `v_wind_speed`, `volumetric_soil_water_layer1_min`, `volumetric_soil_water_layer1_max`, `volumetric_soil_water_layer1`, `volumetric_soil_water_layer2_min`, `volumetric_soil_water_layer2_max`, `volumetric_soil_water_layer2`, `volumetric_soil_water_layer3_min`, `volumetric_soil_water_layer3_max`, `volumetric_soil_water_layer3`, `volumetric_soil_water_layer4_min`, `volumetric_soil_water_layer4_max`, `volumetric_soil_water_layer4`

## Usage

### Basic Usage

```python
from hydrodataset.caravan_dk import CaravanDK
from hydrodataset import resolve_data_path

# Initialize dataset
data_path = resolve_data_path("caravan_dk")
ds = CaravanDK(data_path)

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

### Working with Multiple Data Sources

Some variables provide more than one source. Pass a `sources` mapping from
standard variable name to source key:

```python
# Use the dewpoint-based temperature series instead of the default
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["2000-01-01", "2010-12-31"],
    var_lst=["streamflow", "precipitation", "temperature_mean"],
    sources={"temperature_mean": "dewpoint"},
)
```

### Reading Specific Variables

```python
# Read with specific time range
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:10],
    t_range=["1990-01-01", "2020-12-31"],
    var_lst=["streamflow", "precipitation", "temperature_mean", "potential_evapotranspiration"]
)

# Read basin area
areas = ds.read_area(gage_id_lst=basin_ids[:10])

# Read mean precipitation
mean_precip = ds.read_mean_prcp(gage_id_lst=basin_ids[:10])
```

## Data Quality

Caravan datasets undergo quality control:
- Removal of unrealistic values
- Gap filling documentation
- Metadata completeness checks
- Cross-validation with regional datasets

## API Reference

::: hydrodataset.caravan_dk.CaravanDK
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
