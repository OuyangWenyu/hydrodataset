# GRDC-Caravan

## Overview

**GRDC-Caravan** is the Global dataset from the Caravan project. Global Runoff Data Centre (GRDC) dataset integrated with Caravan, providing worldwide streamflow data from major rivers.

## Dataset Information

- **Region**: Global
- **Project**: Caravan
- **Module**: `hydrodataset.grdc_caravan`
- **Class**: `GrdcCaravan`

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
`streamflow`, `precipitation`, `temperature_max`, `temperature_min`, `temperature_mean`, `potential_evapotranspiration`, `snow_water_equivalent_max`, `snow_water_equivalent_min`, `snow_water_equivalent`, `solar_radiation_max`, `solar_radiation_min`, `solar_radiation`, `thermal_radiation_max`, `thermal_radiation_min`, `thermal_radiation`, `surface_pressure_max`, `surface_pressure_min`, `surface_pressure`, `u_wind_speed_max`, `u_wind_speed_min`, `u_wind_speed`, `v_wind_speed_max`, `v_wind_speed_min`, `v_wind_speed`, `volumetric_soil_water_layer1_max`, `volumetric_soil_water_layer1_min`, `volumetric_soil_water_layer1`, `volumetric_soil_water_layer2_max`, `volumetric_soil_water_layer2_min`, `volumetric_soil_water_layer2`, `volumetric_soil_water_layer3_max`, `volumetric_soil_water_layer3_min`, `volumetric_soil_water_layer3`, `volumetric_soil_water_layer4_max`, `volumetric_soil_water_layer4_min`, `volumetric_soil_water_layer4`

## Usage

### Basic Usage

```python
from hydrodataset.grdc_caravan import GrdcCaravan
from hydrodataset import resolve_data_path

# Initialize dataset
data_path = resolve_data_path("grdc_caravan")
ds = GrdcCaravan(data_path)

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
# Use m3/s streamflow and the dewpoint-based temperature series
ts_data = ds.read_ts_xrdataset(
    gage_id_lst=basin_ids[:5],
    t_range=["2000-01-01", "2010-12-31"],
    var_lst=["streamflow", "precipitation", "temperature_mean"],
    sources={"streamflow": "cms", "temperature_mean": "dewpoint"},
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

::: hydrodataset.grdc_caravan.GrdcCaravan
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
