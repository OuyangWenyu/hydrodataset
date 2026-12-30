"""
Author: Yimeng Zhang
Date: 2025-10-19 19:40:08
LastEditTime: 2025-10-19 19:40:19
LastEditors: Wenyu Ouyang
Description: CAMELS_COL dataset class
FilePath: \hydrodataset\hydrodataset\camels_col.py
Copyright (c) 2021-2026 Wenyu Ouyang. All rights reserved.
"""

import io
import os
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

from aqua_fetch import CAMELS_COL
from hydrodataset import HydroDataset, StandardVariable
from hydroutils import hydro_file


class CamelsCol(HydroDataset):
    """CAMELS_COL dataset class extending RainfallRunoff.

    This class provides access to the CAMELS_COL dataset, which contains hourly
    hydrological and meteorological data for various watersheds.

    Attributes:
        region: Geographic region identifier
        download: Whether to download data automatically
        ds_description: Dictionary containing dataset file paths
    """

    _use_release_versioning = True

    # Raw timeseries column →?zarr variable name
    _COL_MAP = {
        "Precipitacion": "pcp_mm",
        "ETP_": "pet_mm",
        "Temperatura_minima": "airtemp_c_min",
        "Temperatura_maxima": "airtemp_c_max",
        "Caudal": "q_cms_obs",
    }
    _ATTR_FILES = [
        "02_CAMELS_COL_Catchment_information.csv",
        "05_CAMELS_COL_Geologic_characteristics.csv",
        "06_CAMELS_COL_Land_cover_characteristics.csv",
        "07_CAMELS_COL_Soil_characteristics.csv",
        "08_CAMELS_COL_Climatic_indices.csv",
        "09_CAMELS_COL_Hydrological_signatures.csv",
        "10_CAMELS_COL_Physiograpic_characteristics.csv",
        "11_CAMELS_COL_Land_use_capability.csv",
    ]
    _DATA_REL = "CAMELS_COL/camels_col"
    _TS_REL = f"{_DATA_REL}/04_CAMELS_COL_Hydrometeorological_data/3_Hydrometeorological_data"
    _STATIC_RENAME = {
        "gauge_lat": "lat",
        "gauge_lon": "long",
        "area": "area_km2",
        "gauge_elev": "elev_gauge_m",
        "perimeter": "perimeter_km",
        "maximum_ele": "elev_catch_max_m",
        "mean_ele": "elev_catch_m",
        "minimum_ele": "elev_catch_min_m",
    }

    def __init__(
        self,
        uri: str,
        region: Optional[str] = None,
        download: bool = False,
        *,
        release: Optional[str] = None,
        read_only: bool = False,
        storage_options: Optional[dict] = None,
        attributes_uri: Optional[str] = None,
        timeseries_uri: Optional[str] = None,
    ) -> None:
        super().__init__(
            uri,
            release=release,
            read_only=read_only,
            storage_options=storage_options,
            attributes_uri=attributes_uri,
            timeseries_uri=timeseries_uri,
        )
        self.region = region
        self.download = download
        if not str(uri).startswith("s3://"):
            self.aqua_fetch = CAMELS_COL(uri, to_netcdf=False)

    def read_object_ids(self) -> np.ndarray:
        uri = str(self.data_source_dir).rstrip("/")
        if self._is_cloud():
            fs = self._make_s3fs()
            names = [p.split("/")[-1] for p in fs.ls(f"{uri}/{self._TS_REL}".removeprefix("s3://"))]
        else:
            names = os.listdir(os.path.join(uri, *self._TS_REL.split("/")))
        return np.array(sorted(
            n[len("Hydromet_data_"):-4] for n in names
            if n.startswith("Hydromet_data_") and n.endswith(".txt")
        ))

    def cache_attributes_to_zarr(self) -> None:
        import io
        import zarr
        fs = self._make_s3fs()
        uri = str(self.data_source_dir).rstrip("/")

        def _read(fname):
            path = f"{uri}/{self._DATA_REL}/{fname}".removeprefix("s3://")
            with fs.open(path, "rb") as fh:
                raw = fh.read()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
            header = text.partition("\n")[0]
            sep = ";" if header.count(";") > header.count(",") else ","
            df = pd.read_csv(io.StringIO(text), sep=sep, index_col=0, dtype={0: str})
            df = df[df.index.notna()]
            df = df.dropna(how="all")
            df.index = df.index.astype(str).str.split(".").str[0]
            df.columns = df.columns.str.strip()
            return df

        tables = []
        for fname in self._ATTR_FILES:
            df = _read(fname)
            if fname == "07_CAMELS_COL_Soil_characteristics.csv" and "water_bodies_perc" in df.columns:
                df = df.rename(columns={"water_bodies_perc": "water_bodies_soil_perc"})
            tables.append(df)
        static = pd.concat(tables, axis=1)
        static = static.loc[~static.index.duplicated(keep="first")]
        stations = self.read_object_ids().tolist()
        static = static.reindex(stations)
        static = static.rename(columns=self._STATIC_RENAME)
        static.columns = self._clean_feature_names(list(static.columns))
        static = static.loc[:, ~static.columns.duplicated(keep="first")]
        # The 2026 record stores gauge position as EPSG:3395 metres.  Convert
        # to WGS84 lon/lat to match aqua-fetch's static_map and the local cache.
        from aqua_fetch._geom_utils import world_mercator_to_wgs84

        lat, lon = world_mercator_to_wgs84(
            static["long"].astype(float).to_numpy(),
            static["lat"].astype(float).to_numpy(),
        )
        static["lat"] = lat
        static["long"] = lon
        if "p_mean" not in static.columns:
            static["p_mean"] = self._p_mean_from_precip(static.index)

        zarr_name = self._attributes_cache_filename.replace(".nc", ".zarr")
        out, opts = self._zarr_path_and_opts(zarr_name, write=True)
        n = len(stations)
        root = zarr.open_group(out, mode="w", storage_options=opts, zarr_format=2)
        for col in static.columns:
            vals = static[col].values.astype(str) if static[col].dtype == object else static[col].values
            arr = root.create_array(col, shape=(n,), chunks=(n,), dtype=vals.dtype)
            arr[:] = vals
            arr.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
        basin_arr = root.create_array("basin", shape=(n,), chunks=(n,), dtype=str)
        basin_arr[:] = stations
        basin_arr.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
        root.attrs["coordinates"] = "basin"
        self._write_zarr_units(root, "static")
        print(f"Attributes zarr written to: {out}")

    def cache_timeseries_to_zarr(self) -> None:
        import zarr
        from tqdm import tqdm
        fs = self._make_s3fs()
        uri = str(self.data_source_dir).rstrip("/")
        ts_base = f"{uri}/{self._TS_REL}"

        stations = self.read_object_ids().tolist()
        all_times = pd.date_range(self.default_t_range[0], self.default_t_range[1], freq="D")
        n, nt = len(stations), len(all_times)
        times_ns = all_times.asi8
        all_vars = list(self._COL_MAP.values())

        data: dict[str, np.ndarray] = {vn: np.full((n, nt), np.nan) for vn in all_vars}
        print(f"Reading {n} stations from OSS...")
        for i, stn in enumerate(tqdm(stations, desc="CAMELS_COL zarr")):
            path = f"{ts_base}/Hydromet_data_{stn}.txt".removeprefix("s3://")
            try:
                with fs.open(path) as fh:
                    df = pd.read_csv(fh, sep="\t", index_col=0, dayfirst=True, parse_dates=True)
                df = df.reindex(all_times)
                for raw_col, zarr_vn in self._COL_MAP.items():
                    if raw_col in df.columns:
                        data[zarr_vn][i] = df[raw_col].values.astype(float)
            except Exception as e:
                print(f"  WARN {stn}: {e}")

        zarr_name = self._timeseries_cache_filename.replace(".nc", ".zarr")
        out, opts = self._zarr_path_and_opts(zarr_name, write=True)
        root = zarr.open_group(out, mode="w", storage_options=opts, zarr_format=2)
        for vn in all_vars:
            arr = root.create_array(vn, shape=(n, nt), chunks=(min(n, 100), min(nt, 365)), dtype="float64")
            arr[:] = data[vn]
            arr.attrs["_ARRAY_DIMENSIONS"] = ["basin", "time"]

        time_arr = root.create_array("time", shape=(nt,), chunks=(min(nt, 365),), dtype="int64")
        time_arr[:] = times_ns
        time_arr.attrs["_ARRAY_DIMENSIONS"] = ["time"]
        time_arr.attrs["units"] = "nanoseconds since 1970-01-01"
        time_arr.attrs["calendar"] = "proleptic_gregorian"

        basin_arr = root.create_array("basin", shape=(n,), chunks=(n,), dtype=str)
        basin_arr[:] = stations
        basin_arr.attrs["_ARRAY_DIMENSIONS"] = ["basin"]

        root.attrs["coordinates"] = "basin time"
        self._write_zarr_units(root, "dynamic")
        print(f"Timeseries zarr written to: {out}")

    @property
    def _attributes_cache_filename(self):
        return "camels_col_v2026_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        return "camels_col_v2026_timeseries.nc"

    @property
    def default_t_range(self):
        return ["1981-01-01", "2022-12-31"]

    def cache_attributes_xrdataset(self):
        """Override base method to add calculated p_mean from precipitation timeseries.

        This method:
        1. Calls parent method to create base attribute cache
        2. Reads precipitation timeseries data
        3. Calculates mean precipitation (p_mean) for each basin
        4. Adds p_mean to the attribute dataset
        5. Saves the updated cache
        """
        # Step 1: Create base attribute cache using parent method
        print("Creating base attribute cache...")
        super().cache_attributes_xrdataset()

        # Step 2: Load the base cache file
        cache_file = self.cache_dir.joinpath(self._attributes_cache_filename)
        with xr.open_dataset(cache_file) as ds_attr:
            ds_attr = ds_attr.load()  # Load into memory

        print("Calculating p_mean from precipitation timeseries...")

        # Step 3: Read precipitation timeseries for all basins
        basin_ids = self.read_object_ids().tolist()

        try:
            # Read full precipitation timeseries
            prcp_ts = self.read_ts_xrdataset(
                gage_id_lst=basin_ids,
                t_range=self.default_t_range,
                var_lst=["precipitation"],
            )

            # Step 4: Calculate temporal mean for each basin
            p_mean_values = prcp_ts["precipitation"].mean(dim="time")

            # Add units attribute
            p_mean_values.attrs["units"] = "mm/day"
            p_mean_values.attrs["description"] = (
                "Mean daily precipitation (calculated from timeseries)"
            )

            # Step 5: Add p_mean to the attribute dataset
            ds_attr["p_mean"] = p_mean_values

            print(f"Successfully calculated p_mean for {len(basin_ids)} basins")

        except Exception as e:
            print(f"Warning: Could not calculate p_mean from precipitation data: {e}")
            print("Creating p_mean with NaN values as placeholder")
            # Create p_mean with NaN values if calculation fails
            p_mean_nan = xr.DataArray(
                np.full(len(basin_ids), np.nan),
                coords={"basin": basin_ids},
                dims=["basin"],
                attrs={
                    "units": "mm/day",
                    "description": "Mean daily precipitation (not available)",
                },
            )
            ds_attr["p_mean"] = p_mean_nan

        # Step 6: Save the updated cache file
        print(f"Saving updated attribute cache with p_mean to: {cache_file}")
        ds_attr.to_netcdf(cache_file, mode="w")
        print("Successfully saved attribute cache with p_mean")

    # get the information of features from dataset file "00_CAMELS-COL  Description"
    _subclass_static_definitions = {
        "p_mean": {"specific_name": "p_mean", "unit": "mm/day"},
        "area": {"specific_name": "area_km2", "unit": "km^2"},
        "q_mean": {"specific_name": "q_mean", "unit": "m^3/s"},
        "elev_mean": {"specific_name": "elev_catch_m", "unit": "m"},
    }
    _dynamic_variable_mapping = {
        StandardVariable.STREAMFLOW: {
            "default_source": "observations",
            "sources": {
                "observations": {"specific_name": "q_cms_obs", "unit": "m^3/s"},
            },
        },
        StandardVariable.PRECIPITATION: {
            "default_source": "observations",
            "sources": {
                "observations": {"specific_name": "pcp_mm", "unit": "mm/day"},
            },
        },
        StandardVariable.TEMPERATURE_MAX: {
            "default_source": "observations",
            "sources": {
                "observations": {"specific_name": "airtemp_c_max", "unit": "°C"}
            },
        },
        StandardVariable.TEMPERATURE_MIN: {
            "default_source": "observations",
            "sources": {
                "observations": {"specific_name": "airtemp_c_min", "unit": "°C"},
            },
        },
        StandardVariable.POTENTIAL_EVAPOTRANSPIRATION: {
            "default_source": "observations",
            "sources": {
                "observations": {"specific_name": "pet_mm", "unit": "mm/day"},
            },
        },
    }
