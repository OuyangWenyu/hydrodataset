import io
import os
from typing import Optional

import numpy as np
import pandas as pd
from hydrodataset import HydroDataset, StandardVariable
from tqdm import tqdm
from aqua_fetch import CAMELS_NZ


class CamelsNz(HydroDataset):
    """CAMELS_NZ dataset class.

    Uses aqua-fetch's CAMELS_NZ reader (release 5) for local data and keeps a
    direct OSS reader for cloud zarr generation.

    The dataset supports both hourly ('H') and daily ('D') timesteps.

    Attributes:
        region: Geographic region identifier
        download: Whether to download data automatically
        timestep: Time step for the data ('H' for hourly, 'D' for daily)
    """

    _use_release_versioning = True
    _upstream_version = "release 5"

    # (subfolder_stem, filename_prefix, data_column, zarr_var_name)
    # subfolder_stem is joined with the timestep to form e.g.
    # "CAMELS_NZ_hourly_Streamflow" / "CAMELS_NZ_daily_Streamflow";
    # daily files are additionally prefixed with "daily_" on disk.
    _VAR_MAP_STEMS = [
        ("CAMELS_NZ_Streamflow",       "flow_station_id_",          "flow",              "q_cms_obs"),
        ("CAMELS_NZ_Precipitation",    "precipitation_station_id_", "precipitation",     "pcp_mm"),
        ("CAMELS_NZ_Temperature",      "temperature_station_id_",   "temperature",       "airtemp_c_mean"),
        ("CAMELS_NZ_PET",              "PET_station_id_",           "PET",               "pet_mm"),
        ("CAMELS_NZ_Relative_Humidity","RH_station_id_",            "Relative_humidity", "rh_"),
    ]
    _ATTR_FILES = [
        "1.CAMELS_NZ_Catchment_information.csv",
        "2.CAMELS_NZ_Climatic_attribute.csv",
        "3.CAMELS_NZ_Landcover_attribute.csv",
        "4.CAMELS_NZ_Geology.csv",
        "5.CAMELS_NZ_Anthropogenic_attribute.csv",
    ]
    _DATA_REL = "CAMELS_NZ/camels_nz_v5"

    def __init__(
        self,
        uri: str,
        region: Optional[str] = None,
        download: bool = False,
        timestep: str = "D",
        *,
        release: Optional[str] = None,
        read_only: bool = False,
        storage_options: Optional[dict] = None,
        attributes_uri: Optional[str] = None,
        timeseries_uri: Optional[str] = None,
    ) -> None:
        """Initialize CAMELS_NZ dataset.

        Args:
            uri: Path to the data directory
            region: Geographic region identifier (optional)
            download: Whether to download data automatically (default: False)
            timestep: Time step for the data ('H' for hourly, 'D' for daily, default: 'D')
        """
        super().__init__(
            uri,
            release=release,
            read_only=read_only,
            storage_options=storage_options,
            attributes_uri=attributes_uri,
            timeseries_uri=timeseries_uri,
        )
        self.region = "NZ" if region is None else region
        self.download = download
        self.timestep = timestep
        # Resolve timestep-aware variable map: hourly files live under
        # "CAMELS_NZ_hourly_<Var>" with unprefixed names; daily under
        # "CAMELS_NZ_daily_<Var>" with a "daily_" filename prefix.
        freq = "hourly" if timestep == "H" else "daily"
        file_prefix = "daily_" if timestep == "D" else ""
        # Map each stream/timeseries family to its on-disk folder name
        # (Relative_Humidity must keep its full name, not "Humidity").
        folder_suffix = {
            "CAMELS_NZ_Streamflow": "Streamflow",
            "CAMELS_NZ_Precipitation": "Precipitation",
            "CAMELS_NZ_Temperature": "Temperature",
            "CAMELS_NZ_PET": "PET",
            "CAMELS_NZ_Relative_Humidity": "Relative_Humidity",
        }
        self._VAR_MAP = []
        for stem, prefix, col, zarr_vn in self._VAR_MAP_STEMS:
            subfolder = f"CAMELS_NZ_{freq}_{folder_suffix[stem]}"
            # Release 5's daily PET archive contains one extra folder level.
            if timestep == "D" and stem == "CAMELS_NZ_PET":
                subfolder = f"{subfolder}/{subfolder}"
            self._VAR_MAP.append(
                (subfolder, f"{file_prefix}{prefix}", col, zarr_vn)
            )
        if not str(uri).startswith("s3://"):
            # Preserve hydrodataset's existing cache ownership: the wrapper
            # builds its own NetCDF caches, so skip aqua-fetch's large cache.
            self.aqua_fetch = CAMELS_NZ(
                uri, timestep=timestep, to_netcdf=False
            )

    def read_object_ids(self) -> np.ndarray:
        uri = str(self.data_source_dir).rstrip("/")
        # Streamflow entry of the timestep-aware _VAR_MAP (set in __init__)
        flow_subfolder, flow_prefix, _, _ = self._VAR_MAP[0]
        flow_rel = f"{self._DATA_REL}/{flow_subfolder}"
        if self._is_cloud():
            fs = self._make_s3fs()
            base = self._cloud_data_base(fs, uri)
            folder = self._cloud_var_folder(fs, base, flow_subfolder)
            names = [p.split("/")[-1] for p in fs.ls(f"{base}/{folder}".removeprefix("s3://"))]
        else:
            names = os.listdir(os.path.join(uri, *flow_rel.split("/")))
        ids = sorted(
            n.replace(flow_prefix, "").replace(".csv", "")
            for n in names if n.startswith(flow_prefix)
        )
        return np.array(ids)

    def _cloud_data_base(self, fs, uri: str) -> str:
        """Return the release-5 raw root, tolerating the legacy OSS layout."""
        for rel in (self._DATA_REL, "CAMELS_NZ/camels_nz"):
            path = f"{uri}/{rel}".removeprefix("s3://")
            if fs.exists(path):
                return f"{uri}/{rel}"
        return f"{uri}/{self._DATA_REL}"

    @staticmethod
    def _cloud_var_folder(fs, base: str, subfolder: str) -> str:
        """Resolve hourly/daily variable folders in either extracted layout."""
        candidates = [subfolder]
        legacy = subfolder.replace("_hourly_", "_").replace("_daily_", "_")
        if legacy != subfolder:
            candidates.append(legacy)
        for candidate in candidates:
            if fs.exists(f"{base}/{candidate}".removeprefix("s3://")):
                return candidate
        return subfolder

    def cache_attributes_xrdataset(self):
        """Build the local attribute cache.

        Mirrors the cloud ``cache_attributes_to_zarr`` path: read the five
        attribute CSVs, clean/rename columns, and derive ``p_mean`` from the
        precipitation timeseries (NZ has no mean-precip attribute).
        """
        if self._is_cloud():
            return super().cache_attributes_xrdataset()
        uri = str(self.data_source_dir).rstrip("/")
        attr_base = os.path.join(uri, *self._DATA_REL.split("/"), "CAMELS_NZ_Catchment_Atrributes")
        dfs = []
        for i, fname in enumerate(self._ATTR_FILES):
            path = os.path.join(attr_base, fname)
            try:
                df = pd.read_csv(path, index_col=0, dtype={0: str}, encoding="utf-8-sig")
                df.index = df.index.astype(str)
                # Every file repeats RID/StationName/latitude/longitude; keep
                # them only from the first file and drop them elsewhere.
                if i > 0:
                    df = df.drop(
                        columns=["RID", "StationName", "latitude", "longitude"],
                        errors="ignore",
                    )
                dfs.append(df)
            except Exception as e:
                print(f"  WARN {fname}: {e}")
        static = pd.concat(dfs, axis=1)
        static = static.loc[~static.index.duplicated(keep="first")]
        stations = self.read_object_ids().tolist()
        static = static.reindex(stations)
        static.columns = self._clean_feature_names(list(static.columns))
        static = static.rename(
            columns={
                "uparea": "area_km2",
                "latitude": "lat",
                "longitude": "long",
                "elevation": "elev_gauge_m",
                "usaveslope": "slope_degrees",
            }
        )
        # NZ has no mean-precip attribute; derive p_mean from the timeseries
        static["p_mean"] = self._p_mean_from_precip(static.index)

        ds_attr = static.to_xarray()
        coord_names = list(ds_attr.dims.keys())
        if len(coord_names) > 0 and coord_names[0] != "basin":
            ds_attr = ds_attr.rename({coord_names[0]: "basin"})
        units_map = self._get_attribute_units()
        ds_attr = self._assign_units_to_dataset(ds_attr, units_map)
        cache_file = self.cache_dir.joinpath(self._attributes_cache_filename)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        ds_attr.to_netcdf(cache_file)
        print(f"Attributes cache written to: {cache_file}")

    def cache_attributes_to_zarr(self) -> None:
        import zarr
        fs = self._make_s3fs()
        uri = str(self.data_source_dir).rstrip("/")
        attr_base = f"{self._cloud_data_base(fs, uri)}/CAMELS_NZ_Catchment_Atrributes"
        dfs = []
        for i, fname in enumerate(self._ATTR_FILES):
            path = f"{attr_base}/{fname}".removeprefix("s3://")
            try:
                with fs.open(path) as fh:
                    raw = fh.read()
                df = pd.read_csv(
                    io.BytesIO(raw),
                    index_col=0, dtype={0: str}, encoding="utf-8-sig",
                )
                df.index = df.index.astype(str)
                # Every file repeats RID/StationName/latitude/longitude; AquaFetch
                # keeps them only from the first file and drops them elsewhere.
                if i > 0:
                    df = df.drop(
                        columns=["RID", "StationName", "latitude", "longitude"],
                        errors="ignore",
                    )
                dfs.append(df)
            except Exception as e:
                print(f"  WARN {fname}: {e}")
        static = pd.concat(dfs, axis=1)
        static = static.loc[~static.index.duplicated(keep="first")]
        stations = self.read_object_ids().tolist()
        static = static.reindex(stations)
        static.columns = self._clean_feature_names(list(static.columns))
        static = static.rename(
            columns={
                "uparea": "area_km2",
                "latitude": "lat",
                "longitude": "long",
                "elevation": "elev_gauge_m",
                "usaveslope": "slope_degrees",
            }
        )
        # NZ has no mean-precip attribute; derive p_mean from the timeseries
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
        fs = self._make_s3fs()
        uri = str(self.data_source_dir).rstrip("/")
        base = self._cloud_data_base(fs, uri)
        freq = "h" if self.timestep == "H" else "D"

        stations = self.read_object_ids().tolist()
        all_times = pd.date_range(self.default_t_range[0], self.default_t_range[1], freq=freq)
        n, nt = len(stations), len(all_times)
        times_ns = all_times.asi8
        all_vars = [row[3] for row in self._VAR_MAP]

        zarr_name = self._timeseries_cache_filename.replace(".nc", ".zarr")
        out, opts = self._zarr_path_and_opts(zarr_name, write=True)
        root = zarr.open_group(out, mode="w", storage_options=opts, zarr_format=2)

        # Pre-create coordinate arrays
        time_arr = root.create_array("time", shape=(nt,), chunks=(min(nt, 8760),), dtype="int64")
        time_arr[:] = times_ns
        time_arr.attrs["_ARRAY_DIMENSIONS"] = ["time"]
        time_arr.attrs["units"] = "nanoseconds since 1970-01-01"
        time_arr.attrs["calendar"] = "proleptic_gregorian"

        basin_arr = root.create_array("basin", shape=(n,), chunks=(n,), dtype=str)
        basin_arr[:] = stations
        basin_arr.attrs["_ARRAY_DIMENSIONS"] = ["basin"]

        # Pre-create all data arrays
        chunk_t = min(nt, 8760)
        for vn in all_vars:
            arr = root.create_array(vn, shape=(n, nt), chunks=(min(n, 50), chunk_t), dtype="float64")
            arr.attrs["_ARRAY_DIMENSIONS"] = ["basin", "time"]

        root.attrs["coordinates"] = "basin time"

        # Fill one variable at a time to limit memory usage
        for subfolder, prefix, col, zarr_vn in self._VAR_MAP:
            print(f"Reading {zarr_vn} ({n} stations)...")
            data = np.full((n, nt), np.nan, dtype="float64")
            ts_base = f"{base}/{self._cloud_var_folder(fs, base, subfolder)}"
            for i, stn in enumerate(tqdm(stations, desc=zarr_vn)):
                path = f"{ts_base}/{prefix}{stn}.csv".removeprefix("s3://")
                try:
                    with fs.open(path) as fh:
                        df = pd.read_csv(fh, index_col=0, na_values=["NA  "])
                    if col not in df.columns:
                        continue
                    # Release 5 uses ISO dates, except a few flow files with
                    # day-first slash dates (mirror aqua-fetch's parser).
                    first_date = str(df.index[0])
                    if "/" in first_date:
                        fmt = (
                            "%d/%m/%Y %H:%M"
                            if self.timestep == "H"
                            else "%d/%m/%Y"
                        )
                    else:
                        fmt = (
                            "%Y-%m-%d %H:%M:%S"
                            if self.timestep == "H"
                            else "%Y-%m-%d"
                        )
                    df.index = pd.to_datetime(df.index, format=fmt)
                    # Some station files carry duplicate timestamps, which
                    # breaks reindex; keep the first occurrence.
                    df = df[~df.index.duplicated(keep="first")]
                    values = pd.to_numeric(df[col], errors="coerce")
                    if col == "temperature":
                        # Release 5 publishes temperature in Kelvin.
                        values = values - 273.15
                    data[i] = values.reindex(all_times).values
                except Exception as e:
                    print(f"  WARN {stn}: {e}")
            root[zarr_vn][:] = data
            del data
            print(f"  -> written")

        self._write_zarr_units(root, "dynamic")
        print(f"Timeseries zarr written to: {out}")

    def _release_dataset_id(self) -> str:
        """Use a timestep-specific release namespace so H/D do not collide."""
        return f"camels_nz_{self.timestep.lower()}"

    @property
    def _attributes_cache_filename(self):
        return f"camels_nz_v5_{self.timestep.lower()}_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        return f"camels_nz_v5_{self.timestep.lower()}_timeseries.nc"

    @property
    def default_t_range(self):
        return ["1972-01-01", "2024-08-02"]

    # Static variable definitions for CAMELS-NZ
    # Note: specific_name should be the cleaned version (lowercase, no spaces)
    # as stored in the cache file after _clean_feature_names() processing
    _subclass_static_definitions = {
        "area": {"specific_name": "area_km2", "unit": "km^2"},
        "p_mean": {"specific_name": "p_mean", "unit": "mm/day"},
    }

    # Dynamic variable mapping for CAMELS-NZ
    _dynamic_variable_mapping = {
        StandardVariable.STREAMFLOW: {
            "default_source": "obs",
            "sources": {"obs": {"specific_name": "q_cms_obs", "unit": "m^3/s"}},
        },
        StandardVariable.PRECIPITATION: {
            "default_source": "default",
            "sources": {"default": {"specific_name": "pcp_mm", "unit": "mm/day"}},
        },
        StandardVariable.TEMPERATURE_MEAN: {
            "default_source": "default",
            "sources": {"default": {"specific_name": "airtemp_c_mean", "unit": "°C"}},
        },
        StandardVariable.POTENTIAL_EVAPOTRANSPIRATION: {
            "default_source": "default",
            "sources": {"default": {"specific_name": "pet_mm", "unit": "mm/day"}},
        },
        StandardVariable.RELATIVE_HUMIDITY: {
            "default_source": "default",
            "sources": {"default": {"specific_name": "rh_", "unit": "%"}},
        },
    }
