import os
from typing import Optional

import numpy as np
import pandas as pd
from hydrodataset import HydroDataset, StandardVariable
from aqua_fetch import CAMELS_GB



class CamelsGb(HydroDataset):

    _use_release_versioning = True
    _COL_MAP = {
        "precipitation_cehgear": "pcp_mm_cehgear",
        "precipitation_haduk":   "pcp_mm_haduk",
        "pet_chess":             "pet_mm_chess",
        "peti_chess":            "pet_mm_intercep_chess",
        "pet_hydrope":           "pet_mm_hydrope",
        "peti_hydrope":          "pet_mm_intercep_hydrope",
        "temperature_chess":     "airtemp_c_mean_chess",
        "temperature_haduk":     "airtemp_c_mean_haduk",
        "discharge_spec":        "q_mm_obs",
        "discharge_vol":         "q_cms_obs",
    }
    _ATTR_FILES = [
        "camels_gb_v2_climatic_attributes.csv",
        "camels_gb_v2_humaninfluence_attributes.csv",
        "camels_gb_v2_hydrogeology_attributes.csv",
        "camels_gb_v2_hydrologic_attributes.csv",
        "camels_gb_v2_hydrometry_attributes.csv",
        "camels_gb_v2_landcover_attributes.csv",
        "camels_gb_v2_soil_attributes.csv",
        "camels_gb_v2_topographic_attributes.csv",
    ]
    _DATA_REL = "CAMELS_GB/camels_gb_v2"
    _ATTR_REL = f"{_DATA_REL}/Catchment_Attributes"
    _TS_REL = f"{_DATA_REL}/Catchment_Timeseries/hydro-meteorological/daily"
    """CAMELS_GB dataset class extending RainfallRunoff.

    This class provides access to the CAMELS_GB dataset, which contains hourly
    hydrological and meteorological data for various watersheds.

    Attributes:
        region: Geographic region identifier
        download: Whether to download data automatically
        ds_description: Dictionary containing dataset file paths
    """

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
        """Initialize CAMELS_GB dataset using aqua-fetch's v2 release."""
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
            self.aqua_fetch = CAMELS_GB(uri, to_netcdf=False)

    def read_object_ids(self) -> np.ndarray:
        uri = str(self.data_source_dir).rstrip("/")
        ts_rel = self._TS_REL
        if self._is_cloud():
            fs = self._make_s3fs()
            names = [p.split("/")[-1] for p in fs.ls(f"{uri}/{ts_rel}".removeprefix("s3://"))]
        else:
            names = os.listdir(os.path.join(uri, *ts_rel.split("/")))
        ids = sorted(set(
            n.replace("camels_gb_v2_hydromet_daily_timeseries_", "").split("_")[0]
            for n in names
            if n.startswith("camels_gb_v2_hydromet_daily_timeseries_")
        ))
        return np.array(ids)

    def cache_attributes_to_zarr(self) -> None:
        import zarr
        import csv
        import io
        fs = self._make_s3fs()
        uri = str(self.data_source_dir).rstrip("/")
        base = f"{uri}/{self._ATTR_REL}"
        dfs = []
        for fname in self._ATTR_FILES:
            path = f"{base}/{fname}".removeprefix("s3://")
            try:
                with fs.open(path) as fh:
                    if fname.endswith("hydrometry_attributes.csv"):
                        data = fh.read()
                        if isinstance(data, bytes):
                            data = data.decode("utf-8")
                        rows = list(csv.reader(io.StringIO(data)))
                        header = rows[0]
                        nfields = len(header)
                        for i, row in enumerate(rows):
                            if len(row) <= nfields:
                                continue
                            if (
                                header[-1]
                                == "station_quality_hourlyflow_comment"
                                and len(row) == nfields + 1
                            ):
                                rows[i] = row[: nfields - 1] + [
                                    ",".join(row[nfields - 1 :])
                                ]
                            else:
                                raise ValueError(
                                    f"line {i + 1} of {fname} has "
                                    f"{len(row)} fields instead of {nfields}"
                                )
                        text = io.StringIO()
                        csv.writer(text).writerows(rows)
                        text.seek(0)
                        df = pd.read_csv(
                            text, index_col="gauge_id", dtype={"gauge_id": str}
                        )
                    else:
                        df = pd.read_csv(
                            fh, index_col="gauge_id", dtype={"gauge_id": str}
                        )
                df.index = df.index.astype(str)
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
                "area": "area_km2",
                "gauge_lat": "lat",
                "gauge_lon": "long",
            }
        )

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
        t_start = self.default_t_range[0].replace("-", "")
        t_end = self.default_t_range[1].replace("-", "")

        stations = self.read_object_ids().tolist()
        all_times = pd.date_range(self.default_t_range[0], self.default_t_range[1], freq="D")
        n, nt = len(stations), len(all_times)
        times_ns = all_times.asi8
        all_vars = list(self._COL_MAP.values())

        data: dict[str, np.ndarray] = {vn: np.full((n, nt), np.nan) for vn in all_vars}
        print(f"Reading {n} stations from OSS...")
        for i, stn in enumerate(tqdm(stations, desc="CAMELS_GB zarr")):
            fname = f"camels_gb_v2_hydromet_daily_timeseries_{stn}_{t_start}-{t_end}.csv"
            path = f"{ts_base}/{fname}".removeprefix("s3://")
            try:
                with fs.open(path) as fh:
                    df = pd.read_csv(fh, index_col="date", parse_dates=True)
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
        return "camels_gb_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        return "camels_gb_timeseries.nc"

    @property
    def default_t_range(self):
        return ["1970-10-01", "2022-09-30"]

    # get the information of features from dataset file"CAMELSGB_EIDC_SupportingDocumentation"
    _subclass_static_definitions = {
        "p_mean": {"specific_name": "p_mean", "unit": "mm/day"},
        "area": {"specific_name": "area_km2", "unit": "km^2"},
        "gauge_lat": {"specific_name": "lat", "unit": "degree"},
        "gauge_lon": {"specific_name": "long", "unit": "degree"},
        "elev_mean": {"specific_name": "elev_mean", "unit": "m"},
        "pet_mean": {"specific_name": "pet_mean", "unit": "mm/day"},
    }

    _dynamic_variable_mapping = {
        StandardVariable.STREAMFLOW: {
            "default_source": "hydrological",
            "sources": {
                "hydrological": {"specific_name": "q_cms_obs", "unit": "m^3/s"},
                "depth_based": {"specific_name": "q_mm_obs", "unit": "mm/day"},
            },
        },
        StandardVariable.PRECIPITATION: {
            "default_source": "cehgear",
            "sources": {
                "cehgear": {"specific_name": "pcp_mm_cehgear", "unit": "mm/day"},
                "haduk": {"specific_name": "pcp_mm_haduk", "unit": "mm/day"},
            },
        },
        StandardVariable.TEMPERATURE_MEAN: {
            "default_source": "chess",
            "sources": {
                "chess": {"specific_name": "airtemp_c_mean_chess", "unit": "°C"},
                "haduk": {"specific_name": "airtemp_c_mean_haduk", "unit": "°C"},
            },
        },
        StandardVariable.POTENTIAL_EVAPOTRANSPIRATION: {
            "default_source": "chess",
            "sources": {
                "chess": {"specific_name": "pet_mm_chess", "unit": "mm/day"},
                "hydrope": {"specific_name": "pet_mm_hydrope", "unit": "mm/day"},
                "with_interception_chess": {
                    "specific_name": "pet_mm_intercep_chess",
                    "unit": "mm/day",
                },
                "with_interception_hydrope": {
                    "specific_name": "pet_mm_intercep_hydrope",
                    "unit": "mm/day",
                },
            },
        },
    }
