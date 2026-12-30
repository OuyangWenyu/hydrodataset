import collections
import glob
import re
import warnings
from tqdm import tqdm
import xarray as xr
import os
from pathlib import Path
from typing import Union, Optional, Any
import tarfile
from urllib.request import urlopen
import pandas as pd
import numpy as np
from tzfpy import get_tz
from hydroutils import hydro_file
from hydrodataset import HydroDataset
from hydrodataset.exceptions import (
    DatasetNotReadyError,
    HydroDatasetError,
    VariableNotFoundError,
)
from hydrodataset.hydro_dataset import StandardVariable


class Caravan(HydroDataset):
    _use_release_versioning = True
    _release_uri_suffix = "/CARAVAN/Caravan/Caravan"
    _cloud_timeseries_zarr_name = "caravan_timeseries.zarr"
    _upstream_version = "0.3"

    def _release_dataset_id(self) -> str:
        """Keep region-specific Caravan releases separate from Global."""
        if getattr(self, "region", "Global") == "Global":
            return "caravan"
        return f"caravan_{str(self.region).lower()}"

    def __init__(
        self,
        uri: str,
        region: Optional[str] = None,
        *,
        release: Optional[str] = None,
        read_only: bool = False,
        storage_options: Optional[dict] = None,
        attributes_uri: Optional[str] = None,
        timeseries_uri: Optional[str] = None,
    ) -> None:
        """
        Initialization for Caravan dataset

        Note: the newest Caravan release is Version 1.6, but this reader still
        downloads Version 0.3 (Zenodo record 7944025).

        Parameters
        ----------
        uri
            absolute path where we put the dataset (from resolve_data_path)
        region
            the region can be US, AUS, BR, CL, GB, CE, NA (North America, meaning HYSETS)
        """
        # data_path is now an absolute URI from the resolver; use it directly.
        super().__init__(
            uri,
            release=release,
            read_only=read_only,
            storage_options=storage_options,
            attributes_uri=attributes_uri,
            timeseries_uri=timeseries_uri,
        )
        self.region = "Global" if region is None else region
        region_name_dict = self.region_name_dict
        if self.region == "Global":
            self.region_data_name = list(region_name_dict.values())
        else:
            self.region_data_name = region_name_dict[self.region]
        # cloud path: skip local-filesystem describe/checks; cache_*_to_zarr
        # reads raw files from OSS directly
        if str(uri).startswith("s3://"):
            return
        self.data_source_description = self.set_data_source_describe()
        try:
            self.is_data_ready()
        except FileNotFoundError as e:
            warnings.warn(e)
            print("Downloading dataset...")
            self.download_data_source()
            print("Dataset downloaded successfully.")
            print("Checking if dataset is ready...")
            self.is_data_ready()
            print("Dataset is ready.")
        self.sites = self.read_site_info()

    @property
    def _attributes_cache_filename(self):
        return "caravan_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        """
        Get glob pattern to match batch cache files.

        Returns
        -------
        str
            Glob pattern to match all batch cache files for the region(s)
        """
        region_name = self.region_data_name
        if isinstance(region_name, list):
            # Match all regions: caravan_*_timeseries_batch_*.nc
            return str(self.cache_dir.joinpath("caravan_*_timeseries_batch_*.nc"))
        else:
            # Match specific region: caravan_{region}_timeseries_batch_*.nc
            return str(
                self.cache_dir.joinpath(f"caravan_{region_name}_timeseries_batch_*.nc")
            )

    @property
    def default_t_range(self):
        return ["1981-01-01", "2020-12-31"]

    @property
    def region_name_dict(self):
        return {
            "US": "camels",
            "AUS": "camelsaus",
            "BR": "camelsbr",
            "CL": "camelscl",
            "GB": "camelsgb",
            "NA": "hysets",
            "CE": "lamah",
        }

    _subclass_static_definitions = {
        "area": {"specific_name": "area", "unit": "km^2"},
        "p_mean": {"specific_name": "p_mean", "unit": "mm/day"},
    }
    _dynamic_variable_mapping = {
        StandardVariable.STREAMFLOW: {
            "default_source": "each_region",
            "sources": {
                "each_region": {"specific_name": "streamflow", "unit": "mm/day"}
            },
        },
        StandardVariable.PRECIPITATION: {
            "default_source": "each_region",
            "sources": {
                "each_region": {
                    "specific_name": "total_precipitation_sum",
                    "unit": "mm/day",
                },
            },
        },
        StandardVariable.TEMPERATURE_MAX: {
            "default_source": "each_region",
            "sources": {
                "each_region": {"specific_name": "temperature_2m_max", "unit": "°C"},
            },
        },
        StandardVariable.TEMPERATURE_MIN: {
            "default_source": "each_region",
            "sources": {
                "each_region": {"specific_name": "temperature_2m_min", "unit": "°C"},
            },
        },
        StandardVariable.SOLAR_RADIATION: {
            "default_source": "each_region",
            "sources": {
                "each_region": {
                    "specific_name": "surface_net_solar_radiation_mean",
                    "unit": "W/m^2",
                },
            },
        },
        StandardVariable.SNOW_WATER_EQUIVALENT: {
            "default_source": "each_region",
            "sources": {
                "each_region": {
                    "specific_name": "snow_depth_water_equivalent_mean",
                    "unit": "mm/day",
                },
            },
        },
        StandardVariable.POTENTIAL_EVAPOTRANSPIRATION: {
            "default_source": "each_region",
            "sources": {
                "each_region": {
                    "specific_name": "potential_evaporation_sum",
                    "unit": "mm/day",
                }
            },
        },
    }

    def get_name(self):
        return "Caravan_" + self.region

    def set_data_source_describe(self) -> collections.OrderedDict:
        """
        Introduce the files in the dataset and list their location in the file system

        Returns
        -------
        collections.OrderedDict
            the description for Caravan
        """
        dataset_dir = self._base_dir()

        # We use A_basins_total_upstrm
        # shp file of basins
        if self.region == "Global":
            shp_dir = os.path.join(dataset_dir, "shapefiles")
        else:
            shp_dir = os.path.join(dataset_dir, "shapefiles", self.region_data_name)
        # read the shp in this dir
        shp_files = [f for f in os.listdir(shp_dir) if f.endswith(".shp")]

        if len(shp_files) != 1:
            raise ValueError(
                f"Expected one shapefile in {shp_dir}, found {len(shp_files)}"
            )
        shp_file_path = os.path.join(shp_dir, shp_files[0])
        # config of flow data
        flow_dir = os.path.join(dataset_dir, "timeseries", "netcdf")
        forcing_dir = flow_dir
        attr_dir = os.path.join(dataset_dir, "attributes")
        ts_csv_dir = os.path.join(dataset_dir, "timeseries", "csv")
        # Caravan is downloaded as Version 0.3 (Zenodo record 7944025); the
        # newer Version 1.6 release is not integrated yet.
        download_url = "https://zenodo.org/record/7944025/files/Caravan.zip"
        return collections.OrderedDict(
            DATASET_DIR=dataset_dir,
            FLOW_DIR=flow_dir,
            FORCING_DIR=forcing_dir,
            TS_CSV_DIR=ts_csv_dir,
            ATTR_DIR=attr_dir,
            BASINS_SHP_FILE=shp_file_path,
            DOWNLOAD_URL=download_url,
        )

    def _base_dir(self):
        # data_source_dir is the resolved absolute path from the resolver.
        # The registry path must point directly to where the data lives
        # (e.g. CARAVAN/Caravan/Caravan after Zenodo zip extraction).
        return str(self.data_source_dir)

    def download_data_source(self) -> None:
        """
        Download dataset.

        Returns
        -------
        None
        """
        # download_data_source requires local filesystem operations.
        # S3 URIs are not supported — skip with a clear message.
        data_dir = self.data_source_dir
        if isinstance(data_dir, str) and data_dir.startswith("s3://"):
            print(f"download_data_source not supported for S3 URI: {data_dir}")
            return
        data_dir = Path(data_dir)
        dataset_config = self.data_source_description
        data_dir.mkdir(exist_ok=True)
        # Download the zip to the CARAVAN root (2 levels up from the data dir),
        # not to the data directory itself.
        # data_source_dir is e.g. {root}/CARAVAN/Caravan/Caravan,
        # so parent.parent gives {root}/CARAVAN.
        download_dir = data_dir.parent.parent
        download_dir.mkdir(exist_ok=True)
        url = dataset_config["DOWNLOAD_URL"]
        fzip = Path(download_dir, url.rsplit("/", 1)[1])
        if fzip.exists():
            with urlopen(url) as response:
                if int(response.info()["Content-length"]) != fzip.stat().st_size:
                    fzip.unlink()
        to_dl = []
        if not Path(download_dir, url.rsplit("/", 1)[1]).exists():
            to_dl.append(url)
        hydro_file.download_zip_files(to_dl, download_dir)
        # It seems that there is sth. wrong with hysets_06444000.nc
        try:
            hydro_file.zip_extract(dataset_config["DATASET_DIR"])
        except tarfile.ReadError:
            Warning("Please manually unzip the file.")

    def is_data_ready(self):
        """Check if the data is ready to be read"""
        if not os.path.exists(self.data_source_description["DATASET_DIR"]):
            raise FileNotFoundError(
                f"Dataset is not found in {self.data_source_description['DATASET_DIR']}"
            )
        if not os.path.exists(self.data_source_description["FLOW_DIR"]):
            raise FileNotFoundError(
                f"Flow data is not found in {self.data_source_description['FLOW_DIR']}"
            )
        if not os.path.exists(self.data_source_description["FORCING_DIR"]):
            raise FileNotFoundError(
                f"Forcing data is not found in {self.data_source_description['FORCING_DIR']}"
            )
        if not os.path.exists(self.data_source_description["ATTR_DIR"]):
            raise FileNotFoundError(
                f"Attributes data is not found in {self.data_source_description['ATTR_DIR']}"
            )

    def read_site_info(self) -> pd.DataFrame:
        """
        Read the basic information of gages in dataset

        Returns
        -------
        pd.DataFrame
            basic info of gages
        """
        if self.region == "Global":
            attr = []
            for region in self.region_data_name:
                site_file = os.path.join(
                    self.data_source_description["ATTR_DIR"],
                    region,
                    "attributes_caravan_" + region + ".csv",
                )
                attr_region = pd.read_csv(site_file, sep=",")
                attr.append(attr_region)
            return pd.concat(attr)
        site_file = os.path.join(
            self.data_source_description["ATTR_DIR"],
            self.region_data_name,
            "attributes_caravan_" + self.region_data_name + ".csv",
        )
        return pd.read_csv(site_file, sep=",")

    def get_constant_cols(self) -> np.array:
        """
        all readable attrs

        Returns
        -------
        np.array
            attribute types
        """
        if self.region == "Global":
            attr_types = []
            for region in self.region_data_name:
                attr_indices = self._attr_columns_region(region)
                attr_types.append(attr_indices)
            return np.unique(np.concatenate(attr_types))
        return self._attr_columns_region(self.region_data_name)

    def _attr_columns_region(self, region):
        attr_file1 = os.path.join(
            self.data_source_description["DATASET_DIR"],
            "attributes",
            region,
            "attributes_caravan_" + region + ".csv",
        )
        attr_indices_data1 = pd.read_csv(attr_file1, sep=",")
        attr_file2 = os.path.join(
            self.data_source_description["DATASET_DIR"],
            "attributes",
            region,
            "attributes_hydroatlas_" + region + ".csv",
        )
        attr_indices_data2 = pd.read_csv(attr_file2, sep=",")
        attr_file3 = os.path.join(
            self.data_source_description["DATASET_DIR"],
            "attributes",
            region,
            "attributes_other_" + region + ".csv",
        )
        attr_indices_data3 = pd.read_csv(attr_file3, sep=",")
        return np.array(
            attr_indices_data1.columns.values[1:].tolist()
            + attr_indices_data2.columns.values[1:].tolist()
            + attr_indices_data3.columns.values[1:].tolist()
        )

    def get_relevant_cols(self) -> np.array:
        """
        all readable forcing types, also including streamflow

        Returns
        -------
        np.array
            forcing types
        """
        if self.region == "Global":
            forcing_types = []
            for region in self.region_data_name:
                forcing_dir = os.path.join(
                    self.data_source_description["FORCING_DIR"],
                    region,
                )
                if not (files := os.listdir(forcing_dir)):
                    raise FileNotFoundError("No files found in the directory.")
                first_file = files[0]
                file_path = os.path.join(forcing_dir, first_file)
                data = xr.open_dataset(file_path)
                forcing_types.append(list(data.data_vars))
            return np.unique(np.concatenate(forcing_types))
        forcing_dir = os.path.join(
            self.data_source_description["FORCING_DIR"],
            self.region_data_name,
        )
        if not (files := os.listdir(forcing_dir)):
            raise FileNotFoundError("No files found in the directory.")
        first_file = files[0]
        file_path = os.path.join(forcing_dir, first_file)

        if files := os.listdir(forcing_dir):
            first_file = files[0]
            file_path = os.path.join(forcing_dir, first_file)
            data = xr.open_dataset(file_path)
        else:
            raise FileNotFoundError("No files found in the directory.")
        return np.array(list(data.data_vars))

    def get_target_cols(self) -> np.array:
        """
        the target vars are streamflows

        Returns
        -------
        np.array
            streamflow types
        """
        return np.array(["streamflow"])

    def read_object_ids(self, **kwargs: Any) -> np.array:
        """
        read station ids

        Parameters
        ----------
        **kwargs
            optional params if needed

        Returns
        -------
        np.array
            gage/station ids
        """
        if self._is_cloud():
            fs = self._make_s3fs()
            uri = str(self.data_source_dir).rstrip("/")
            regions = self.region_data_name
            if not isinstance(regions, list):
                regions = [regions]
            ids = []
            for region in regions:
                path = f"{uri}/attributes/{region}/attributes_caravan_{region}.csv".removeprefix("s3://")
                with fs.open(path) as fh:
                    ids.extend(pd.read_csv(fh, usecols=["gauge_id"])["gauge_id"].tolist())
            return np.array(ids)
        return self.sites["gauge_id"].values

    def _cloud_regions(self) -> list:
        regions = self.region_data_name
        return regions if isinstance(regions, list) else [regions]

    def cache_attributes_to_zarr(self) -> None:
        import zarr

        fs = self._make_s3fs()
        uri = str(self.data_source_dir).rstrip("/")

        def _read(region, kind):
            path = f"{uri}/attributes/{region}/attributes_{kind}_{region}.csv".removeprefix("s3://")
            with fs.open(path) as fh:
                df = pd.read_csv(fh, index_col="gauge_id")
            df.index = df.index.astype(str)
            return df

        region_frames = []
        for region in self._cloud_regions():
            parts = [_read(region, k) for k in ("caravan", "hydroatlas", "other")]
            rdf = pd.concat(parts, axis=1)
            rdf = rdf.loc[:, ~rdf.columns.duplicated(keep="first")]
            region_frames.append(rdf)
        static = pd.concat(region_frames, axis=0)
        static = static.loc[~static.index.duplicated(keep="first")]
        static.columns = self._clean_feature_names(list(static.columns))
        static = static.loc[:, ~static.columns.duplicated(keep="first")]

        zarr_name = self._attributes_cache_filename.replace(".nc", ".zarr")
        out, opts = self._zarr_path_and_opts(zarr_name, write=True)
        ids = static.index.tolist()
        n = len(ids)
        root = zarr.open_group(out, mode="w", storage_options=opts, zarr_format=2)
        for col in static.columns:
            vals = static[col].values.astype(str) if static[col].dtype == object else static[col].values
            arr = root.create_array(col, shape=(n,), chunks=(n,), dtype=vals.dtype)
            arr[:] = vals
            arr.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
        basin_arr = root.create_array("basin", shape=(n,), chunks=(n,), dtype=str)
        basin_arr[:] = ids
        basin_arr.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
        root.attrs["coordinates"] = "basin"
        self._write_zarr_units(root, "static")
        print(f"Attributes zarr written to: {out}")

    def cache_timeseries_to_zarr(self, batch_size: int = 300) -> None:
        import zarr

        fs = self._make_s3fs()
        uri = str(self.data_source_dir).rstrip("/")

        stations = self.read_object_ids().tolist()
        n = len(stations)
        all_times = pd.date_range(self.default_t_range[0], self.default_t_range[1], freq="D")
        nt = len(all_times)
        times_ns = all_times.asi8

        cleaned_var_lst = []
        for info in self._dynamic_variable_mapping.values():
            for s in info["sources"].values():
                if s["specific_name"] not in cleaned_var_lst:
                    cleaned_var_lst.append(s["specific_name"])

        zarr_name = self._attributes_cache_filename.replace("_attributes.nc", "_timeseries.zarr")
        out, opts = self._zarr_path_and_opts(zarr_name, write=True)
        chunk_t = min(nt, 365)
        chunk_b = min(batch_size, n)
        root = zarr.open_group(out, mode="a", storage_options=opts, zarr_format=2)
        if "basin" not in root:
            for vn in cleaned_var_lst:
                arr = root.create_array(vn, shape=(n, nt), chunks=(chunk_b, chunk_t),
                                        dtype="float64", fill_value=np.nan)
                arr.attrs["_ARRAY_DIMENSIONS"] = ["basin", "time"]
            time_arr = root.create_array("time", shape=(nt,), chunks=(chunk_t,), dtype="int64")
            time_arr[:] = times_ns
            time_arr.attrs["_ARRAY_DIMENSIONS"] = ["time"]
            time_arr.attrs["units"] = "nanoseconds since 1970-01-01"
            time_arr.attrs["calendar"] = "proleptic_gregorian"
            basin_arr = root.create_array("basin", shape=(n,), chunks=(n,), dtype=str)
            basin_arr[:] = stations
            basin_arr.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
            prog = root.create_array("_progress", shape=(n,), chunks=(n,), dtype="int8", fill_value=0)
            prog[:] = 0
            prog.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
            root.attrs["coordinates"] = "basin time"
        progress = root["_progress"]

        n_batches = (n + batch_size - 1) // batch_size
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            bnum = start // batch_size + 1
            if all(progress[start:end]):
                print(f"Batch {bnum}/{n_batches}: already done, skipping")
                continue
            print(f"Batch {bnum}/{n_batches}: {end-start} stations ...")
            buffers = {vn: np.full((end - start, nt), np.nan) for vn in cleaned_var_lst}
            for j, stn in enumerate(tqdm(stations[start:end], desc=f"batch {bnum}")):
                region = str(stn).rsplit("_", 1)[0]
                path = f"{uri}/timeseries/csv/{region}/{stn}.csv".removeprefix("s3://")
                try:
                    with fs.open(path) as fh:
                        df = pd.read_csv(fh, index_col="date", parse_dates=True)
                    df = df[~df.index.duplicated(keep="first")]
                    df.columns = self._clean_feature_names(list(df.columns))
                    df = df.reindex(all_times)
                    for vn in cleaned_var_lst:
                        if vn in df.columns:
                            buffers[vn][j] = pd.to_numeric(df[vn], errors="coerce").values
                except Exception as e:
                    print(f"  WARN {stn}: {e}")
            for vn in cleaned_var_lst:
                root[vn][start:end, :] = buffers[vn]
            progress[start:end] = 1
            print(f"Batch {bnum}/{n_batches}: done")
        self._write_zarr_units(root, "dynamic")
        print(f"Timeseries zarr written to: {out}")

    def read_target_cols(
        self,
        gage_id_lst: Union[list, np.array] = None,
        t_range: list = None,
        target_cols: Union[list, np.array] = None,
        **kwargs: Any,
    ) -> np.array:
        if self.region == "Global":
            return self._read_timeseries_data_global(
                "FLOW_DIR", gage_id_lst, t_range, target_cols
            )
        return self._read_timeseries_data("FLOW_DIR", gage_id_lst, t_range, target_cols)

    def _read_timeseries_data_global(self, dir_name, gage_id_lst, t_range, var_lst):
        ts_dir = self.data_source_description[dir_name]
        if gage_id_lst is None:
            gage_id_lst = self.read_object_ids()
        # Find matching file paths
        file_paths = []
        for region in self.region_data_name:
            for file_name in gage_id_lst:
                file_path = os.path.join(ts_dir, region, file_name) + ".nc"
                if os.path.isfile(file_path):
                    file_paths.append(file_path)
        datasets = [
            xr.open_dataset(path).assign_coords(gauge_id=name)
            for path, name in zip(file_paths, gage_id_lst)
        ]
        # Concatenate the datasets along the new dimension
        data = xr.concat(datasets, dim="gauge_id").sortby("gauge_id")
        if t_range is not None:
            data = data.sel(date=slice(t_range[0], t_range[1]))
        if var_lst is None:
            if dir_name == "FLOW_DIR":
                var_lst = self.get_target_cols()
            else:
                var_lst = self.get_relevant_cols()
        return data[var_lst]

    def read_relevant_cols(
        self,
        gage_id_lst: Optional[list] = None,
        t_range: Optional[list] = None,
        var_lst: Optional[list] = None,
        forcing_type: str = "era5land",
        **kwargs: Any,
    ) -> np.ndarray:
        """_summary_

        Parameters
        ----------
        gage_id_lst : list, optional
            _description_, by default None
        t_range : list, optional
            A special notice is that for xarray, the time range is [start, end] which is a closed interval.
        var_lst : list, optional
            _description_, by default None
        forcing_type : str, optional
            _description_, by default "daymet"

        Returns
        -------
        np.ndarray
            _description_
        """
        if self.region == "Global":
            return self._read_timeseries_data_global(
                "FORCING_DIR", gage_id_lst, t_range, var_lst
            )
        return self._read_timeseries_data("FORCING_DIR", gage_id_lst, t_range, var_lst)

    def _read_timeseries_data(self, dir_name, gage_id_lst, t_range, var_lst):
        ts_dir = self.data_source_description[dir_name]
        if gage_id_lst is None:
            gage_id_lst = self.read_object_ids()
        # Find matching file paths
        file_paths = []
        for file_name in gage_id_lst:
            file_path = os.path.join(ts_dir, self.region_data_name, file_name) + ".nc"
            if os.path.isfile(file_path):
                file_paths.append(file_path)
        datasets = [
            xr.open_dataset(path).assign_coords(gauge_id=name)
            for path, name in zip(file_paths, gage_id_lst)
        ]
        # Concatenate the datasets along the new dimension
        data = xr.concat(datasets, dim="gauge_id").sortby("gauge_id")
        if t_range is not None:
            data = data.sel(date=slice(t_range[0], t_range[1]))
        if var_lst is None:
            if dir_name == "FLOW_DIR":
                var_lst = self.get_target_cols()
            else:
                var_lst = self.get_relevant_cols()
        return data[var_lst]

    def read_constant_cols(
        self,
        gage_id_lst: Optional[list] = None,
        var_lst: Optional[list] = None,
        is_return_dict: bool = False,
        **kwargs: Any,
    ) -> Union[dict, np.ndarray]:
        """
        Read Attributes data

        Parameters
        ----------
        gage_id_lst
            station ids
        var_lst
            attribute variable types
        is_return_dict
            if true, return var_dict and f_dict for CAMELS_US
        Returns
        -------
        Union[tuple, np.array]
            if attr var type is str, return factorized data.
            When we need to know what a factorized value represents,
            we need return a tuple;
            otherwise just return an array
        """
        if self.region == "Global":
            return self._read_constant_cols_global(var_lst, gage_id_lst, is_return_dict)
        data = self._read_attr_files_1region(
            self.region_data_name, gage_id_lst, var_lst
        )
        return data.to_dict("index") if is_return_dict else data.values

    def _read_attr_files_1region(self, region, gage_id_lst, var_lst):
        """When gage_id_lst is None, we read all gages in this region;
        when var_lst is None, we read all attributes in this region

        Parameters
        ----------
        region : str
            region name
        gage_id_lst : list
            gage ids
        var_lst : list
            attribute variable types

        Returns
        -------
        pd.DataFrame
            attributes data
        """
        attr_file1 = os.path.join(
            self.data_source_description["DATASET_DIR"],
            "attributes",
            region,
            "attributes_caravan_" + region + ".csv",
        )
        attr_file2 = os.path.join(
            self.data_source_description["DATASET_DIR"],
            "attributes",
            region,
            "attributes_hydroatlas_" + region + ".csv",
        )
        attr_file3 = os.path.join(
            self.data_source_description["DATASET_DIR"],
            "attributes",
            region,
            "attributes_other_" + region + ".csv",
        )
        data1 = pd.read_csv(attr_file1, sep=",", dtype={"gauge_id": str})
        data1 = data1.set_index("gauge_id")
        data2 = pd.read_csv(attr_file2, sep=",", dtype={"gauge_id": str})
        data2 = data2.set_index("gauge_id")
        data3 = pd.read_csv(attr_file3, sep=",", dtype={"gauge_id": str})
        data3 = data3.set_index("gauge_id")
        data = pd.concat([data1, data2, data3], axis=1)
        if gage_id_lst is not None:
            data = data.loc[gage_id_lst]
        if var_lst is not None:
            data = data.loc[:, var_lst]
        return data

    def _read_constant_cols_global(self, var_lst, gage_id_lst, is_return_dict):
        attr = []
        if var_lst is None:
            var_lst = self.get_constant_cols()
        if gage_id_lst is None:
            gage_id_lst = self.read_object_ids()
        for region in self.region_data_name:
            # as the gage_id may come from different regions, to avoid error, we set gage_id_lst=None
            attr_indices_data = self._read_attr_files_1region(
                region, gage_id_lst=None, var_lst=var_lst
            )
            gage_in_this_region = np.intersect1d(
                attr_indices_data.index.values, gage_id_lst
            )
            if gage_in_this_region.size > 0:
                attr_indices_data = attr_indices_data.loc[gage_in_this_region]
                attr_indices_data = attr_indices_data.loc[:, var_lst]
                attr.append(attr_indices_data)
        data = pd.concat(attr)
        return data.to_dict("index") if is_return_dict else data.values

    def read_mean_prep(self, object_ids: Optional[list] = None) -> np.array:
        return self.read_constant_cols(object_ids, ["p_mean"], is_return_dict=False)

    def cache_attributes_xrdataset(self) -> None:
        """cache attributes in xr dataset"""
        import pint_xarray  # noqa
        import pint
        from pint import UnitRegistry

        data = self.read_constant_cols()
        basin_ids = self.read_object_ids()
        var_names = self.get_constant_cols()
        assert all(x <= y for x, y in zip(basin_ids, basin_ids[1:]))
        if self.region == "Global":
            # for all attrs reading in Global mode, all attrs are sorted
            assert all(x <= y for x, y in zip(var_names, var_names[1:]))
        ds = xr.Dataset(
            {var: (["basin"], data[:, i]) for i, var in enumerate(var_names)},
            coords={"basin": basin_ids},
        )
        units_dict = {attribute: "" for attribute in var_names}
        # Define a dictionary for the provided attribute patterns and their units
        # https://data.hydrosheds.org/file/technical-documentation/BasinATLAS_Catalog_v10.pdf
        units_mapping = {
            "dis_m3_": "cubic meters/second",
            "run_mm_": "millimeters",
            "inu_pc_": "percent cover",
            "lka_pc_": "percent cover (x10)",
            "lkv_mc_": "million cubic meters",
            "rev_mc_": "million cubic meters",
            "dor_pc_": "percent (x10)",
            "ria_ha_": "hectares",
            "riv_tc_": "thousand cubic meters",
            "gwt_cm_": "centimeters",
            "ele_mt_": "meters a.s.l.",
            "slp_dg_": "degrees (x10)",
            "sgr_dk_": "decimeters per km",
            "clz_cl_": "classes (18)",
            "cls_cl_": "classes (125)",
            "tmp_dc_": "degrees Celsius (x10)",
            "pre_mm_": "millimeters",
            "pet_mm_": "millimeters",
            "aet_mm_": "millimeters",
            "ari_ix_": "index value (x100)",
            "cmi_ix_": "index value (x100)",
            "snw_pc_": "percent cover",
            "glc_cl_": "classes (22)",
            "glc_pc_": "percent cover",
            "pnv_cl_": "classes (15)",
            "pnv_pc_": "percent cover",
            "wet_cl_": "classes (12)",
            "wet_pc_": "percent cover",
            "for_pc_": "percent cover",
            "crp_pc_": "percent cover",
            "pst_pc_": "percent cover",
            "ire_pc_": "percent cover",
            "gla_pc_": "percent cover",
            "prm_pc_": "percent cover",
            "pac_pc_": "percent cover",
            "tbi_cl_": "classes (14)",
            "tec_cl_": "classes (846)",
            "fmh_cl_": "classes (13)",
            "fec_cl_": "classes (426)",
            "cly_pc_": "percent",
            "slt_pc_": "percent",
            "snd_pc_": "percent",
            "soc_th_": "tonnes/hectare",
            "swc_pc_": "percent",
            "lit_cl_": "classes (16)",
            "kar_pc_": "percent cover",
            "ero_kh_": "kg/hectare per year",
            "pop_ct_": "count (thousands)",
            "ppd_pk_": "people per km²",
            "urb_pc_": "percent cover",
            "nli_ix_": "index value (x100)",
            "rdd_mk_": "meters per km²",
            "hft_ix_": "index value (x10)",
            "gad_id_": "ID number",
            "gdp_ud_": "US dollars",
            "hdi_ix_": "index value (x1000)",
        }

        # Update the attributes_dict based on the units_mapping
        for key_pattern, unit in units_mapping.items():
            for key in units_dict:
                if key.startswith(key_pattern):
                    units_dict[key] = unit

        # for attrs not from hydroatlas in caravan, we directly set pint unit
        units_dict["area"] = "km^2"
        units_dict["area_fraction_used_for_aggregation"] = (
            "dimensionless"  # this one is from atlas but not specified in the document
        )
        units_dict["aridity"] = "dimensionless"
        units_dict["country"] = "dimensionless"
        units_dict["frac_snow"] = "dimensionless"
        units_dict["gauge_lat"] = "degree"
        units_dict["gauge_lon"] = "degree"
        units_dict["gauge_name"] = "dimensionless"
        units_dict["high_prec_dur"] = "day"
        units_dict["high_prec_freq"] = "day/year"
        units_dict["low_prec_dur"] = "day"
        units_dict["low_prec_freq"] = "day/year"
        units_dict["moisture_index"] = "dimensionless"
        units_dict["p_mean"] = "mm/year"
        units_dict["pet_mean"] = "mm/year"
        units_dict["seasonality"] = "dimensionless"

        # Reinitialize unit registry and unit mapping dictionary
        ureg = UnitRegistry()

        pint_unit_mapping = {
            "cubic meters/second": "m^3/s",
            "millimeters": "millimeter",
            "percent cover": "percent",
            "percent cover (x10)": "1e-1 * percent",
            "million cubic meters": "1e6 * m^3",
            "thousand cubic meters": "1e3 * m^3",
            "centimeters": "centimeter",
            "meters a.s.l.": "meter",
            "degrees (x10)": "1e-1 * degree",
            "decimeters per km": "decimeter/km",
            "classes (18)": "dimensionless",
            "classes (125)": "dimensionless",
            "degrees Celsius (x10)": "degree_Celsius",
            "index value (x100)": "1e-2",
            "classes (22)": "dimensionless",
            "classes (15)": "dimensionless",
            "classes (12)": "dimensionless",
            "classes (14)": "dimensionless",
            "classes (846)": "dimensionless",
            "classes (13)": "dimensionless",
            "classes (426)": "dimensionless",
            "percent": "percent",
            "tonnes/hectare": "tonne/hectare",
            "kg/hectare per year": "kg/hectare/year",
            "count (thousands)": "1e3",
            "people per km²": "1/km^2",
            "index value (x1000)": "1e-3",
            "meters per km²": "meter/km^2",
            "index value (x10)": "1e-1",
            "US dollars": "dimensionless",
            "ID number": "dimensionless",
        }

        # Validate each unit in the unit_mapping dictionary
        valid_units = {}
        invalid_units = {}

        for provided_unit, pint_unit in pint_unit_mapping.items():
            try:
                ureg.parse_expression(pint_unit)
                valid_units[provided_unit] = pint_unit
            except pint.errors.UndefinedUnitError:
                invalid_units[provided_unit] = pint_unit

        converted_units = {
            var: pint_unit_mapping.get(unit, unit) for var, unit in units_dict.items()
        }
        assert list(units_dict.keys()) == list(
            converted_units.keys()
        ), "The keys of the dictionaries don't match or are not in the same order!"

        # for tmp_dc_ variable, we can't convert its unit to 0.1 * degree_Celsius
        # hence we turn its value to degree_Celsius
        for var in ds.data_vars:
            if var.startswith("tmp_dc_"):
                ds[var] = ds[var] * 0.1

        # Assign units to the variables in the Dataset
        for var_name in converted_units:
            if var_name in ds.data_vars:
                ds[var_name].attrs["units"] = converted_units[var_name]
        cache_attr_file = self.cache_dir.joinpath(self._attributes_cache_filename)
        ds.to_netcdf(cache_attr_file)

    def cache_xrdataset(self, **kwargs: Any) -> None:
        """
        Save all attr data in a netcdf file in the cache directory,
        ts data are already nc format

        Parameters
        ----------
        checkregion : str, optional
            as my experience, the dameged file is in hysets, by default "hysets"
        """
        checkregion = kwargs.get("checkregion", "hysets")
        warnings.warn("Check you units of all variables")
        self.cache_attributes_xrdataset()
        self.cache_timeseries_xrdataset(checkregion)

    def read_timeseries(
        self,
        region: str,
        basin_ids: Optional[list] = None,
        t_range_list: Optional[list] = None,
        var_lst: Optional[list] = None,
    ) -> np.ndarray:
        """
        Read time-series data from csv files

        Parameters
        ----------
        region
            the region can be US, AUS, BR, CL, GB, CE, NA (North America, meaning HYSETS)
        basin_ids
            station ids
        t_range
            time range
        var_lst
            relevant columns

        Returns
        -------
        np.array
            time-series data
        """
        if basin_ids is None:
            basin_ids = self.read_object_ids()
        if var_lst is None:
            var_lst = self.get_relevant_cols()
        if t_range_list is None:
            t_range_list = self.default_t_range
        ts_dir = self.data_source_description["TS_CSV_DIR"]
        t_range = pd.date_range(start=t_range_list[0], end=t_range_list[-1], freq="1D")
        nt = len(t_range)
        x = np.full([len(basin_ids), nt, len(var_lst)], np.nan)

        for k in tqdm(range(len(basin_ids)), desc="Reading timeseries data"):
            ts_file = os.path.join(
                ts_dir,
                region,
                basin_ids[k] + ".csv",
            )
            ts_data = pd.read_csv(ts_file, engine="c")
            date = pd.to_datetime(ts_data["date"]).values
            [_, ind1, ind2] = np.intersect1d(date, t_range, return_indices=True)
            for j in range(len(var_lst)):
                x[k, ind2, j] = ts_data[var_lst[j]][ind1].values
        return x

    def _get_unit_json(self, onebasinid: str, region_name: str) -> dict:
        ancfile4unit = os.path.join(
            self.data_source_description["FLOW_DIR"],
            region_name,
            f"{onebasinid}.nc",
        )
        anc4unit = xr.open_dataset(ancfile4unit)
        data_string = anc4unit.Units

        # Convert string to dictionary
        result_dict = {}
        lines = data_string.strip().split("\n")
        for line in lines:
            key, value = line.split(": ")
            unit = value.split("[")[-1].strip("]")

            # Convert to mm/day if the unit is mm
            if unit == "mm":
                unit = "mm/day"

            result_dict[key] = unit
        dataset_variable_names = list(anc4unit.data_vars.keys())
        default_unit = "dimensionless"
        # Update result_dict for matching variables
        for var in dataset_variable_names:
            matched = False
            for key, unit in result_dict.items():
                if key in var:  # Check if the key is a substring of the variable name
                    result_dict[var] = unit
                    matched = True
                    break
            if not matched:  # If no match is found, assign the default unit
                result_dict[var] = default_unit
        # streamflow's unit is same as prcp, we directly set it to mm/day
        result_dict["streamflow"] = "mm/day"
        return result_dict

    def cache_timeseries_xrdataset(
        self, checkregion: Optional[str] = None, **kwargs: Any
    ) -> None:
        if checkregion is not None:
            regions = self.region_data_name if checkregion == "all" else [checkregion]
            self._check_data(regions)

        if isinstance(self.region_data_name, str):
            region_data_name = [self.region_data_name]
        else:
            region_data_name = self.region_data_name
        for region in region_data_name:
            # all files are too large to read in memory, hence we read them region by region
            site_file = os.path.join(
                self.data_source_description["ATTR_DIR"],
                region,
                "attributes_caravan_" + region + ".csv",
            )
            sites_region = pd.read_csv(site_file, sep=",")
            gage_id_lst = sites_region["gauge_id"].values
            batchsize = kwargs.get("batchsize", 100)
            t_range = kwargs.get("t_range", None)
            if t_range is None:
                t_range = self.default_t_range
            times = (
                pd.date_range(start=t_range[0], end=t_range[-1], freq="1D")
                .strftime("%Y-%m-%d %H:%M:%S")
                .tolist()
            )
            variables = self.get_relevant_cols()
            units_info = self._get_unit_json(gage_id_lst[0], region)

            def data_generator(basins, batch_size):
                for i in range(0, len(basins), batch_size):
                    yield basins[i : i + batch_size]

            for basin_batch in data_generator(gage_id_lst, batchsize):
                # we make sure the basin ids are sorted
                assert all(x <= y for x, y in zip(basin_batch, basin_batch[1:]))
                data = self.read_timeseries(
                    region=region,
                    basin_ids=basin_batch,
                    t_range_list=t_range,
                    var_lst=variables,
                )
                dataset = xr.Dataset(
                    data_vars={
                        variables[i]: (
                            ["basin", "time"],
                            data[:, :, i],
                            {"units": units_info[variables[i]]},
                        )
                        for i in range(len(variables))
                    },
                    coords={
                        "basin": basin_batch,
                        "time": pd.to_datetime(times),
                    },
                )

                # Save the dataset to a NetCDF file for the current batch and time unit
                prefix_ = "" if region is None else region + "_"
                batch_file_path = self.cache_dir.joinpath(
                    f"caravan_{prefix_}timeseries_batch_{basin_batch[0]}_{basin_batch[-1]}.nc",
                )
                dataset.to_netcdf(batch_file_path)

                # Release memory by deleting the dataset
                del dataset
                del data

    def _check_data(self, regions):
        pbar = tqdm(regions, desc="Start Checking Data...")
        for region in pbar:
            pbar.set_description(f"Processing Region-{region}")
            # all files are too large to read in memory, hence we read them region by region
            site_file = os.path.join(
                self.data_source_description["ATTR_DIR"],
                region,
                "attributes_caravan_" + region + ".csv",
            )
            sites_region = pd.read_csv(site_file, sep=",")
            gage_id_lst = sites_region["gauge_id"].values
            # forcing dir is same as flow dir
            ts_dir = self.data_source_description["FORCING_DIR"]
            # Find matching file paths
            for gage_id in tqdm(gage_id_lst, desc="Check data by Gage"):
                file_path = os.path.join(ts_dir, region, gage_id) + ".nc"
                # Check download data! If any error, save csv file to nc file
                try:
                    a_ncfile_data = xr.open_dataset(file_path).assign_coords(
                        gauge_id=gage_id
                    )
                except Exception as e:
                    # it seems there is sth. wrong with hysets_06444000.nc, hence we trans its csv to nc
                    ts_csv_dir = self.data_source_description["TS_CSV_DIR"]
                    csv_file_path = os.path.join(ts_csv_dir, region, gage_id) + ".csv"
                    if not os.path.isfile(csv_file_path):
                        raise FileNotFoundError(
                            f"No csv file found for {gage_id} in {region}"
                        ) from e
                    _data = pd.read_csv(csv_file_path, sep=",", parse_dates=["date"])
                    non_datetime_columns = _data.select_dtypes(
                        exclude=["datetime64[ns]"]
                    ).columns
                    _data[non_datetime_columns] = _data[non_datetime_columns].astype(
                        "float32"
                    )
                    # we assume the last nc file is ok
                    attrs = a_ncfile_data.attrs
                    the_ncfile_data = xr.Dataset.from_dataframe(
                        _data.set_index(["date"])
                    )
                    the_ncfile_data.attrs = attrs
                    # tf = TimezoneFinder()
                    site_meta_file = os.path.join(
                        self.data_source_description["ATTR_DIR"],
                        region,
                        "attributes_other_" + region + ".csv",
                    )
                    df_metadata = pd.read_csv(site_meta_file, sep=",").set_index(
                        "gauge_id"
                    )
                    lat = df_metadata.loc[
                        df_metadata.index == gage_id, "gauge_lat"
                    ].values[0]
                    lon = df_metadata.loc[
                        df_metadata.index == gage_id, "gauge_lon"
                    ].values[0]
                    the_ncfile_data.attrs["Timezone"] = get_tz(lat=lat, lng=lon)
                    the_ncfile = os.path.join(
                        os.path.dirname(file_path), f"{gage_id}.nc"
                    )
                    the_ncfile_data.to_netcdf(the_ncfile)

    def read_attr_xrdataset(
        self,
        gage_id_lst: Optional[list] = None,
        var_lst: Optional[list] = None,
        to_numeric: bool = True,
        **kwargs: Any,
    ) -> xr.Dataset:
        """
        Read attribute data as xarray Dataset.

        This method supports both standardized variable names and dataset-specific names.
        If var_lst contains standardized names (e.g., 'area', 'p_mean'),
        it will use the parent class implementation. Otherwise, it reads the raw attributes.

        Args:
            gage_id_lst (list, optional): List of gauge IDs to select.
            var_lst (list, optional): List of variable names (standardized or raw).
            to_numeric (bool, optional): Whether to convert non-numeric variables to codes.
            **kwargs: Additional keyword arguments.

        Returns:
            xr.Dataset: Dataset containing the requested attributes.
        """
        # Check if var_lst contains only standardized variable names
        if var_lst is not None:
            all_standard = all(
                var in self._static_variable_definitions for var in var_lst
            )
            if all_standard:
                # Use parent class implementation for standardized variables
                return super().read_attr_xrdataset(
                    gage_id_lst=gage_id_lst,
                    var_lst=var_lst,
                    to_numeric=to_numeric,
                    **kwargs,
                )

        # For raw attribute names or mixed names, use direct reading
        if self._is_cloud():
            ds = self._load_attr_dataset()
            missing_vars = [
                var for var in (var_lst or []) if var not in ds.data_vars
            ]
            if missing_vars:
                raise VariableNotFoundError(
                    "The following variables are missing from the attribute "
                    f"cache: {missing_vars}",
                    missing=missing_vars,
                    dataset=self._release_dataset_id(),
                    kind="attributes",
                )
            if gage_id_lst is not None:
                valid_gages = self._select_requested_basins(
                    ds, gage_id_lst, kind="attributes"
                )
                ds = ds.sel(basin=valid_gages)
            if var_lst:
                ds = ds[var_lst]
            return ds

        file_path = self.cache_dir.joinpath(self._attributes_cache_filename)

        if not os.path.isfile(file_path):
            try:
                self.cache_attributes_xrdataset()
            except HydroDatasetError:
                raise
            except Exception as exc:
                self._raise_if_permission_denied(
                    exc, "generating local attribute cache"
                )
                if isinstance(exc, (FileNotFoundError, OSError)):
                    raise DatasetNotReadyError(
                        f"Local attributes cache is not available at {file_path}.",
                        dataset=self._release_dataset_id(),
                        store=str(file_path),
                    ) from exc
                raise

        # Open the dataset
        try:
            ds = xr.open_dataset(file_path)
        except FileNotFoundError as exc:
            raise DatasetNotReadyError(
                f"Local attributes cache is not available at {file_path}.",
                dataset=self._release_dataset_id(),
                store=str(file_path),
            ) from exc
        except Exception as exc:
            self._raise_if_permission_denied(exc, "reading local attribute cache")
            if isinstance(exc, OSError):
                raise DatasetNotReadyError(
                    f"Local attributes cache could not be opened at {file_path}.",
                    dataset=self._release_dataset_id(),
                    store=str(file_path),
                ) from exc
            raise

        missing_vars = [
            var for var in (var_lst or []) if var not in ds.data_vars
        ]
        if missing_vars:
            raise VariableNotFoundError(
                "The following variables are missing from the attribute cache: "
                f"{missing_vars}",
                missing=missing_vars,
                dataset=self._release_dataset_id(),
                kind="attributes",
            )

        # Select the basins
        if gage_id_lst is not None:
            valid_gages = self._select_requested_basins(
                ds, gage_id_lst, kind="attributes"
            )
            ds = ds.sel(basin=valid_gages)

        # If relevant columns (attributes) are specified, select them
        if var_lst:
            ds = ds[var_lst]

        return ds

    def _load_ts_dataset(self, **kwargs: Any) -> xr.Dataset:
        """Load the time series dataset from cache files.

        This method overrides the parent method to handle multiple batch files.

        Args:
            **kwargs: Additional keyword arguments.
                parallel (bool, optional): Whether to use parallel reading. Defaults to False.

        Returns:
            xr.Dataset: The loaded time series dataset.
        """
        if self._is_cloud():
            if self._use_release_versioning:
                return super()._load_ts_dataset(**kwargs)
            # cloud: open the single timeseries zarr on OSS (fixed name, since
            # _timeseries_cache_filename is a glob pattern for local batches)
            import zarr as _zarr

            try:
                out, opts = self._zarr_path_and_opts("caravan_timeseries.zarr")
                try:
                    return xr.open_zarr(
                        out,
                        storage_options=opts,
                        consolidated=False,
                        mask_and_scale=False,
                    )
                except (_zarr.errors.GroupNotFoundError, FileNotFoundError):
                    _fs = self._make_s3fs()
                    _raw = out.removeprefix("s3://")
                    if _fs.exists(_raw):
                        _fs.rm(_raw, recursive=True)
                    self.cache_timeseries_to_zarr()
                    return xr.open_zarr(
                        out,
                        storage_options=opts,
                        consolidated=False,
                        mask_and_scale=False,
                    )
            except HydroDatasetError:
                raise
            except Exception as exc:
                self._raise_if_permission_denied(
                    exc, "reading cloud timeseries Zarr"
                )
                if isinstance(exc, (FileNotFoundError, OSError)):
                    raise DatasetNotReadyError(
                        "Cloud timeseries Zarr is not available for Caravan.",
                        dataset=self._release_dataset_id(),
                    ) from exc
                raise
        file_paths = sorted(glob.glob(self._timeseries_cache_filename))
        if len(file_paths) == 0:
            try:
                self.cache_timeseries_xrdataset(checkregion="all")
            except HydroDatasetError:
                raise
            except Exception as exc:
                self._raise_if_permission_denied(
                    exc, "generating local timeseries cache"
                )
                if isinstance(exc, (FileNotFoundError, OSError)):
                    raise DatasetNotReadyError(
                        "Local timeseries cache could not be generated for Caravan.",
                        dataset=self._release_dataset_id(),
                    ) from exc
                raise
            file_paths = sorted(glob.glob(self._timeseries_cache_filename))
            if not file_paths:
                raise DatasetNotReadyError(
                    "Local timeseries cache is not available for Caravan.",
                    dataset=self._release_dataset_id(),
                )

        # Open the dataset in a lazy manner using dask
        parallel = kwargs.get("parallel", False)
        try:
            combined_ds = xr.open_mfdataset(
                file_paths,
                combine="nested",
                concat_dim="basin",
                parallel=parallel,
            )
            return combined_ds
        except HydroDatasetError:
            raise
        except Exception as exc:
            self._raise_if_permission_denied(
                exc, "reading local timeseries cache"
            )
            if isinstance(exc, (FileNotFoundError, OSError)):
                raise DatasetNotReadyError(
                    "Local timeseries cache could not be opened for Caravan.",
                    dataset=self._release_dataset_id(),
                ) from exc
            raise

    def read_ts_xrdataset(
        self,
        gage_id_lst: Optional[list] = None,
        t_range: Optional[list] = None,
        var_lst: Optional[list] = None,
        sources: Optional[dict] = None,
        **kwargs: Any,
    ) -> xr.Dataset:
        """
        Reads time series data as an xarray Dataset with standardized variable names.

        Args:
            gage_id_lst (list, optional): List of gauge IDs to select.
            t_range (list, optional): Time range as [start, end].
            var_lst (list, optional): List of standard variable names (e.g., StandardVariable.STREAMFLOW).
            sources (dict, optional): Dictionary mapping standard variable names to their sources.
            **kwargs: Additional keyword arguments. Notably:
                parallel (bool): Whether to use parallel reading (default: False).

        Returns:
            xr.Dataset: Dataset with standardized variable names.
        """
        # Use parent class implementation for variable mapping logic
        final_ds = super().read_ts_xrdataset(
            gage_id_lst=gage_id_lst,
            t_range=t_range,
            var_lst=var_lst,
            sources=sources,
            **kwargs,
        )

        # Fix units that are not recognized by pint_xarray
        unit_mapping = {
            "W/m2": "watt / meter ** 2",
            "m3/m3": "meter^3/meter^3",
            "W/m^2": "watt / meter ** 2",
        }

        for var in final_ds.data_vars:
            if "units" in final_ds[var].attrs:
                unit = final_ds[var].attrs["units"]
                # If the unit is in the mapping dictionary, replace it
                final_ds[var].attrs["units"] = unit_mapping.get(unit, unit)

        return final_ds

    @property
    def streamflow_unit(self):
        return "mm/d"

    def read_area(self, gage_id_lst: Optional[list] = None) -> xr.Dataset:
        return self.read_attr_xrdataset(gage_id_lst, ["area"])

    def read_mean_prcp(
        self, gage_id_lst: Optional[list] = None, unit: str = "mm/d"
    ) -> xr.Dataset:
        return self.read_attr_xrdataset(gage_id_lst, ["p_mean"])


def check_coordinates(ds):
    """We uniformly use basin and time as coordinates

    Parameters
    ----------
    ds : xr.Dataset
        the ds must have basin and time as coordinates

    Raises
    ------
    ValueError
        coords not in ds
    """
    required_coords = ["basin", "time"]
    for coord in required_coords:
        if coord not in ds.coords:
            raise ValueError(f"Missing coordinate: {coord}")


def _extract_unit(variable_name, units_string):
    """Construct a pattern based on the variable name to find the unit"""
    # If the variable is 'streamflow', directly use it for unit extraction
    if variable_name == "streamflow":
        main_name = "streamflow"
    # If the variable starts with '*_temperature_2m', use 'temperature_2m' for unit extraction
    elif variable_name.startswith(
        "dewpoint_temperature_2m"
    ) or variable_name.startswith("temperature_2m"):
        main_name = "temperature_2m"
    else:
        main_name = "_".join(variable_name.split("_")[:-1])

    pattern = main_name + r":.*?\[(.*?)\]"
    match = re.search(pattern, units_string)
    the_unit = match[1].strip() if match else "unknown"
    if the_unit == "unknown" and main_name == "streamflow":
        # it is unknown in GRDC-Caravan, so we manually set it
        the_unit = "mm"
    return the_unit
