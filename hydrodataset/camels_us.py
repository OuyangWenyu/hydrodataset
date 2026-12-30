import os
from functools import wraps
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

from aqua_fetch import CAMELS_US as _AquaFetchCAMELS_US
from hydrodataset import HydroDataset, StandardVariable
from hydrodataset.configs.release import ReleaseError, ReleaseNotReadyError

# Import SEP constant for file path separators
try:
    from aqua_fetch._backend import SEP
except ImportError:
    import os
SEP = os.sep


def _publish_locked(method):
    """Serialize CAMELS-US Zarr publication under the distributed lock."""

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        if self.read_only:
            raise PermissionError(
                "read-only dataset instances cannot write Zarr"
            )
        if not (self._is_cloud() and self._use_release_versioning):
            return method(self, *args, **kwargs)
        release_id = self._resolve_release_id(write=True)
        with self.publish_lock(release_id):
            return method(self, *args, **kwargs)

    return wrapper


# Define custom CAMELS_US class at module level to avoid pickle issues
# Named CAMELS_US to maintain compatibility with file naming conventions
class CAMELS_US(_AquaFetchCAMELS_US):
    """Custom CAMELS_US class with Zenodo mirror URLs and -999 missing value handling."""

    # Override URLs to use Zenodo mirror
    # Note: URLs should NOT include the filename as AquaFetch will append it
    url = {
        'camels_attributes_v2.0.pdf': 'https://zenodo.org/records/15529996/files/',
        'camels_attributes_v2.0.xlsx': 'https://zenodo.org/records/15529996/files/',
        'camels_clim.txt': 'https://zenodo.org/records/15529996/files/',
        'camels_geol.txt': 'https://zenodo.org/records/15529996/files/',
        'camels_hydro.txt': 'https://zenodo.org/records/15529996/files/',
        'camels_name.txt': 'https://zenodo.org/records/15529996/files/',
        'camels_soil.txt': 'https://zenodo.org/records/15529996/files/',
        'camels_topo.txt': 'https://zenodo.org/records/15529996/files/',
        'camels_vege.txt': 'https://zenodo.org/records/15529996/files/',
        'readme.txt': 'https://zenodo.org/records/15529996/files/',
        'basin_timeseries_v1p2_metForcing_obsFlow.zip': 'https://zenodo.org/records/15529996/files/',
        'basin_set_full_res.zip': 'https://zenodo.org/records/15529996/files/',
        'basin_timeseries_v1p2_modelOutput_daymet.zip': 'https://zenodo.org/records/15529996/files/',
        'basin_timeseries_v1p2_modelOutput_maurer.zip': 'https://zenodo.org/records/15529996/files/',
        'basin_timeseries_v1p2_modelOutput_nldas.zip': 'https://zenodo.org/records/15529996/files/',
    }

    def __init__(self, *args, download=True, **kwargs):
        if not download:
            # AquaFetch iterates self.url from its constructor, even for reads.
            self.url = {}
        super().__init__(*args, **kwargs)

    def _read_stn_dyn(self, stn: str):
        """
        Override parent method to handle -999 missing values in streamflow data.

        According to readme_streamflow.txt:
        "Streamflow data that are missing are given the streamflow value -999.0"

        This method reads dynamic features (forcing + streamflow) and replaces -999
        values with NaN for proper data handling.
        """
        assert isinstance(stn, str)
        df = None
        dir_name = self.folders[self.data_source]

        # Read forcing data
        for cat in os.listdir(os.path.join(self.dataset_dir, dir_name)):
            cat_dirs = os.listdir(os.path.join(self.dataset_dir, f'{dir_name}{SEP}{cat}'))
            stn_file = f'{stn}_lump_cida_forcing_leap.txt'
            if stn_file in cat_dirs:
                df = pd.read_csv(
                    os.path.join(self.dataset_dir, f'{dir_name}{SEP}{cat}{SEP}{stn_file}'),
                    sep=r"\s+|;|:",
                    skiprows=4,
                    engine='python',
                    names=['Year', 'Mnth', 'Day', 'Hr', 'dayl(s)', 'prcp(mm/day)',
                           'srad(W/m2)', 'swe(mm)', 'tmax(C)', 'tmin(C)', 'vp(Pa)'],
                )
                df.index = pd.to_datetime(
                    df['Year'].map(str) + '-' + df['Mnth'].map(str) + '-' + df['Day'].map(str)
                )

        # Read streamflow data
        flow_dir = os.path.join(self.dataset_dir, 'usgs_streamflow')
        for cat in os.listdir(flow_dir):
            cat_dirs = os.listdir(os.path.join(flow_dir, cat))
            stn_file = f'{stn}_streamflow_qc.txt'
            if stn_file in cat_dirs:
                fpath = os.path.join(flow_dir, f'{cat}{SEP}{stn_file}')
                q_df = pd.read_csv(
                    fpath,
                    sep=r"\s+",
                    names=['station', 'Year', 'Month', 'Day', 'Flow', 'Flag'],
                    engine='python'
                )
                q_df.index = pd.to_datetime(
                    q_df['Year'].map(str) + '-' + q_df['Month'].map(str) + '-' + q_df['Day'].map(str)
                )

                # Replace -999 missing values with NaN
                q_df['Flow'] = q_df['Flow'].replace(-999.0, np.nan)

        # Concatenate forcing and streamflow data
        stn_df = pd.concat([
            df[['dayl(s)', 'prcp(mm/day)', 'srad(W/m2)', 'swe(mm)', 'tmax(C)', 'tmin(C)', 'vp(Pa)']],
            q_df['Flow']
        ], axis=1)

        # Rename columns according to standard names
        stn_df.rename(columns=self.dyn_map, inplace=True)

        # Apply unit conversion factors.  Daymet reports vapor pressure in
        # Pa under the historical vp_hpa column name; convert it to hPa so the
        # name and unit agree with the rest of the dataset.
        factors = self.dyn_factors.copy()
        if self.data_source == "daymet":
            factors["vp_hpa"] = 0.01
        for col, fact in factors.items():
            if col in stn_df.columns:
                stn_df[col] *= fact

        # Daymet srad is averaged over the daylight period; derive the 24-h mean
        # canonical feature (same as aqua-fetch 1.2.1).
        if "swdownrad_wm2_daylight" in stn_df.columns and "dayl(s)" in stn_df.columns:
            stn_df["swdownrad_wm2"] = (
                stn_df["swdownrad_wm2_daylight"] * stn_df["dayl(s)"] / 86400.0
            )

        return stn_df


class CamelsUs(HydroDataset):
    """CAMELS_US dataset class.

    This class is a wrapper around the CAMELS_US class from the `aqua_fetch` package.
    It standardizes the dataset into a NetCDF format for easy use with hydrological models.
    It also includes custom logic to read the PET variable from model output files.
    """

    _use_release_versioning = True
    _dataset_id = "camels_us"
    _upstream_version = "v1.2"
    _zarr_schema_version = 2
    # CAMELS-US has a custom release-aware read_object_ids implementation
    # (including its station exclusions); do not auto-wrap it.
    _release_object_ids_handled = True

    def __init__(
        self,
        uri: str,
        region: Optional[str] = None,
        download: bool = False,
        *,
        cache_path=None,
        release: Optional[str] = None,
        read_only: bool = False,
        storage_options: Optional[dict] = None,
        attributes_uri: Optional[str] = None,
        timeseries_uri: Optional[str] = None,
    ) -> None:
        """Initialize CAMELS_US dataset.

        Args:
            uri: Path to the data directory. This is where the data will be stored.
            region: Geographic region identifier (optional, defaults to US).
            download: Explicitly allow AquaFetch to fetch missing files.
            cache_path: Optional directory for this asset’s NetCDF files.
        """
        if not str(uri).startswith("s3://") and Path(uri).name == "CAMELS_US":
            uri = Path(uri).parent
        super().__init__(
            uri,
            cache_path=cache_path,
            release=release,
            read_only=read_only,
            storage_options=storage_options,
            attributes_uri=attributes_uri,
            timeseries_uri=timeseries_uri,
        )
        self._explicit_cache = cache_path is not None
        self.region = "US" if region is None else region

        self._aqua_fetch = None
        if download:
            self.download_data_source()

    @property
    def aqua_fetch(self):
        if self._is_cloud():
            raise AttributeError("AquaFetch requires a local CAMELS_US directory")
        if self._aqua_fetch is None:
            self._aqua_fetch = CAMELS_US(
                str(self.data_source_dir), download=False, to_netcdf=False
            )
        return self._aqua_fetch

    @aqua_fetch.setter
    def aqua_fetch(self, value):
        self._aqua_fetch = value

    def download_data_source(self):
        """Explicitly fetch missing CAMELS-US files to local storage."""
        if self._is_cloud():
            raise NotImplementedError("Download requires local storage")
        if self.read_only:
            raise PermissionError("read-only dataset instances cannot download data")
        self._aqua_fetch = CAMELS_US(
            str(self.data_source_dir), download=True, to_netcdf=False
        )

    def is_data_ready(self):
        """Check local raw layout or an explicitly bound cache, without fetching."""
        if self._is_cloud():
            # Read-only cloud readiness only inspects the published Zarr
            # coordinate; it never creates, deletes or downloads anything.
            try:
                ready = [
                    self._read_cloud_zarr_object_ids(zarr_name) is not None
                    for zarr_name in (
                        self._attributes_cache_filename.replace(".nc", ".zarr"),
                        self._timeseries_cache_filename.replace(".nc", ".zarr"),
                    )
                ]
                if self._use_release_versioning:
                    # A release (standard or explicitly bound) is ready only
                    # when both required stores expose a station coordinate.
                    return all(ready)
                return any(ready)
            except ReleaseError:
                return False
        root = self.data_source_dir / "CAMELS_US"
        raw = root / "basin_timeseries_v1p2_metForcing_obsFlow" / "basin_dataset_public_v1p2"
        if (root / "camels_topo.txt").is_file() or (root / "static_features.csv").is_file():
            forcing = raw / "basin_mean_forcing" / "daymet"
            for obs in (raw / "usgs_streamflow").glob("*/*_streamflow_qc.txt"):
                station = obs.name.split("_", 1)[0]
                if (forcing / obs.parent.name / f"{station}_lump_cida_forcing_leap.txt").is_file():
                    return True
        if not self._explicit_cache:
            return False
        try:
            with xr.open_dataset(self.cache_dir / self._timeseries_cache_filename) as ts, \
                    xr.open_dataset(self.cache_dir / self._attributes_cache_filename) as attrs:
                return bool(ts.sizes.get("time") and ts.sizes.get("basin")
                            and attrs.sizes.get("basin") and ts.data_vars and attrs.data_vars
                            and ts.indexes["basin"].intersection(attrs.indexes["basin"]).size)
        except (OSError, ValueError, KeyError):
            return False

    @property
    def _attributes_cache_filename(self):
        return "camels_us_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        return "camels_us_timeseries.nc"

    @property
    def default_t_range(self):
        return ["1980-01-01", "2014-12-31"]

    def read_object_ids(self) -> np.ndarray:
        uri = str(self.data_source_dir).rstrip("/")
        flow_suffix = "/".join([
            "CAMELS_US",
            "basin_timeseries_v1p2_metForcing_obsFlow",
            "basin_dataset_public_v1p2",
            "usgs_streamflow",
        ])
        _exclude = {"06775500", "06846500", "09535100"}

        if self._is_cloud():
            if self._use_release_versioning:
                # With an explicit release (or read-only mode) station ids must
                # come from the published Zarr itself: callers may have no
                # permission on the raw USGS streamflow directory.
                kind_names = (
                    (
                        "attributes",
                        self._attributes_cache_filename.replace(".nc", ".zarr"),
                    ),
                    (
                        "timeseries",
                        self._timeseries_cache_filename.replace(".nc", ".zarr"),
                    ),
                )
                ids_by_kind = {}
                for kind, zarr_name in kind_names:
                    ids = self._read_cloud_zarr_object_ids(zarr_name)
                    if ids is not None:
                        ids_by_kind[kind] = ids
                try:
                    selected_release = self.release_id
                except ReleaseError:
                    selected_release = None
                strict = (
                    self._attributes_uri is not None
                    or self.read_only
                    or self.release is not None
                    or selected_release is not None
                )
                if strict:
                    missing_kinds = [
                        kind
                        for kind, _ in kind_names
                        if kind not in ids_by_kind
                    ]
                    if missing_kinds:
                        raise ReleaseNotReadyError(
                            "Release Zarr component(s) not ready for station "
                            f"listing: {missing_kinds} (release={self.release!r})"
                        )
                    attr_ids = set(ids_by_kind["attributes"])
                    ts_ids = set(ids_by_kind["timeseries"])
                    if attr_ids != ts_ids:
                        raise ReleaseNotReadyError(
                            "Release attributes/timeseries Zarr stations "
                            "differ; refusing to list stations from an "
                            "inconsistent release"
                        )
                    ids = ids_by_kind["attributes"]
                    return np.sort(
                        np.array([s for s in ids if s not in _exclude])
                    )
                for ids in ids_by_kind.values():
                    return np.sort(
                        np.array([s for s in ids if s not in _exclude])
                    )
            fs = self._make_s3fs()
            flow_dir = f"{uri}/{flow_suffix}"

            def _ls(path):
                return [p.split("/")[-1] for p in fs.ls(path.removeprefix("s3://"))]

            def _join(*parts):
                return "/".join(p.rstrip("/") for p in parts)

            stns = [
                fname.split("_")[0]
                for huc in _ls(flow_dir)
                for fname in _ls(_join(flow_dir, huc))
                if fname.endswith(".txt")
            ]
        else:
            flow_dir = os.path.join(uri, *flow_suffix.split("/"))
            if self._explicit_cache and not os.path.isdir(flow_dir):
                with xr.open_dataset(self.cache_dir / self._timeseries_cache_filename) as ts:
                    return np.sort(ts["basin"].values.astype(str))
            stns = [
                fname.split("_")[0]
                for huc in os.listdir(flow_dir)
                for fname in os.listdir(os.path.join(flow_dir, huc))
                if fname.endswith(".txt")
            ]

        return np.sort(np.array([s for s in stns if s not in _exclude]))

    def _dynamic_features(self) -> list:
        """
        Overrides the base method to include 'PET' as a dynamic feature.
        """
        # Get the default features from the parent class (from aquafetch)
        features = super()._dynamic_features()
        # Add the custom PET and ET variables
        features.extend(["PET", "ET"])
        return features

    def read_camels_us_model_output_data(
        self,
        gage_id_lst: list = None,
        t_range: list = None,
        var_lst: list = None,
        forcing_type="daymet",
    ) -> np.array:
        """
        Read model output data of CAMELS-US, including PET.
        This is a legacy function migrated from the old camels.py.
        """
        # Fetch HUC codes for the requested basins on-the-fly
        try:
            huc_ds = self.read_attr_xrdataset(
                gage_id_lst=gage_id_lst, var_lst=["huc_02"], to_numeric=False
            )
            huc_df = huc_ds.to_dataframe()
        except Exception as e:
            raise RuntimeError(
                f"Could not read HUC attributes to get model output data: {e}"
            )

        t_range_list = pd.date_range(start=t_range[0], end=t_range[1], freq="D").values
        model_out_put_var_lst = [
            "SWE",
            "PRCP",
            "RAIM",
            "TAIR",
            "PET",
            "ET",
            "MOD_RUN",
            "OBS_RUN",
        ]
        if not set(var_lst).issubset(set(model_out_put_var_lst)):
            raise RuntimeError(
                f"Requested variables not in model output list: {var_lst}"
            )

        nt = len(t_range_list)
        chosen_camels_mods = np.full([len(gage_id_lst), nt, len(var_lst)], np.nan)

        for i, usgs_id in enumerate(
            tqdm(gage_id_lst, desc="Read model output data (PET and ET) for CAMELS-US")
        ):
            try:
                huc02_ = huc_df.loc[usgs_id, "huc_02"]
                # Convert to 2-digit string with leading zeros if needed
                huc02_ = f"{int(huc02_):02d}"
            except KeyError:
                print(
                    f"Warning: No HUC attribute found for {usgs_id}, skipping PET and ET reading."
                )
                continue

            # Construct path to model output files
            file_path_dir = os.path.join(
                self.data_source_dir,
                "CAMELS_US",
                "basin_timeseries_v1p2_modelOutput_" + forcing_type,
                "model_output_" + forcing_type,
                "model_output",
                "flow_timeseries",
                forcing_type,
                huc02_,
            )

            if not os.path.isdir(file_path_dir):
                # This warning is kept for cases where the directory might be missing for a valid HUC
                # print(f"Warning: Model output directory not found: {file_path_dir}")
                continue

            sac_random_seeds = [
                "05",
                "11",
                "27",
                "33",
                "48",
                "59",
                "66",
                "72",
                "80",
                "94",
            ]
            files = [
                os.path.join(file_path_dir, f"{usgs_id}_{seed}_model_output.txt")
                for seed in sac_random_seeds
            ]

            results = []
            for file in files:
                if not os.path.exists(file):
                    continue
                try:
                    result = pd.read_csv(file, sep=r"\s+")
                    df_date = result[["YR", "MNTH", "DY"]]
                    df_date.columns = ["year", "month", "day"]
                    date = pd.to_datetime(df_date).values.astype("datetime64[D]")

                    c, ind1, ind2 = np.intersect1d(
                        date, t_range_list, return_indices=True
                    )
                    if len(c) > 0:
                        temp_data = np.full([nt, len(var_lst)], np.nan)
                        temp_data[ind2, :] = result[var_lst].values[ind1]
                        results.append(temp_data)
                except Exception as e:
                    print(f"Warning: Failed to read {file}: {e}")

            if results:
                result_np = np.array(results)
                # Calculate mean across different random seeds
                with np.errstate(
                    invalid="ignore"
                ):  # Ignore warnings from all-NaN slices
                    chosen_camels_mods[i, :, :] = np.nanmean(result_np, axis=0)

        return chosen_camels_mods

    def cache_timeseries_xrdataset(self):
        """
        Overrides the base method to create a complete cache file including PET.

        This method first calls the parent implementation to create the base cache
        from aquafetch data, then reads the custom PET data and merges it into the
        same cache file.
        """
        # First, create the base cache file using the parent method
        print("Creating base time-series cache from aquafetch...")
        super().cache_timeseries_xrdataset()

        # Now, read the PET and ET data for all basins for the default time range
        print("Reading PET and ET data to add to the cache...")
        gage_id_lst = self.read_object_ids().tolist()
        model_output_data = self.read_camels_us_model_output_data(
            gage_id_lst=gage_id_lst, t_range=self.default_t_range, var_lst=["PET", "ET"]
        )

        cache_file = self.cache_dir.joinpath(self._timeseries_cache_filename)

        # Use a with statement to ensure the dataset is closed before writing
        with xr.open_dataset(cache_file) as ds:
            print(f"Variables in base cache: {list(ds.data_vars.keys())}")
            # Create xarray.DataArrays for PET and ET
            pet_da = xr.DataArray(
                model_output_data[:, :, 0],  # PET data
                coords={"basin": gage_id_lst, "time": ds.time},
                dims=["basin", "time"],
                attrs={"units": "mm/day", "source": "SAC-SMA Model Output"},
                name="PET",
            )
            et_da = xr.DataArray(
                model_output_data[:, :, 1],  # ET data
                coords={"basin": gage_id_lst, "time": ds.time},
                dims=["basin", "time"],
                attrs={"units": "mm/day", "source": "SAC-SMA Model Output"},
                name="ET",
            )
            # Merge PET and ET into the main dataset
            # Load the dataset into memory to avoid issues with lazy loading
            merged_ds = ds.load().merge(pet_da).merge(et_da)

        # Now that the original file is closed, we can safely overwrite it
        print("Saving final cache file with merged PET and ET data...")
        print(f"Variables in merged dataset: {list(merged_ds.data_vars.keys())}")
        merged_ds.to_netcdf(cache_file, mode="w")
        print(f"Successfully saved final cache to: {cache_file}")

    def _release_static_source_entries(self, name: str) -> list:
        entries = set()
        for std_name, definition in self._static_variable_definitions.items():
            specific = definition["specific_name"]
            candidates = {
                specific,
                self._clean_feature_names([specific])[0],
            }
            if name in candidates:
                entries.add((str(std_name), "attributes"))
        return [
            {"standard_name": std_name, "source": source}
            for std_name, source in sorted(entries)
        ]

    def _release_dynamic_source_entries(self, name: str) -> list:
        entries = set()
        for std_name, info in self._dynamic_variable_mapping.items():
            for source, source_info in info.get("sources", {}).items():
                specific = source_info["specific_name"]
                candidates = {
                    specific,
                    self._clean_feature_names([specific])[0],
                }
                if name in candidates:
                    entries.add((str(std_name), str(source)))
        return [
            {"standard_name": std_name, "source": source}
            for std_name, source in sorted(entries)
        ]

    @staticmethod
    def _release_variable_metadata(
        array,
        *,
        source_entries: list,
        missing_count: Optional[int],
        total_count: Optional[int],
    ) -> dict:
        attrs = dict(array.attrs)
        fill_value = attrs.get("_FillValue", attrs.get("missing_value"))
        if fill_value is None:
            fill_value = getattr(array, "fill_value", None)
        if fill_value is not None:
            if hasattr(fill_value, "item"):
                try:
                    fill_value = fill_value.item()
                except Exception:
                    fill_value = str(fill_value)
            if not isinstance(fill_value, (str, int, float, bool)):
                fill_value = str(fill_value)
            if isinstance(fill_value, float) and np.isnan(fill_value):
                fill_value = "NaN"
        fraction = None
        if missing_count is not None and total_count:
            fraction = round(float(missing_count) / float(total_count), 8)
        units = attrs.get("units")
        return {
            "dtype": str(array.dtype),
            "dims": list(attrs.get("_ARRAY_DIMENSIONS", [])),
            "units": units,
            "units_status": (
                "unknown"
                if units in (None, "", "unknown", "undefined")
                else "declared"
            ),
            "standard_names": sorted(
                {entry["standard_name"] for entry in source_entries}
            ),
            "sources": source_entries,
            "missing": {
                "count": missing_count,
                "fraction": fraction,
                "fill_value": fill_value,
            },
        }

    def _release_attribute_variables(self, root, frame: pd.DataFrame) -> dict:
        variables = {}
        for name in sorted(root.array_keys()):
            if name in ("basin", "time", "_progress"):
                continue
            missing_count = None
            total_count = None
            if name in frame.columns:
                missing_count = int(frame[name].isna().sum())
                total_count = len(frame)
            variables[name] = self._release_variable_metadata(
                root[name],
                source_entries=self._release_static_source_entries(name),
                missing_count=missing_count,
                total_count=total_count,
            )
        return variables

    def _release_timeseries_variables(
        self,
        root,
        ds_vars: dict,
        missing_counts: dict,
    ) -> dict:
        variables = {}
        for name, da in ds_vars.items():
            variables[name] = self._release_variable_metadata(
                root[name],
                source_entries=self._release_dynamic_source_entries(name),
                missing_count=missing_counts.get(name),
                total_count=int(da.size),
            )
        return variables

    @staticmethod
    def _release_time_axis(times) -> dict:
        index = pd.DatetimeIndex(times)
        if len(index) == 0:
            return {
                "start": None,
                "end": None,
                "length": 0,
                "step": None,
                "coordinate_units": "nanoseconds since 1970-01-01",
            }
        step = None
        if len(index) > 1:
            step = pd.Timedelta(index[1] - index[0]).isoformat()
        return {
            "start": index[0].isoformat(),
            "end": index[-1].isoformat(),
            "length": len(index),
            "step": step,
            "coordinate_units": "nanoseconds since 1970-01-01",
        }

    @_publish_locked
    def cache_attributes_to_zarr(self) -> None:
        """Read raw CAMELS-US txt files from OSS and write attributes zarr to OSS."""
        if self.read_only:
            raise PermissionError(
                "read-only dataset instances cannot write Zarr"
            )
        zarr_name = self._attributes_cache_filename.replace(".nc", ".zarr")
        # Resolve/validate the release target before touching raw objects.
        out, opts = self._zarr_path_and_opts(zarr_name, write=True)
        fs = self._make_s3fs()
        uri = str(self.data_source_dir).rstrip("/")
        raw_dir = f"{uri}/CAMELS_US"
        bucket_prefix = raw_dir.removeprefix("s3://")
        txts = sorted(
            f"s3://{p}" for p in fs.glob(f"{bucket_prefix}/*.txt")
            if not p.endswith("readme.txt")
        )
        dfs = []
        for f in txts:
            with fs.open(f) as fh:
                df = pd.read_csv(fh, sep=";", index_col="gauge_id",
                                 dtype={"gauge_id": str})
            dfs.append(df)

        static = pd.concat(dfs, axis=1)
        static.index = static.index.astype(str)
        static.rename(columns={
            "area_gages2": "area_km2",
            "gauge_lat": "lat",
            "gauge_lon": "long",
            "slope_mean": "slope_mkm-1",
        }, inplace=True)
        static.columns = self._clean_feature_names(static.columns)

        import zarr
        ids = static.index.tolist()
        n = len(ids)
        try:
            root = zarr.open_group(
                out, mode="w-", storage_options=opts, zarr_format=2
            )
        except FileExistsError as exc:
            raise ReleaseError(
                f"release target already exists and is immutable: {out}"
            ) from exc
        for col in static.columns:
            vals = static[col].values.astype(str) if static[col].dtype == object else static[col].values
            fill_value = (
                np.nan
                if np.issubdtype(vals.dtype, np.floating)
                else None
            )
            create_kwargs = (
                {"fill_value": fill_value}
                if fill_value is not None
                else {}
            )
            arr = root.create_array(
                col,
                shape=(n,),
                chunks=(n,),
                dtype=vals.dtype,
                **create_kwargs,
            )
            arr[:] = vals
            arr.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
        basin_arr = root.create_array("basin", shape=(n,), chunks=(n,), dtype=str)
        basin_arr[:] = ids
        basin_arr.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
        root.attrs["coordinates"] = "basin"
        self._write_zarr_units(root, "static")
        zarr.consolidate_metadata(root.store)
        self._update_release_metadata(
            "attributes",
            stations=ids,
            variables=self._release_attribute_variables(root, static),
        )
        print(f"Attributes zarr written to: {out}")

    @_publish_locked
    def cache_timeseries_to_zarr(self) -> None:
        """Read raw CAMELS-US txt timeseries from OSS and write chunked zarr to OSS."""
        import zarr

        if self.read_only:
            raise PermissionError(
                "read-only dataset instances cannot write Zarr"
            )
        zarr_name = self._timeseries_cache_filename.replace(".nc", ".zarr")
        # Resolve/validate the release target before touching raw objects.
        out, opts = self._zarr_path_and_opts(zarr_name, write=True)
        fs = self._make_s3fs()
        uri = str(self.data_source_dir).rstrip("/")
        ts_base = "/".join([
            uri, "CAMELS_US",
            "basin_timeseries_v1p2_metForcing_obsFlow",
            "basin_dataset_public_v1p2",
        ])

        def _ls(path):
            return [p.split("/")[-1] for p in fs.ls(path.removeprefix("s3://"))]

        def _join(*parts):
            return "/".join(p.rstrip("/") for p in parts)

        # Streamflow: usgs_streamflow/{HUC}/{station}_streamflow_qc.txt
        flow_records: dict = {}
        flow_dir = _join(ts_base, "usgs_streamflow")
        for huc in tqdm(sorted(_ls(flow_dir)), desc="CAMELS_US streamflow"):
            huc_dir = _join(flow_dir, huc)
            for fname in _ls(huc_dir):
                if not fname.endswith(".txt"):
                    continue
                station = fname.split("_")[0]
                with fs.open(_join(huc_dir, fname).removeprefix("s3://")) as fh:
                    df = pd.read_csv(
                        fh, sep=r"\s+",
                        names=["year", "month", "day", "q_obs", "flag"],
                        dtype={"year": int, "month": int, "day": int, "q_obs": float},
                    )
                df["date"] = pd.to_datetime(df[["year", "month", "day"]])
                # Replace -999 missing values with NaN (same as the local cache)
                # before converting from cfs to cms.
                flow = df.set_index("date")["q_obs"].replace(-999.0, np.nan)
                flow_records[station] = flow * 0.0283168

        # Daymet forcing — raw column names from file
        _fm_raw = ["dayl", "prcp_mm", "srad_wm2", "swe_mm", "tmax_c", "tmin_c", "vp_pa"]
        # Rename to match _dynamic_variable_mapping specific names so reading works without remapping
        _fm_rename = {
            "prcp_mm": "pcp_mm",
            "srad_wm2": "swdownrad_wm2_daylight",
            "tmax_c": "airtemp_c_max",
            "tmin_c": "airtemp_c_min",
            "vp_pa": "vp_hpa",
        }
        fm_cols: dict = {v: {} for v in _fm_raw}
        fm_dir = _join(ts_base, "basin_mean_forcing", "daymet")
        for huc in tqdm(sorted(_ls(fm_dir)), desc="CAMELS_US forcing"):
            huc_dir = _join(fm_dir, huc)
            for fname in _ls(huc_dir):
                if not fname.endswith(".txt"):
                    continue
                station = fname.split("_")[0]
                try:
                    with fs.open(_join(huc_dir, fname).removeprefix("s3://")) as fh:
                        df = pd.read_csv(
                            fh, sep=r"\s+", skiprows=4,
                            names=["year", "month", "day", "hour"] + _fm_raw,
                            dtype={"year": int, "month": int, "day": int},
                        )
                    df["date"] = pd.to_datetime(df[["year", "month", "day"]])
                    for v in _fm_raw:
                        fm_cols[v][station] = df.set_index("date")[v]
                except Exception:
                    pass

        # Model output PET/ET — mean across SAC-SMA random seeds, mirroring
        # read_camels_us_model_output_data (the local NC cache adds these too).
        # One fs.cat per HUC fetches that HUC's ~hundreds of small files
        # concurrently (latency-bound), bounding peak memory to one HUC.
        import io
        pet_records: dict = {}
        et_records: dict = {}
        mo_dir = _join(
            uri, "CAMELS_US",
            "basin_timeseries_v1p2_modelOutput_daymet",
            "model_output_daymet", "model_output",
            "flow_timeseries", "daymet",
        )
        for huc in tqdm(sorted(_ls(mo_dir)), desc="CAMELS_US model_output"):
            huc_dir = _join(mo_dir, huc)
            fnames = [f for f in _ls(huc_dir) if f.endswith("_model_output.txt")]
            if not fnames:
                continue
            paths = [_join(huc_dir, f).removeprefix("s3://") for f in fnames]
            try:
                blobs = fs.cat(paths)  # concurrent multi-get -> {path: bytes}
            except Exception:
                continue
            by_base = {p.rsplit("/", 1)[-1]: b for p, b in blobs.items()}
            station_pet: dict = {}
            station_et: dict = {}
            for fname in fnames:
                raw = by_base.get(fname)
                if raw is None:
                    continue
                station = fname.split("_")[0]
                try:
                    df = pd.read_csv(io.BytesIO(raw), sep=r"\s+")
                    df["date"] = pd.to_datetime(
                        df[["YR", "MNTH", "DY"]].rename(
                            columns={"YR": "year", "MNTH": "month", "DY": "day"}
                        )
                    )
                    df = df.set_index("date")
                    station_pet.setdefault(station, []).append(df["PET"])
                    station_et.setdefault(station, []).append(df["ET"])
                except Exception:
                    pass
            for station, series in station_pet.items():
                pet_records[station] = pd.concat(series, axis=1).mean(axis=1)
            for station, series in station_et.items():
                et_records[station] = pd.concat(series, axis=1).mean(axis=1)

        # Restrict to the station list read_object_ids() returns. It drops the
        # three non-CAMELS gauges, but the raw usgs_streamflow listing still has
        # their files, so without this the zarr basin axis gains 3 extra basins
        # and stops matching the local NC cache and the attributes zarr.  Use
        # the raw listing here because during publication an explicit new
        # release has no Zarr coordinate yet (read_object_ids is strictly
        # read-only for pinned releases).
        allowed = {
            station
            for station in flow_records
            if station not in {"06775500", "06846500", "09535100"}
        }
        flow_records = {s: v for s, v in flow_records.items() if s in allowed}
        for raw_vn in _fm_raw:
            fm_cols[raw_vn] = {s: v for s, v in fm_cols[raw_vn].items() if s in allowed}
        pet_records = {s: v for s, v in pet_records.items() if s in allowed}
        et_records = {s: v for s, v in et_records.items() if s in allowed}

        # Build xr.Dataset with correct variable names
        stations = sorted(flow_records.keys())
        all_times = sorted(set().union(*(s.index for s in flow_records.values())))
        ds_vars: dict = {}
        ds_vars["q_cms_obs"] = xr.concat(
            [xr.DataArray(flow_records[s].reindex(all_times).values,
                          dims=["time"], coords={"time": all_times})
             for s in stations], dim="basin")
        for raw_vn in _fm_raw:
            zarr_vn = _fm_rename.get(raw_vn, raw_vn)
            ds_vars[zarr_vn] = xr.concat(
                [xr.DataArray(
                    fm_cols[raw_vn].get(s, pd.Series(np.nan, index=all_times)).reindex(all_times).values,
                    dims=["time"], coords={"time": all_times})
                 for s in stations], dim="basin")
        # Daymet vp(Pa) must be converted before it is stored as vp_hpa.
        ds_vars["vp_hpa"] = ds_vars["vp_hpa"] / 100.0
        # Daymet srad is a daylight-period mean; derive the 24-h mean to match
        # the local cache and aqua-fetch 1.2.1 canonical feature names/values.
        ds_vars["swdownrad_wm2"] = (
            ds_vars["swdownrad_wm2_daylight"] * ds_vars["dayl"] / 86400.0
        )
        # PET/ET keep their raw names so read_ts_xrdataset (which matches on the
        # specific_name "PET"/"ET" verbatim) finds them, matching the local NC.
        for name, records in (("PET", pet_records), ("ET", et_records)):
            ds_vars[name] = xr.concat(
                [xr.DataArray(
                    records.get(s, pd.Series(np.nan, index=all_times)).reindex(all_times).values,
                    dims=["time"], coords={"time": all_times})
                 for s in stations], dim="basin")

        nb, nt = len(stations), len(all_times)
        # Encode time as int64 nanoseconds so xr.open_zarr decodes it as datetime64
        times_ns = pd.DatetimeIndex(all_times).asi8
        missing_counts = {}
        for name, da in ds_vars.items():
            values = da.values
            if np.issubdtype(values.dtype, np.number):
                missing_counts[name] = int(np.isnan(values).sum())
            else:
                missing_counts[name] = int(pd.isna(values).sum())

        try:
            root = zarr.open_group(
                out, mode="w-", storage_options=opts, zarr_format=2
            )
        except FileExistsError as exc:
            raise ReleaseError(
                f"release target already exists and is immutable: {out}"
            ) from exc

        for name, da in ds_vars.items():
            # All basins in one basin-chunk, 10-year time chunks (~18.8 MiB/chunk):
            # near-peak throughput without over-fetching on partial-time reads.
            arr = root.create_array(
                name,
                shape=(nb, nt),
                chunks=(nb, 3650),
                dtype="float64",
                fill_value=np.nan,
            )
            arr[:] = da.values
            arr.attrs["_ARRAY_DIMENSIONS"] = ["basin", "time"]

        time_arr = root.create_array("time", shape=(nt,), chunks=(3650,), dtype="int64")
        time_arr[:] = times_ns
        time_arr.attrs["_ARRAY_DIMENSIONS"] = ["time"]
        time_arr.attrs["units"] = "nanoseconds since 1970-01-01"
        time_arr.attrs["calendar"] = "proleptic_gregorian"

        basin_arr = root.create_array("basin", shape=(nb,), chunks=(nb,), dtype=str)
        basin_arr[:] = stations
        basin_arr.attrs["_ARRAY_DIMENSIONS"] = ["basin"]

        root.attrs["coordinates"] = "basin time"
        self._write_zarr_units(root, "dynamic")
        # PET/ET are named with the raw specific_name, which _write_zarr_units'
        # cleaned lookup ("pet"/"et") misses, so set their units explicitly.
        for name in ("PET", "ET"):
            if name in list(root.array_keys()):
                root[name].attrs["units"] = "mm/day"
        zarr.consolidate_metadata(root.store)
        self._update_release_metadata(
            "timeseries",
            stations=stations,
            variables=self._release_timeseries_variables(
                root, ds_vars, missing_counts
            ),
            time_axis=self._release_time_axis(all_times),
        )
        print(f"Timeseries zarr written to: {out}")

    _subclass_static_definitions = {
        "huc_02": {"specific_name": "huc_02", "unit": "dimensionless"},
        "gauge_lat": {"specific_name": "lat", "unit": "degree"},
        "gauge_lon": {"specific_name": "long", "unit": "degree"},
        "elev_mean": {"specific_name": "elev_mean", "unit": "m"},
        "slope_mean": {"specific_name": "slope_mkm1", "unit": "m/km"},
        "area": {"specific_name": "area_km2", "unit": "km^2"},
        "geol_1st_class": {"specific_name": "geol_1st_class", "unit": "dimensionless"},
        "geol_2nd_class": {"specific_name": "geol_2nd_class", "unit": "dimensionless"},
        "geol_porostiy": {"specific_name": "geol_porostiy", "unit": "dimensionless"},
        "geol_permeability": {"specific_name": "geol_permeability", "unit": "m^2"},
        "frac_forest": {"specific_name": "frac_forest", "unit": "dimensionless"},
        "lai_max": {"specific_name": "lai_max", "unit": "dimensionless"},
        "lai_diff": {"specific_name": "lai_diff", "unit": "dimensionless"},
        "dom_land_cover_frac": {
            "specific_name": "dom_land_cover_frac",
            "unit": "dimensionless",
        },
        "dom_land_cover": {"specific_name": "dom_land_cover", "unit": "dimensionless"},
        "root_depth_50": {"specific_name": "root_depth_50", "unit": "m"},
        "root_depth_99": {"specific_name": "root_depth_99", "unit": "m"},
        "soil_depth_statsgo": {"specific_name": "soil_depth_statsgo", "unit": "m"},
        "soil_porosity": {"specific_name": "soil_porosity", "unit": "dimensionless"},
        "soil_conductivity": {"specific_name": "soil_conductivity", "unit": "cm/hr"},
        "max_water_content": {"specific_name": "max_water_content", "unit": "m"},
        "pet_mean": {"specific_name": "pet_mean", "unit": "mm/day"},
    }
    _dynamic_variable_mapping = {
        StandardVariable.STREAMFLOW: {
            "default_source": "usgs",
            "sources": {"usgs": {"specific_name": "q_cms_obs", "unit": "m^3/s"}},
        },
        StandardVariable.PRECIPITATION: {
            "default_source": "daymet",
            "sources": {
                "daymet": {"specific_name": "pcp_mm", "unit": "mm/day"},
            },
        },
        StandardVariable.TEMPERATURE_MAX: {
            "default_source": "daymet",
            "sources": {
                "daymet": {"specific_name": "airtemp_c_max", "unit": "°C"},
            },
        },
        StandardVariable.TEMPERATURE_MIN: {
            "default_source": "daymet",
            "sources": {
                "daymet": {"specific_name": "airtemp_c_min", "unit": "°C"},
            },
        },
        StandardVariable.DAYLIGHT_DURATION: {
            "default_source": "daymet",
            "sources": {
                "daymet": {"specific_name": "dayl", "unit": "s"},
            },
        },
        StandardVariable.SOLAR_RADIATION: {
            "default_source": "daymet",
            "sources": {
                "daymet": {"specific_name": "swdownrad_wm2", "unit": "W/m^2"},
            },
        },
        StandardVariable.SOLAR_RADIATION_DAYLIGHT: {
            "default_source": "daymet",
            "sources": {
                "daymet": {"specific_name": "swdownrad_wm2_daylight", "unit": "W/m^2"},
            },
        },
        StandardVariable.SNOW_WATER_EQUIVALENT: {
            "default_source": "daymet",
            "sources": {
                # Daymet header is "swe(mm)"; it is a state, not a daily rate.
                "daymet": {"specific_name": "swe_mm", "unit": "mm"},
            },
        },
        StandardVariable.VAPOR_PRESSURE: {
            "default_source": "daymet",
            "sources": {
                # Daymet reports vp in Pa; local reader and Zarr writer
                # convert it to hPa under the historical vp_hpa name.
                "daymet": {"specific_name": "vp_hpa", "unit": "hPa"},
            },
        },
        StandardVariable.POTENTIAL_EVAPOTRANSPIRATION: {
            "default_source": "sac-sma",
            "sources": {"sac-sma": {"specific_name": "PET", "unit": "mm/day"}},
        },
        StandardVariable.EVAPOTRANSPIRATION: {
            "default_source": "sac-sma",
            "sources": {"sac-sma": {"specific_name": "ET", "unit": "mm/day"}},
        },
    }
