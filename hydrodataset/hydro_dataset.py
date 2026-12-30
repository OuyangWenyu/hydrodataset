"""
Author: Wenyu Ouyang
Date: 2022-09-05 23:20:24
LastEditTime: 2025-11-06 19:26:20
LastEditors: Wenyu Ouyang
Description: main modules for hydrodataset
FilePath: \hydrodataset\hydrodataset\hydro_dataset.py
Copyright (c) 2021-2022 Wenyu Ouyang. All rights reserved.
"""

import os
import uuid
from abc import ABC, abstractmethod
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, Dict
from tqdm import tqdm
import xarray as xr
import pandas as pd
import numpy as np

from hydrodataset.configs.release import (
    PublishLock,
    ReleaseError,
    ReleaseLockError,
    ReleaseNotFoundError,
    ReleaseNotReadyError,
    ZARR_SCHEMA_VERSION,
    default_release_id,
    invalidate_release_component,
    mark_release_failed,
    promote_release as promote_release_pointer,
    read_current_release,
    read_current_state,
    read_json,
    read_manifest,
    read_sealed_marker,
    release_paths,
    reserve_release as reserve_release_id,
    seal_release as seal_release_store,
    update_release_metadata,
    validate_release_id,
    verify_release_integrity,
)
from hydrodataset.exceptions import (
    DatasetNotReadyError,
    DatasetPermissionError,
    HydroDatasetError,
    StationNotFoundError,
    VariableNotFoundError,
    as_permission_error,
    is_permission_error,
)

# ROOT_DIR and CACHE_DIR globals removed — data_path must be absolute.
# Use hydrodataset.configs.data_resolver.resolve_data_path() to resolve dataset ids.


def _parse_s3_binding(uri: str) -> tuple[str, str]:
    """Split an S3 URI into ``(bucket, prefix)`` for instance binding.

    The URI path is treated as the storage root/prefix; no attempt is made to
    strip a dataset name.  Invalid bucket names or traversal segments are
    rejected rather than silently falling back to global configuration.
    """
    raw = str(uri).removeprefix("s3://")
    if not raw or raw.startswith("/"):
        raise ValueError(f"Invalid S3 binding URI: {uri!r}")
    if any(ch in raw for ch in ("?", "#", "\\")):
        raise ValueError(f"Invalid S3 binding URI: {uri!r}")
    bucket, _, prefix = raw.partition("/")
    prefix = prefix.strip("/")
    segments = [segment for segment in prefix.split("/") if segment]
    if not bucket or any(segment in (".", "..") for segment in segments):
        raise ValueError(f"Invalid S3 binding URI: {uri!r}")
    return bucket, "/".join(segments)


def _release_writer(method, kind: str):
    """Serialize a release-aware cache writer and record component metadata.

    The writer builds only: it never writes ``current.json``.  A final build
    reserves its release id before the first write and is write-once; a
    staging build is resumable.  Use ``seal_release()`` after all components
    are complete and ``promote_release()`` to switch the current pointer.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        if not (self._is_cloud() and self._use_release_versioning):
            return method(self, *args, **kwargs)
        if self.read_only:
            raise PermissionError(
                "read-only dataset instances cannot write Zarr"
            )
        release_id = self._resolve_release_id(write=True)
        staging_id = getattr(self, "_staging_id", None)
        failed_ids = getattr(self, "_failed_release_ids", set())
        if staging_id is None and release_id in failed_ids:
            raise ReleaseError(
                f"release {release_id} was burned by a failed build; "
                "publish a new release id"
            )
        with self.publish_lock(release_id, staging_id=staging_id) as lock:
            if not lock.is_held():
                raise ReleaseLockError(
                    f"Publish lock for {lock.subject} is no longer held; "
                    "refusing to write"
                )
            self._publishing_release = True
            try:
                self._last_release_metadata_kind = None
                result = method(self, *args, **kwargs)
                if self._last_release_metadata_kind != kind:
                    self._update_release_metadata_from_store(kind)
                return result
            except BaseException as exc:
                if staging_id is None:
                    # A final build id is single-use.  Once a write attempt
                    # fails, burn it so neither this process nor a later one
                    # can seal or promote a partial release.
                    try:
                        bucket, prefix, _ = self._zarr_storage_config()
                        fs = self._make_s3fs()
                        paths = release_paths(
                            bucket,
                            prefix,
                            self._release_dataset_id(),
                            release_id,
                        )
                        # Only burn an id whose reservation was actually
                        # written by this build.  A competing writer that
                        # loses the reservation race must not burn it.
                        sealed_exists = fs.exists(
                            paths["sealed"].removeprefix("s3://")
                        )
                        owned = (
                            not sealed_exists
                            and release_id
                            in getattr(self, "_reserved_release_ids", set())
                        )
                        if not owned:
                            reserved = read_json(fs, paths["reserved"])
                            owned = (
                                not sealed_exists
                                and isinstance(reserved, dict)
                                and reserved.get("build_token")
                                == getattr(self, "_build_token", None)
                            )
                        if owned:
                            if hasattr(self, "_failed_release_ids"):
                                self._failed_release_ids.add(release_id)
                            mark_release_failed(
                                fs,
                                bucket=bucket,
                                prefix=prefix,
                                dataset_id=self._release_dataset_id(),
                                release_id=release_id,
                                reason=f"{kind} writer failed: "
                                f"{type(exc).__name__}: {exc}",
                            )
                    except Exception:
                        pass
                raise
            finally:
                self._publishing_release = False

    return wrapper


def _release_object_ids(method):
    """Prefer station ids from a published release Zarr over raw files.

    This keeps explicit-release and read-only reads independent of raw
    dataset objects.  Non-strict reads fall back to the wrapper's original
    implementation when the release store is not available yet.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        if not (self._is_cloud() and self._use_release_versioning):
            return method(self, *args, **kwargs)
        if getattr(self, "_publishing_release", False):
            # Writers resolve station ids from raw source data while a new
            # release is still being built.
            return method(self, *args, **kwargs)
        if getattr(self, "_release_object_ids_handled", False):
            return method(self, *args, **kwargs)

        explicit_components = (
            getattr(self, "_attributes_uri", None) is not None
            or getattr(self, "_timeseries_uri", None) is not None
        )
        if explicit_components:
            # Explicit attributes_uri/timeseries_uri stores are caller-bound
            # read-only components; they do not depend on a repository-level
            # current.json pointer.
            strict = True
            release_id = None
        else:
            strict = self.read_only or self.release is not None
            try:
                release_id = self._resolve_release_id(write=False)
            except ReleaseError:
                if strict:
                    raise
                release_id = None
        if release_id is None and not explicit_components:
            return method(self, *args, **kwargs)

        target_label = (
            "explicit component stores"
            if explicit_components
            else f"release {release_id!r}"
        )
        ids_by_kind = {}
        for kind in ("attributes", "timeseries"):
            zarr_name = self._release_zarr_name(kind)
            if zarr_name is None:
                continue
            ids = self._read_cloud_zarr_object_ids(zarr_name)
            if ids is not None:
                ids_by_kind[kind] = ids
        if not ids_by_kind:
            if strict:
                raise ReleaseNotReadyError(
                    "Release Zarr components are not ready for station "
                    f"listing ({target_label})",
                    dataset=self._release_dataset_id(),
                )
            return method(self, *args, **kwargs)
        if strict:
            missing = [
                kind
                for kind in ("attributes", "timeseries")
                if kind not in ids_by_kind
            ]
            if missing:
                raise ReleaseNotReadyError(
                    "Release Zarr component(s) not ready for station "
                    f"listing: {missing} ({target_label})",
                    dataset=self._release_dataset_id(),
                )
            if set(ids_by_kind["attributes"]) != set(
                ids_by_kind["timeseries"]
            ):
                raise ReleaseNotReadyError(
                    "Release attributes/timeseries Zarr stations differ; "
                    "refusing to list stations from an inconsistent release",
                    dataset=self._release_dataset_id(),
                )
        # The timeseries writer indexes its basin coordinate from the
        # canonical station list (normally sorted); attributes may preserve
        # source CSV order.  Prefer timeseries order for station listings.
        ids = ids_by_kind.get("timeseries")
        if ids is None:
            ids = ids_by_kind["attributes"]
        return np.array([str(value) for value in ids])

    return wrapper


class StandardVariable:
    """A class to hold standardized variable names as constants."""

    STREAMFLOW = "streamflow"
    WATER_LEVEL = "water_level"

    PRECIPITATION = "precipitation"
    CRAINF_FRAC = "crainf_frac"  # Fraction of total precipitation that is convective
    PRECIPITATION_MIN = "precipitation_min"
    PRECIPITATION_MAX = "precipitation_max"
    PRECIPITATION_MEDIAN = "precipitation_median"

    TEMPERATURE_MAX = "temperature_max"
    TEMPERATURE_MIN = "temperature_min"
    TEMPERATURE_MEAN = "temperature_mean"

    DAYLIGHT_DURATION = "daylight_duration"
    RELATIVE_DAYLIGHT_DURATION = "relative_daylight_duration"

    SOLAR_RADIATION = "solar_radiation"
    SOLAR_RADIATION_DAYLIGHT = "solar_radiation_daylight"
    SOLAR_RADIATION_MIN = "solar_radiation_min"
    SOLAR_RADIATION_MAX = "solar_radiation_max"
    SOLAR_RADIATION_MEDIAN = "solar_radiation_median"
    SOLAR_RADIATION_STD = "solar_radiation_std"
    THERMAL_RADIATION = "thermal_radiation"
    THERMAL_RADIATION_MIN = "thermal_radiation_min"
    THERMAL_RADIATION_MAX = "thermal_radiation_max"
    LONGWAVE_SOLAR_RADIATION = "longwave_solar_radiation"

    SNOW_WATER_EQUIVALENT = "snow_water_equivalent"
    SNOW_WATER_EQUIVALENT_MIN = "snow_water_equivalent_min"
    SNOW_WATER_EQUIVALENT_MAX = "snow_water_equivalent_max"
    SNOW_DEPTH = "snow_depth"
    SNOW_COVER = "snow_cover"
    SNOW_SUBLIMATION = "snow_sublimation"
    SNOW_DENSITY = "snow_density"

    VAPOR_PRESSURE = "vapor_pressure"

    SURFACE_PRESSURE = "surface_pressure"
    SURFACE_PRESSURE_MIN = "surface_pressure_min"
    SURFACE_PRESSURE_MAX = "surface_pressure_max"

    WIND_SPEED = "wind_speed"
    U_WIND_SPEED = "u_wind_speed"
    U_WIND_SPEED_MIN = "u_wind_speed_min"
    U_WIND_SPEED_MAX = "u_wind_speed_max"
    V_WIND_SPEED = "v_wind_speed"
    V_WIND_SPEED_MIN = "v_wind_speed_min"
    V_WIND_SPEED_MAX = "v_wind_speed_max"
    WIND_DIR = "wind_dir"
    LOW_LEVEL_WIND_SHEAR = "low_level_wind_shear"
    DEEP_LEVEL_WIND_SHEAR = "deep_level_wind_shear"

    RELATIVE_HUMIDITY = "relative_humidity"
    SPECIFIC_HUMIDITY = "specific_humidity"
    RELATIVE_HUMIDITY_MIN = "relative_humidity_min"
    RELATIVE_HUMIDITY_MAX = "relative_humidity_max"
    RELATIVE_HUMIDITY_MEDIAN = "relative_humidity_median"
    TOTAL_COLUMN_WATER_VAPOUR = "total_column_water_vapour"

    CAPE = "cape"  # Convective available potential energy
    CIN = "cin"  # Convective inhibition

    POTENTIAL_EVAPOTRANSPIRATION = "potential_evapotranspiration"
    EVAPORATION = "evaporation"
    EVAPOTRANSPIRATION = "evapotranspiration"

    SOIL_MOISTURE = "soil_moisture"
    VOLUMETRIC_SOIL_WATER_LAYER1 = "volumetric_soil_water_layer1"  # 0-7cm
    VOLUMETRIC_SOIL_WATER_LAYER1_MIN = "volumetric_soil_water_layer1_min"
    VOLUMETRIC_SOIL_WATER_LAYER1_MAX = "volumetric_soil_water_layer1_max"
    VOLUMETRIC_SOIL_WATER_LAYER2 = "volumetric_soil_water_layer2"  # 7-28cm
    VOLUMETRIC_SOIL_WATER_LAYER2_MIN = "volumetric_soil_water_layer2_min"
    VOLUMETRIC_SOIL_WATER_LAYER2_MAX = "volumetric_soil_water_layer2_max"
    VOLUMETRIC_SOIL_WATER_LAYER3 = "volumetric_soil_water_layer3"  # 28-100cm
    VOLUMETRIC_SOIL_WATER_LAYER3_MIN = "volumetric_soil_water_layer3_min"
    VOLUMETRIC_SOIL_WATER_LAYER3_MAX = "volumetric_soil_water_layer3_max"
    VOLUMETRIC_SOIL_WATER_LAYER4 = "volumetric_soil_water_layer4"  # 100-289cm
    VOLUMETRIC_SOIL_WATER_LAYER4_MIN = "volumetric_soil_water_layer4_min"
    VOLUMETRIC_SOIL_WATER_LAYER4_MAX = "volumetric_soil_water_layer4_max"

    MIN_RAIN_RATE = "min_rain_rate"
    MAX_RAIN_RATE = "max_rain_rate"

    GROUND_HEAT_FLUX = "ground_heat_flux"


class HydroDataset(ABC):
    """An interface for Hydrological Dataset.

    Subclasses wrap an aqua_fetch reader (``self.aqua_fetch``) and standardize
    its data through the ADR 0001 resolver: ``resolve_data_path`` returns an
    absolute URI (local path or ``s3://``) which is passed as ``uri``. Data is
    cached locally as NetCDF (or as Zarr on cloud storage) and exposed through
    the standard ``read_attr_xrdataset`` / ``read_ts_xrdataset`` APIs using
    standardized variable names.

    Parameters
    ----------
    uri : str
        Absolute path (local) or ``s3://`` URI (cloud) of the dataset root.
    cache_path : str or Path, optional
        Cache directory for the NetCDF/Zarr caches. When omitted the default
        cache directory from ``~/hydro_setting.yml`` is used.
    """

    # A unified definition for static variables, including name mapping and units
    _base_static_definitions = {
        "area": {"specific_name": "area_km2", "unit": "km^2"},
        "p_mean": {"specific_name": "p_mean", "unit": "mm/day"},
    }
    # variable name map for timeseries
    _dynamic_variable_mapping = {}
    # Release-aware cloud Zarr layout.  Enabled per dataset so existing flat
    # cloud stores keep working until they are republished under a release.
    _use_release_versioning = False
    # Optional raw-dataset suffix inside the storage URI.  Caravan's raw URI
    # ends in ``CARAVAN/Caravan/Caravan`` while releases live under the storage
    # root; stripping that suffix keeps instance binding correct.
    _release_uri_suffix = ""

    def __init_subclass__(cls, **kwargs):
        """Wire generic release handling into opted-in dataset wrappers."""
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "_use_release_versioning", False):
            return
        for method_name, kind in (
            ("cache_attributes_to_zarr", "attributes"),
            ("cache_timeseries_to_zarr", "timeseries"),
            ("cache_stations_to_zarr", "stations"),
        ):
            method = cls.__dict__.get(method_name)
            if method is not None and callable(method):
                setattr(cls, method_name, _release_writer(method, kind))
        method = cls.__dict__.get("read_object_ids")
        if method is not None and callable(method):
            setattr(cls, "read_object_ids", _release_object_ids(method))

    def __init__(
        self,
        uri,
        cache_path=None,
        *,
        release=None,
        read_only=False,
        storage_options=None,
        attributes_uri=None,
        timeseries_uri=None,
    ):
        from pathlib import PurePosixPath

        uri_str = str(uri)
        if uri_str.startswith("s3://"):
            # S3 URI — skip local path validation
            self.data_source_dir = uri_str
            if getattr(self.__class__, "_use_release_versioning", False):
                binding_uri = uri_str
                suffix = getattr(self.__class__, "_release_uri_suffix", "")
                if suffix:
                    trimmed = binding_uri.rstrip("/")
                    if trimmed.endswith(suffix):
                        binding_uri = trimmed[: -len(suffix)]
                self._bound_bucket, self._bound_prefix = _parse_s3_binding(
                    binding_uri
                )
            else:
                self._bound_bucket = None
                self._bound_prefix = None
        else:
            data_path = Path(uri_str)
            # Accept both POSIX (/data/hydro) and Windows (C:\data\hydro) absolute forms
            if not (
                PurePosixPath(str(data_path)).is_absolute()
                or data_path.is_absolute()
            ):
                raise ValueError(
                    f"uri must be an absolute path. "
                    f"Use hydrodataset.configs.data_resolver.resolve_data_path() "
                    f"to resolve from a dataset id. "
                    f"Got: {data_path}"
                )
            self.data_source_dir = data_path
            if not self.data_source_dir.is_dir():
                self.data_source_dir.mkdir(parents=True)
            self._bound_bucket = None
            self._bound_prefix = None
        if cache_path is None:
            from hydrodataset.configs.settings import get_cache_dir

            self.cache_dir = get_cache_dir()
        else:
            self.cache_dir = Path(cache_path)
        if not self.cache_dir.is_dir():
            self.cache_dir.mkdir(parents=True)
        self.release = validate_release_id(release) if release is not None else None
        if (attributes_uri is None) != (timeseries_uri is None):
            raise ValueError(
                "attributes_uri and timeseries_uri must be provided together"
            )
        if attributes_uri is not None and not self._is_cloud():
            raise ValueError(
                "explicit attributes_uri/timeseries_uri require an s3:// uri"
            )
        if attributes_uri is not None and self.release is not None:
            raise ValueError(
                "attributes_uri/timeseries_uri cannot be combined with "
                "release; bind the release path explicitly or use the "
                "standard release layout"
            )
        for label, value in (
            ("attributes_uri", attributes_uri),
            ("timeseries_uri", timeseries_uri),
        ):
            if isinstance(value, str) and not value.startswith("s3://"):
                raise ValueError(
                    f"{label} must be an s3:// URI or a zarr store object"
                )
        self._attributes_uri = attributes_uri
        self._timeseries_uri = timeseries_uri
        # Explicitly bound component locations are read-only sources: never
        # allow cache_*_to_zarr to overwrite a caller-provided store.
        self.read_only = bool(read_only or attributes_uri is not None)
        # Optional S3 connection settings for repositories other than the
        # default one.  The bucket/prefix keys select the repository; the
        # remaining keys are passed to s3fs/zarr.
        self._storage_options = dict(storage_options) if storage_options else None
        self._active_release_id = None
        self._held_publish_lock = None
        self._last_release_metadata_kind = None
        self._publishing_release = False
        # One build token identifies reservations made by this instance.  A
        # final release id is single-use; see release.reserve_release().
        self._build_token = uuid.uuid4().hex
        self._staging_id = None
        self._reserved_release_ids = set()
        self._failed_release_ids = set()
        self._failed_seal_ids = set()

        # Merge static variable definitions
        self._static_variable_definitions = self._base_static_definitions.copy()
        if hasattr(self.__class__, "_subclass_static_definitions"):
            self._static_variable_definitions.update(self._subclass_static_definitions)

    def get_name(self):
        raise NotImplementedError

    def set_data_source_describe(self):
        raise NotImplementedError

    def download_data_source(self):
        raise NotImplementedError

    def is_data_ready(self):
        raise NotImplementedError

    def read_object_ids(self) -> np.ndarray:
        """Read watershed station ID list."""
        if hasattr(self, "aqua_fetch"):
            stations_list = self.aqua_fetch.stations()
            return np.sort(np.array(stations_list))
        raise NotImplementedError

    def read_target_cols(
        self, gage_id_lst=None, t_range=None, target_cols=None, **kwargs
    ) -> np.ndarray:
        raise NotImplementedError

    def read_relevant_cols(
        self, gage_id_lst=None, t_range=None, var_lst=None, forcing_type=None, **kwargs
    ) -> np.ndarray:
        """3d data (site_num * time_length * var_num), time-series data"""
        raise NotImplementedError

    def read_constant_cols(
        self, gage_id_lst=None, var_lst=None, **kwargs
    ) -> np.ndarray:
        """2d data (site_num * var_num), non-time-series data"""
        raise NotImplementedError

    def read_other_cols(
        self, object_ids=None, other_cols: dict = None, **kwargs
    ) -> dict:
        """some data which cannot be easily treated as constant vars or time-series with same length as relevant vars
        CONVENTION: other_cols is a dict, where each item is also a dict with all params in it
        """
        raise NotImplementedError

    def get_constant_cols(self) -> np.ndarray:
        """the constant cols in this data_source"""
        raise NotImplementedError

    def get_relevant_cols(self) -> np.ndarray:
        """the relevant cols in this data_source"""
        raise NotImplementedError

    def get_target_cols(self) -> np.ndarray:
        """the target cols in this data_source"""
        raise NotImplementedError

    def get_other_cols(self) -> dict:
        """the other cols in this data_source"""
        raise NotImplementedError

    def _dynamic_features(self) -> list:
        """the dynamic features in this data_source"""
        if hasattr(self, "aqua_fetch"):
            original_features = self.aqua_fetch.dynamic_features
            return self._clean_feature_names(original_features)
        raise NotImplementedError

    @staticmethod
    def _clean_feature_names(feature_names):
        """Clean feature names to be compatible with NetCDF format and our internal standard.

        The cleaning process follows these steps:
        1. Remove units in parentheses (along with any preceding whitespace)
           e.g., 'Prcp(mm/day)' -> 'Prcp' or 'Temp (°C)' -> 'Temp'
        2. Convert all characters to lowercase
           e.g., 'Prcp' -> 'prcp'
        3. Remove any remaining invalid characters (only keep a-z, 0-9, and _)
           This ensures NetCDF variable naming compliance

        Args:
            feature_names (list or pd.Index): Original feature names that may contain
                units and special characters

        Returns:
            list: Cleaned feature names with only lowercase letters, numbers, and underscores

        Examples:
            >>> _clean_feature_names(['Prcp(mm/day)_daymet', 'Temp (°C)'])
            ['prcp_daymet', 'temp']
        """
        if not isinstance(feature_names, pd.Index):
            feature_names = pd.Index(feature_names)

        # Remove units in parentheses, then convert to lowercase
        cleaned_names = feature_names.str.replace(
            r"\s*\([^)]*\)", "", regex=True
        ).str.lower()
        # Replace any remaining invalid characters
        cleaned_names = cleaned_names.str.replace(r"""[^a-z0-9_]""", "", regex=True)
        return cleaned_names.tolist()

    def _static_features(self) -> list:
        """the static features in this data_source"""
        if hasattr(self, "aqua_fetch"):
            original_features = self.aqua_fetch.static_features
            return self._clean_feature_names(original_features)
        raise NotImplementedError

    @property
    @abstractmethod
    def _attributes_cache_filename(self):
        pass

    @property
    @abstractmethod
    def _timeseries_cache_filename(self):
        pass

    @property
    @abstractmethod
    def default_t_range(self):
        pass

    def cache_timeseries_xrdataset(self):
        if hasattr(self, "aqua_fetch"):
            # Build a lookup map from specific name to unit
            unit_lookup = {}
            if hasattr(self, "_dynamic_variable_mapping"):
                for (
                    std_name,
                    mapping_info,
                ) in self._dynamic_variable_mapping.items():
                    for source, source_info in mapping_info["sources"].items():
                        unit_lookup[source_info["specific_name"]] = source_info["unit"]

            gage_id_lst = self.read_object_ids().tolist()
            original_var_lst = self.aqua_fetch.dynamic_features
            cleaned_var_lst = self._clean_feature_names(original_var_lst)
            # Create a mapping from original variable names to cleaned names
            # to ensure correct correspondence even if list order changes
            var_name_mapping = dict(zip(original_var_lst, cleaned_var_lst))

            batch_data = self.aqua_fetch.fetch_stations_features(
                stations=gage_id_lst,
                dynamic_features=original_var_lst,
                static_features=None,
                st=self.default_t_range[0],
                en=self.default_t_range[1],
                as_dataframe=False,
            )

            dynamic_data = (
                batch_data[1] if isinstance(batch_data, tuple) else batch_data
            )

            new_data_vars = {}
            time_coord = dynamic_data.coords["time"]

            # Process only the variables that exist in the data source
            # Subclasses can add additional variables in their override methods
            for original_var in tqdm(
                original_var_lst,
                desc="Processing variables",
                total=len(original_var_lst),
            ):
                cleaned_var = var_name_mapping[original_var]
                var_data = []
                for station in gage_id_lst:
                    if station in dynamic_data.data_vars:
                        station_data = dynamic_data[station].sel(
                            dynamic_features=original_var
                        )
                        if "dynamic_features" in station_data.coords:
                            station_data = station_data.drop("dynamic_features")
                        var_data.append(station_data)

                if var_data:
                    combined = xr.concat(var_data, dim="basin")
                    combined["basin"] = gage_id_lst
                    combined.attrs["units"] = unit_lookup.get(cleaned_var, "unknown")
                    new_data_vars[cleaned_var] = combined

            new_ds = xr.Dataset(
                data_vars=new_data_vars,
                coords={
                    "basin": gage_id_lst,
                    "time": time_coord,
                },
            )

            batch_filepath = self.cache_dir.joinpath(self._timeseries_cache_filename)
            batch_filepath.parent.mkdir(parents=True, exist_ok=True)
            new_ds.to_netcdf(batch_filepath)
            print(f"成功保存到: {batch_filepath}")
        else:
            raise NotImplementedError

    def _assign_units_to_dataset(self, ds, units_map):
        def get_unit_by_prefix(var_name):
            for prefix, unit in units_map.items():
                if var_name.startswith(prefix):
                    return unit
            return None

        def get_unit(var_name):
            prefix_unit = get_unit_by_prefix(var_name)
            if prefix_unit:
                return prefix_unit
            return "undefined"

        for var in ds.data_vars:
            unit = get_unit(var)
            ds[var].attrs["units"] = unit
            if unit == "class":
                ds[var].attrs["description"] = "Classification code"
        return ds

        return ds

    def _get_attribute_units(self) -> dict:
        """Builds a unit dictionary from the static variable definitions."""
        return {
            info["specific_name"]: info["unit"]
            for std_name, info in self._static_variable_definitions.items()
        }

    def _write_zarr_units(self, root, kind: str) -> None:
        """Attach a ``units`` attr to each data array of a cloud zarr group.

        Mirrors the units the local NetCDF cache writes, so cloud zarr is
        self-describing and consistent with local. Keys are cleaned with
        ``_clean_feature_names`` to match the zarr array names exactly.

        Args:
            root: an open ``zarr`` group (the timeseries or attributes store).
            kind: ``"dynamic"`` for timeseries variables (unit source is
                ``_dynamic_variable_mapping``, default ``"unknown"``) or
                ``"static"`` for attributes (unit source is
                ``_static_variable_definitions``, default ``"undefined"``).

        Coordinate/bookkeeping arrays (``basin``/``time``/``_progress``) are
        skipped.
        """
        clean = self._clean_feature_names
        if kind == "dynamic":
            lookup = {}
            for info in getattr(self, "_dynamic_variable_mapping", {}).values():
                for src in info.get("sources", {}).values():
                    lookup[clean([src["specific_name"]])[0]] = src.get(
                        "unit", "unknown"
                    )
            default = "unknown"
        else:
            lookup = {
                clean([info["specific_name"]])[0]: info["unit"]
                for info in self._static_variable_definitions.values()
            }
            default = "undefined"
        for name in root.array_keys():
            if name in ("basin", "time", "_progress"):
                continue
            root[name].attrs["units"] = lookup.get(name, default)

    def _zarr_ensure_dynamic_vars(
        self,
        root,
        var_names,
        n: int,
        nt: int,
        chunk_b: int,
        chunk_t: int,
        dtype: str = "float64",
    ):
        """Create arrays absent from an existing resumable timeseries store.

        Older stores were created with a smaller variable set.  When the
        schema gains variables, ``mode="a"`` alone silently leaves them
        missing, and the per-basin ``_progress`` flags make every batch look
        complete.  Add the missing arrays and reset progress so the next run
        fills them.
        """
        missing = [vn for vn in var_names if vn not in root]
        for vn in missing:
            arr = root.create_array(
                vn,
                shape=(n, nt),
                chunks=(chunk_b, chunk_t),
                dtype=dtype,
                fill_value=np.nan,
            )
            arr.attrs["_ARRAY_DIMENSIONS"] = ["basin", "time"]
        if missing and "_progress" in root:
            root["_progress"][:] = 0
        return missing

    def cache_attributes_xrdataset(self):
        if hasattr(self, "aqua_fetch"):
            df_attr = self.aqua_fetch.fetch_static_features()
            print(df_attr.columns)
            # Clean column names using the unified method
            df_attr.columns = self._clean_feature_names(df_attr.columns)
            # Remove duplicate columns if any (keep first occurrence)
            if df_attr.columns.duplicated().any():
                df_attr = df_attr.loc[:, ~df_attr.columns.duplicated()]
            # Ensure index is string type for basin IDs
            df_attr.index = df_attr.index.astype(str)
            ds_attr = df_attr.to_xarray()
            # Check if the coordinate is named 'basin', if not rename it
            coord_names = list(ds_attr.dims.keys())
            if len(coord_names) > 0 and coord_names[0] != "basin":
                ds_attr = ds_attr.rename({coord_names[0]: "basin"})
            units_map = self._get_attribute_units()
            ds_attr = self._assign_units_to_dataset(ds_attr, units_map)
            ds_attr.to_netcdf(self.cache_dir.joinpath(self._attributes_cache_filename))
        else:
            raise NotImplementedError

    def read_attr_xrdataset(
        self,
        gage_id_lst: list = None,
        var_lst: list = None,
        to_numeric: bool = True,
        **kwargs,
    ) -> xr.Dataset:
        """Reads attribute data for a list of basins using standardized variable names.

        Args:
            gage_id_lst: A list of basin identifiers.
            var_lst: A list of **standard** attribute names to retrieve.
                If None, nothing will be returned.
            to_numeric: If True, converts all non-numeric variables to numeric codes
                and stores the original labels in the variable's attributes.
                Defaults to True.

        Returns:
            An xarray Dataset containing the attribute data for the requested basins,
            with variables named using the standard names.

        Raises:
            StationNotFoundError: A requested basin is absent from the store.
            VariableNotFoundError: A requested variable is unknown or absent.
            DatasetPermissionError: The local cache or S3 store is not readable.
            DatasetNotReadyError: The cache is missing and could not be prepared.
        """
        if not var_lst:
            return None

        # 1. Translate standard names to dataset-specific names
        target_vars_to_fetch = []
        rename_map = {}
        for std_name in var_lst:
            if std_name not in self._static_variable_definitions:
                raise VariableNotFoundError(
                    f"'{std_name}' is not a recognized standard static variable.",
                    missing=[std_name],
                    dataset=self._release_dataset_id(),
                    kind="attributes",
                )
            actual_var_name = self._static_variable_definitions[std_name][
                "specific_name"
            ]
            target_vars_to_fetch.append(actual_var_name)
            rename_map[actual_var_name] = std_name

        # 2. Read data from cache using actual variable names
        try:
            attr_ds = self._load_attr_dataset()
        except HydroDatasetError:
            raise
        except Exception as exc:
            self._raise_if_permission_denied(exc, "reading attribute data")
            raise

        # 3. Select variables and basins
        missing_actual = [
            var for var in target_vars_to_fetch if var not in attr_ds.data_vars
        ]
        if missing_actual:
            missing_std = [rename_map.get(var, var) for var in missing_actual]
            raise VariableNotFoundError(
                "The following variables are missing from the attribute cache: "
                f"{missing_std}",
                missing=missing_std,
                dataset=self._release_dataset_id(),
                kind="attributes",
            )

        ds_subset = attr_ds[target_vars_to_fetch]
        if gage_id_lst is not None:
            valid_gages = self._select_requested_basins(
                ds_subset, gage_id_lst, kind="attributes"
            )
            ds_selected = ds_subset.sel(basin=valid_gages)
        else:
            ds_selected = ds_subset

        # 4. Rename to standard names
        final_ds = ds_selected.rename(rename_map)

        if not to_numeric:
            return final_ds

        # 5. If to_numeric is True, perform conversion
        converted_ds = xr.Dataset(coords=final_ds.coords)
        for var_name, da in final_ds.data_vars.items():
            if np.issubdtype(da.dtype, np.number):
                converted_ds[var_name] = da
            else:
                # Assumes string-like array that needs factorizing
                numeric_vals, labels = pd.factorize(da.values, sort=True)
                new_da = xr.DataArray(
                    numeric_vals,
                    coords=da.coords,
                    dims=da.dims,
                    name=da.name,
                    attrs=da.attrs,  # Preserve original attributes
                )
                new_da.attrs["labels"] = labels.tolist()
                converted_ds[var_name] = new_da
        return converted_ds

    # ── Cloud utilities ───────────────────────────────────────────────────────

    def _is_cloud(self) -> bool:
        return str(self.data_source_dir).startswith("s3://")

    def _zarr_storage_config(self):
        """Return ``(bucket, prefix, zarr_storage_options)`` for this reader."""
        from hydrodataset.configs.settings import get_s3_config

        cfg = get_s3_config()
        bucket = cfg.get("bucket")
        prefix = cfg.get("prefix") or ""
        # For release-aware readers the instance URI itself binds the storage
        # root.  This is what lets CamelsUs("s3://other-bucket/prefix") point
        # at an isolated repository instead of silently using the global
        # settings bucket.  Legacy readers keep the historical config-based
        # root because their URI includes dataset-specific subpaths.
        bound_bucket = getattr(self, "_bound_bucket", None)
        bound_prefix = getattr(self, "_bound_prefix", None)
        if bound_bucket is not None:
            bucket = bound_bucket
            prefix = bound_prefix or ""
        opts = {
            "key": cfg.get("access_key_id"),
            "secret": cfg.get("secret_access_key"),
            "endpoint_url": cfg.get("endpoint_url"),
            "config_kwargs": {"s3": {"addressing_style": "virtual"}},
        }
        if self._storage_options:
            if self._storage_options.get("bucket"):
                bucket = self._storage_options["bucket"]
            if "prefix" in self._storage_options:
                prefix = self._storage_options.get("prefix") or ""
            opts.update(
                {
                    k: v
                    for k, v in self._storage_options.items()
                    if k not in ("bucket", "prefix")
                }
            )
        if not bucket:
            raise ReleaseError("S3 bucket is required for cloud reads")
        return bucket, prefix, opts

    def _make_s3fs(self):
        """Create an s3fs filesystem from storage.s3 in hydro_setting.yml."""
        import s3fs

        _bucket, _prefix, opts = self._zarr_storage_config()
        return s3fs.S3FileSystem(**opts)

    def _release_dataset_id(self) -> str:
        """Canonical dataset id for the release layout (e.g. ``camels_us``)."""
        return getattr(
            self.__class__,
            "_dataset_id",
            self.__class__.__module__.rsplit(".", 1)[-1],
        )

    def _release_zarr_name(self, kind: str):
        """Return the Zarr store name underlying one release component."""
        if kind == "attributes":
            return self._attributes_cache_filename.replace(".nc", ".zarr")
        if kind == "timeseries":
            override = getattr(self, "_cloud_timeseries_zarr_name", None)
            if override:
                return override
            name = self._timeseries_cache_filename
            if str(name).endswith(".nc"):
                return str(name).replace(".nc", ".zarr")
        if kind == "stations":
            name = getattr(self, "_stations_cache_filename", None)
            if name is not None:
                return str(name).replace(".nc", ".zarr")
        return None

    def _resolve_release_id(self, *, write: bool = False):
        """Resolve the release id for a cloud Zarr target.

        Explicit ``release`` wins.  For reads, ``current.json`` is used when
        no commit log exists (legacy repositories), otherwise the highest
        commit is authoritative.  For writes, a new publisher may omit
        ``release`` only when no current release exists (the default release id
        is then used).
        """
        if self.release is not None:
            return validate_release_id(self.release)
        if self._active_release_id:
            return self._active_release_id
        if not (self._is_cloud() and self._use_release_versioning):
            return None

        bucket, prefix, _ = self._zarr_storage_config()
        current = read_current_release(
            self._make_s3fs(), bucket, prefix, self._release_dataset_id()
        )
        if write:
            if current is not None:
                raise ReleaseError(
                    f"dataset {self._release_dataset_id()} already has current "
                    f"release {current}; pass release='...' to publish a new "
                    "immutable release"
                )
            release_id = default_release_id()
            self._active_release_id = release_id
            return release_id
        if current is not None:
            return current
        if self.read_only:
            raise ReleaseNotFoundError(
                f"No current release pointer for {self._release_dataset_id()}"
            )
        return None

    def _resolve_zarr_path(self, zarr_name: str, *, write: bool = False):
        """Resolve a cloud Zarr target.

        Returns ``(uri, storage_options, release_id, kind, use_release)``.
        Datasets that have not opted into release versioning (or that have no
        release pointer yet and are not read-only/explicitly pinned) keep using
        the legacy ``zarr/<cache-name>.zarr`` location.
        """
        bucket, prefix, opts = self._zarr_storage_config()
        prefix = str(prefix or "").strip("/")
        prefix_root = f"{prefix}/" if prefix else ""
        legacy = f"s3://{bucket}/{prefix_root}zarr/{zarr_name}"
        kind = None
        if zarr_name.endswith("_attributes.zarr"):
            kind = "attributes"
        elif zarr_name.endswith("_timeseries.zarr"):
            kind = "timeseries"
        elif zarr_name.endswith("_stations.zarr"):
            kind = "stations"

        explicit_uri = None
        if kind == "attributes":
            explicit_uri = self._attributes_uri
        elif kind == "timeseries":
            explicit_uri = self._timeseries_uri
        if explicit_uri is not None:
            if write:
                raise PermissionError(
                    "explicit attributes_uri/timeseries_uri stores are read-only"
                )
            return (
                explicit_uri,
                opts,
                self.release or self._active_release_id,
                kind,
                True,
            )

        if write and self.read_only:
            raise PermissionError("read-only dataset instances cannot write Zarr")
        if kind == "stations" and (
            self._attributes_uri is not None or self._timeseries_uri is not None
        ):
            raise ReleaseNotReadyError(
                "stations.zarr is not bound when only explicit "
                "attributes_uri/timeseries_uri are provided",
                dataset=self._release_dataset_id(),
            )
        if not (self._is_cloud() and self._use_release_versioning):
            return legacy, opts, None, None, False
        if kind is None:
            return legacy, opts, None, None, False

        release_id = self._resolve_release_id(write=write)
        if release_id is None:
            return legacy, opts, None, kind, False
        staging_id = getattr(self, "_staging_id", None)
        paths = release_paths(
            bucket,
            prefix,
            self._release_dataset_id(),
            release_id,
            staging_id=staging_id,
        )
        if write:
            fs = self._make_s3fs()
            if staging_id is not None:
                # Staging builds are resumable.  Clear this component's old
                # completion record before its store is overwritten so a
                # failed rewrite cannot leave a stale record behind.
                invalidate_release_component(
                    fs,
                    bucket=bucket,
                    prefix=prefix,
                    dataset_id=self._release_dataset_id(),
                    release_id=release_id,
                    kind=kind,
                    staging_id=staging_id,
                )
                return paths[kind], opts, release_id, kind, True
            if fs.exists(paths["sealed"].removeprefix("s3://")):
                raise ReleaseError(
                    f"release {release_id} is sealed and immutable; publish a "
                    "new release id instead"
                )
            if fs.exists(paths["failed"].removeprefix("s3://")):
                raise ReleaseError(
                    f"release {release_id} was burned by an interrupted "
                    "build; publish a new release id"
                )
            build_token = getattr(self, "_build_token", None)
            if not build_token:
                build_token = uuid.uuid4().hex
                self._build_token = build_token
            reserved = read_json(fs, paths["reserved"])
            if reserved is None:
                if fs.exists(paths["release_root"].removeprefix("s3://")):
                    raise ReleaseError(
                        f"release {release_id} already exists and was not "
                        "reserved by this build; publish a new release id"
                    )
                reserve_release_id(
                    fs,
                    bucket=bucket,
                    prefix=prefix,
                    dataset_id=self._release_dataset_id(),
                    release_id=release_id,
                    build_token=build_token,
                )
                self._reserved_release_ids.add(release_id)
            elif (
                not isinstance(reserved, dict)
                or reserved.get("build_token") != build_token
            ):
                raise ReleaseError(
                    f"release {release_id} is reserved by another or an "
                    "interrupted build; publish a new release id or use a "
                    "staging build"
                )
            else:
                self._reserved_release_ids.add(release_id)
            manifest = read_manifest(
                fs,
                bucket,
                prefix,
                self._release_dataset_id(),
                release_id,
            )
            if isinstance(manifest, dict) and manifest.get(kind):
                raise ReleaseError(
                    f"release {release_id} component {kind!r} is already "
                    "recorded; final release components are write-once"
                )
        return paths[kind], opts, release_id, kind, True

    def _zarr_path_and_opts(self, zarr_name: str, *, write: bool = False):
        """Return (s3_uri, storage_options) for a zarr store on OSS.

        zarr 3 manages its own async fs internally; passing storage_options
        avoids the event-loop mismatch caused by mixing a sync s3fs with
        zarr's internal async loop.
        """
        out, opts, _release_id, _kind, _use_release = self._resolve_zarr_path(
            zarr_name, write=write
        )
        return out, opts

    def _update_release_metadata(
        self,
        kind: str,
        stations=None,
        *,
        variables=None,
        time_axis=None,
    ):
        """Write manifest.json after a release-aware Zarr write."""
        if not (self._is_cloud() and self._use_release_versioning):
            return None
        release_id = self._resolve_release_id(write=True)
        bucket, prefix, _ = self._zarr_storage_config()
        manifest = update_release_metadata(
            self._make_s3fs(),
            bucket=bucket,
            prefix=prefix,
            dataset_id=self._release_dataset_id(),
            release_id=release_id,
            kind=kind,
            stations=stations,
            upstream_version=getattr(self, "_upstream_version", None),
            schema_version=getattr(
                self, "_zarr_schema_version", ZARR_SCHEMA_VERSION
            ),
            variables=variables,
            time_axis=time_axis,
            staging_id=getattr(self, "_staging_id", None),
            build_token=getattr(self, "_build_token", None),
        )
        self._last_release_metadata_kind = kind
        return manifest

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
        missing_count=None,
        total_count=None,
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

    def _release_metadata_from_store(self, kind: str):
        """Build manifest metadata by inspecting a written release Zarr."""
        import zarr

        zarr_name = self._release_zarr_name(kind)
        if zarr_name is None:
            raise ReleaseError(
                f"Cannot resolve {kind} Zarr name for release metadata"
            )
        out, opts, release_id, _kind, _use_release = self._resolve_zarr_path(
            zarr_name, write=False
        )
        root = zarr.open_group(
            out, mode="r", storage_options=opts, zarr_format=2
        )
        coordinate = "ID" if kind == "stations" else "basin"
        if coordinate not in root:
            raise ReleaseError(
                f"Release {kind} Zarr has no {coordinate} coordinate: {out}"
            )
        stations = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in root[coordinate][:]
        ]
        variables = {}
        for name in sorted(root.array_keys()):
            if name in ("basin", "time", "ID", "_progress"):
                continue
            array = root[name]
            missing_count = None
            total_count = None
            if kind == "attributes":
                values = np.asarray(array[:])
                total_count = int(values.size)
                try:
                    if np.issubdtype(values.dtype, np.number):
                        missing_count = int(np.isnan(values).sum())
                    else:
                        missing_count = int(pd.isna(values).sum())
                except (TypeError, ValueError):
                    missing_count = None
            else:
                total_count = int(np.prod(array.shape)) if array.shape else 0
            if kind == "attributes":
                source_entries = self._release_static_source_entries(name)
            elif kind == "timeseries":
                source_entries = self._release_dynamic_source_entries(name)
            else:
                source_entries = []
            variables[name] = self._release_variable_metadata(
                array,
                source_entries=source_entries,
                missing_count=missing_count,
                total_count=total_count,
            )

        time_axis = None
        if kind == "timeseries":
            if "time" not in root:
                raise ReleaseError(
                    f"Release timeseries Zarr has no time coordinate: {out}"
                )
            raw_times = np.asarray(root["time"][:])
            units = str(root["time"].attrs.get("units", ""))
            if np.issubdtype(raw_times.dtype, np.datetime64):
                times = pd.DatetimeIndex(raw_times)
            elif "nanoseconds" in units:
                times = pd.to_datetime(raw_times, unit="ns")
            elif "microseconds" in units:
                times = pd.to_datetime(raw_times, unit="us")
            elif "milliseconds" in units:
                times = pd.to_datetime(raw_times, unit="ms")
            elif "seconds" in units:
                times = pd.to_datetime(raw_times, unit="s")
            elif "days" in units:
                times = pd.to_datetime(raw_times, unit="D")
            else:
                times = pd.to_datetime(raw_times, unit="ns")
            time_axis = self._release_time_axis(times)
            del raw_times
        return stations, variables, time_axis

    def _update_release_metadata_from_store(self, kind: str):
        stations, variables, time_axis = self._release_metadata_from_store(
            kind
        )
        return self._update_release_metadata(
            kind,
            stations=None if kind == "stations" else stations,
            variables=variables,
            time_axis=time_axis,
        )

    @contextmanager
    def publish_lock(
        self,
        release_id=None,
        *,
        ttl_seconds: int = 3600,
        timeout: float = 0.0,
        force: bool = False,
        staging_id=None,
    ):
        """Hold the build lock for one release or staging build.

        Use this around a multi-step publication to keep the whole sequence
        under one lock::

            with ds.publish_lock("2026.12.2"):
                ds.cache_attributes_to_zarr()
                ds.cache_timeseries_to_zarr()
                ds.seal_release()

        ``cache_*_to_zarr`` acquires the same lock automatically when called
        directly, so nesting is safe.  Pass ``staging_id`` (or set
        ``ds._staging_id`` through ``ds.staging_publication()``) to build in a
        resumable staging directory.
        """
        if not (self._is_cloud() and self._use_release_versioning):
            raise ReleaseError(
                "publish_lock is only supported for release-aware cloud readers"
            )
        if self.read_only:
            raise PermissionError(
                "read-only dataset instances cannot acquire a publish lock"
            )
        if staging_id is None:
            staging_id = getattr(self, "_staging_id", None)
        else:
            staging_id = validate_release_id(staging_id)
        if release_id is None:
            release_id = self._resolve_release_id(write=True)
        else:
            release_id = validate_release_id(release_id)
            if self.release is not None and self.release != release_id:
                raise ValueError(
                    f"publish_lock release {release_id!r} does not match "
                    f"the instance release {self.release!r}"
                )
            if (
                self._active_release_id
                and self._active_release_id != release_id
            ):
                raise ValueError(
                    f"publish_lock release {release_id!r} does not match "
                    f"the active release {self._active_release_id!r}"
                )
            if self.release is None and not self._active_release_id:
                self._active_release_id = release_id

        held = getattr(self, "_held_publish_lock", None)
        if held is not None:
            if (
                held.release_id == release_id
                and held.staging_id == staging_id
            ):
                if not held.is_held():
                    raise ReleaseLockError(
                        f"Publish lock for {held.subject} is no longer held; "
                        "refusing to reuse it"
                    )
                yield held
                return
            raise ReleaseLockError(
                f"This reader already holds the publish lock for "
                f"{held.subject}"
            )

        bucket, prefix, _ = self._zarr_storage_config()
        lock = PublishLock(
            self._make_s3fs(),
            bucket=bucket,
            prefix=prefix,
            dataset_id=self._release_dataset_id(),
            release_id=release_id,
            staging_id=staging_id,
            ttl_seconds=ttl_seconds,
        )
        lock.acquire(timeout=timeout, force=force)
        self._held_publish_lock = lock
        try:
            yield lock
        finally:
            try:
                lock.release()
            finally:
                self._held_publish_lock = None

    def force_unlock_release(self, release_id=None) -> None:
        """Revoke the build lock of one release after confirming no publisher runs.

        Only the specified release's generation is revoked.  Staging locks and
        any newer generation are separate lock objects and remain untouched.
        The current pointer has no lock because it is updated by commit CAS.
        """
        if not (self._is_cloud() and self._use_release_versioning):
            raise ReleaseError(
                "force_unlock_release is only supported for release-aware "
                "cloud readers"
            )
        release_id = (
            release_id
            or self.release
            or self._active_release_id
            or self.release_id
        )
        if not release_id:
            raise ReleaseError("No release selected")
        release_id = validate_release_id(release_id)
        bucket, prefix, _ = self._zarr_storage_config()
        PublishLock(
            self._make_s3fs(),
            bucket=bucket,
            prefix=prefix,
            dataset_id=self._release_dataset_id(),
            release_id=release_id,
        ).force_unlock()

    def force_unlock_staging(self, staging_id: str) -> None:
        """Revoke the build lock of one staging directory only."""
        if not (self._is_cloud() and self._use_release_versioning):
            raise ReleaseError(
                "force_unlock_staging is only supported for release-aware "
                "cloud readers"
            )
        staging_id = validate_release_id(staging_id)
        bucket, prefix, _ = self._zarr_storage_config()
        PublishLock(
            self._make_s3fs(),
            bucket=bucket,
            prefix=prefix,
            dataset_id=self._release_dataset_id(),
            staging_id=staging_id,
        ).force_unlock()

    @contextmanager
    def staging_publication(self, staging_id: str):
        """Route release-aware cache writers to a resumable staging build.

        The final release id is not reserved until ``seal_release()`` copies a
        verified staging tree into a fresh final directory.
        """
        if not (self._is_cloud() and self._use_release_versioning):
            raise ReleaseError(
                "staging_publication is only supported for release-aware "
                "cloud readers"
            )
        if self.read_only:
            raise PermissionError(
                "read-only dataset instances cannot start a staging build"
            )
        staging_id = validate_release_id(staging_id)
        previous = getattr(self, "_staging_id", None)
        self._staging_id = staging_id
        try:
            yield staging_id
        finally:
            self._staging_id = previous

    def reserve_release(self, release_id=None) -> Dict[str, Any]:
        """Atomically reserve a final release id before its first write.

        Cache writers reserve automatically; call this explicitly only when a
        build must fail fast on an already-used id before touching raw data.
        """
        if not (self._is_cloud() and self._use_release_versioning):
            raise ReleaseError(
                "reserve_release is only supported for release-aware cloud "
                "readers"
            )
        if self.read_only:
            raise PermissionError(
                "read-only dataset instances cannot reserve a release"
            )
        if release_id is None:
            release_id = self.release or self._active_release_id
        if release_id is None:
            raise ReleaseError("release_id is required to reserve a release")
        release_id = validate_release_id(release_id)
        if not getattr(self, "_build_token", None):
            self._build_token = uuid.uuid4().hex
        bucket, prefix, _ = self._zarr_storage_config()
        payload = reserve_release_id(
            self._make_s3fs(),
            bucket=bucket,
            prefix=prefix,
            dataset_id=self._release_dataset_id(),
            release_id=release_id,
            build_token=self._build_token,
        )
        self._reserved_release_ids.add(release_id)
        return payload

    def seal_release(self, release_id=None, *, staging_id=None) -> Dict[str, Any]:
        """Verify a complete build and write its completion marker last.

        For a final build the current instance must own the release
        reservation; a new process cannot seal an interrupted final build.
        For a staging build the verified tree is copied into a newly reserved
        final release id, verified again, and only then sealed.  Sealing never
        changes ``current.json``; use ``promote_release()`` for that.
        """
        if not (self._is_cloud() and self._use_release_versioning):
            raise ReleaseError(
                "seal_release is only supported for release-aware cloud readers"
            )
        if self.read_only:
            raise PermissionError(
                "read-only dataset instances cannot seal a release"
            )
        if release_id is None:
            release_id = self.release or self._active_release_id
        if release_id is None:
            raise ReleaseError("release_id is required for seal_release")
        release_id = validate_release_id(release_id)
        if staging_id is None:
            staging_id = getattr(self, "_staging_id", None)
        if staging_id is not None:
            staging_id = validate_release_id(staging_id)
        if staging_id is None and release_id in self._failed_seal_ids:
            # The decision may have committed even though both the PUT
            # response and its read-back failed. Check before taking a lock:
            # a committed decision has already ended the original lease.
            bucket, prefix, _ = self._zarr_storage_config()
            fs = self._make_s3fs()
            dataset_id = self._release_dataset_id()
            paths = release_paths(bucket, prefix, dataset_id, release_id)
            sealed = None
            if read_json(fs, paths["failed"]) is None:
                sealed = read_sealed_marker(
                    fs, bucket=bucket, prefix=prefix,
                    dataset_id=dataset_id, release_id=release_id,
                )
            if sealed is not None:
                return {
                    "release_id": release_id,
                    "sealed": True,
                    "already_sealed": True,
                    "manifest_sha256": sealed["manifest_sha256"],
                }
            raise ReleaseError(
                f"release {release_id} already failed to seal; publish a new "
                "release id"
            )
        if not getattr(self, "_build_token", None):
            self._build_token = uuid.uuid4().hex
        with self.publish_lock(release_id, staging_id=staging_id) as lock:
            if not lock.is_held():
                raise ReleaseLockError(
                    f"Publish lock for {lock.subject} is no longer held; "
                    "refusing to seal"
                )
            bucket, prefix, _ = self._zarr_storage_config()
            try:
                result = seal_release_store(
                    self._make_s3fs(),
                    bucket=bucket,
                    prefix=prefix,
                    dataset_id=self._release_dataset_id(),
                    release_id=release_id,
                    build_token=self._build_token,
                    staging_id=staging_id,
                    lock_generation=lock.generation,
                    lock_token=lock.token,
                )
            except BaseException:
                if staging_id is None:
                    self._failed_seal_ids.add(release_id)
                raise
            return result

    def promote_release(
        self, release_id=None, *, expected_revision: int
    ) -> Dict[str, Any]:
        """Atomically make a sealed release the dataset's current release.

        ``current.json`` is written only here, after a create-only commit
        object has been appended to the dataset commit log.  The caller must
        pass the revision it observed (normally
        ``expected_revision=ds.current_revision``) so that another
        publication advancing the pointer first yields
        ``ReleaseConflictError``.  Repeating a promote whose commit already
        succeeded is an idempotent success.
        """
        if not (self._is_cloud() and self._use_release_versioning):
            raise ReleaseError(
                "promote_release is only supported for release-aware cloud "
                "readers"
            )
        if self.read_only:
            raise PermissionError(
                "read-only dataset instances cannot promote a release"
            )
        if getattr(self, "_attributes_uri", None) is not None:
            raise ReleaseError(
                "promote_release is not available for explicitly bound "
                "component stores"
            )
        if release_id is None:
            release_id = self.release or self._active_release_id
        if release_id is None:
            release_id = self._resolve_release_id(write=False)
        if not release_id:
            raise ReleaseError("No release selected")
        release_id = validate_release_id(release_id)
        bucket, prefix, _ = self._zarr_storage_config()
        return promote_release_pointer(
            self._make_s3fs(),
            bucket=bucket,
            prefix=prefix,
            dataset_id=self._release_dataset_id(),
            release_id=release_id,
            expected_revision=expected_revision,
        )

    def verify_release(self, release_id=None) -> Dict[str, Any]:
        """Verify the selected release's Zarr tree checksums and sidecars."""
        if not (self._is_cloud() and self._use_release_versioning):
            raise ReleaseError(
                "verify_release is only supported for release-aware cloud readers"
            )
        if getattr(self, "_attributes_uri", None) is not None:
            raise ReleaseError(
                "verify_release is not available for explicitly bound "
                "component stores"
            )
        release_id = release_id or self.release or self.release_id
        if not release_id:
            raise ReleaseError("No release selected")
        release_id = validate_release_id(release_id)
        bucket, prefix, _ = self._zarr_storage_config()
        fs = self._make_s3fs()
        report = verify_release_integrity(
            fs,
            bucket=bucket,
            prefix=prefix,
            dataset_id=self._release_dataset_id(),
            release_id=release_id,
        )
        sealed = read_sealed_marker(
            fs,
            bucket=bucket,
            prefix=prefix,
            dataset_id=self._release_dataset_id(),
            release_id=release_id,
        )
        report["sealed"] = sealed is not None
        if sealed is not None:
            report["seal"] = sealed
        return report

    @property
    def release_id(self):
        """Actual release id selected by this reader, or ``None`` for legacy."""
        if getattr(self, "_attributes_uri", None) is not None:
            return None
        if not (self._is_cloud() and self._use_release_versioning):
            return self.release
        try:
            return self._resolve_release_id(write=False)
        except ReleaseError:
            return self.release

    @property
    def current_revision(self):
        """Authoritative current pointer revision, or ``None`` if unavailable."""
        if getattr(self, "_attributes_uri", None) is not None:
            return None
        if not (self._is_cloud() and self._use_release_versioning):
            return None
        bucket, prefix, _ = self._zarr_storage_config()
        _release_id, revision = read_current_state(
            self._make_s3fs(), bucket, prefix, self._release_dataset_id()
        )
        return revision

    @property
    def manifest(self):
        """Manifest of the selected cloud release, when available."""
        if getattr(self, "_attributes_uri", None) is not None:
            return None
        if not (self._is_cloud() and self._use_release_versioning):
            return None
        release_id = self.release_id
        if release_id is None:
            return None
        bucket, prefix, _ = self._zarr_storage_config()
        return read_manifest(
            self._make_s3fs(),
            bucket,
            prefix,
            self._release_dataset_id(),
            release_id,
        )

    def _read_cloud_zarr_object_ids(self, zarr_name: str):
        """Read station ids from a cloud Zarr without creating or deleting it."""
        import zarr as _zarr

        try:
            out, opts, _release_id, _kind, _use_release = self._resolve_zarr_path(
                zarr_name, write=False
            )
        except HydroDatasetError:
            raise
        except Exception as exc:
            self._raise_if_permission_denied(
                exc, "resolving cloud Zarr location for station ids"
            )
            raise
        try:
            ds = self._open_zarr_pref_consolidated(out, opts)
        except (_zarr.errors.GroupNotFoundError, FileNotFoundError):
            return None
        except HydroDatasetError:
            raise
        except Exception as exc:
            self._raise_if_permission_denied(
                exc, "reading station ids from cloud Zarr"
            )
            raise
        try:
            if "basin" not in ds.coords and "basin" not in ds.dims:
                return None
            return np.array([str(s) for s in ds["basin"].values.astype(str)])
        finally:
            ds.close()

    def _open_zarr_pref_consolidated(self, out, opts: dict) -> xr.Dataset:
        """Open a cloud zarr, preferring consolidated metadata (one GET) and
        falling back to unconsolidated for stores written before B. Both paths
        keep mask_and_scale=False so real 0/1970 values survive.
        """
        kwargs = {"storage_options": opts} if isinstance(out, str) else {}
        try:
            return xr.open_zarr(
                out, consolidated=True, mask_and_scale=False, **kwargs
            )
        except Exception as exc:
            if is_permission_error(exc) or isinstance(exc, HydroDatasetError):
                raise
            return xr.open_zarr(
                out, consolidated=False, mask_and_scale=False, **kwargs
            )

    # ── Cache loading hooks ───────────────────────────────────────────────────

    def _legacy_zarr_uri(self, zarr_name: str) -> str:
        """Return the pre-release flat Zarr URI for a component."""
        bucket, prefix, _ = self._zarr_storage_config()
        prefix = str(prefix or "").strip("/")
        prefix_root = f"{prefix}/" if prefix else ""
        return f"s3://{bucket}/{prefix_root}zarr/{zarr_name}"

    def _load_cloud_zarr_or_generate(self, zarr_name: str, kind: str):
        """Open a cloud Zarr, generating only for non-pinned legacy reads."""
        import zarr as _zarr

        try:
            out, opts, release_id, _kind, use_release = self._resolve_zarr_path(
                zarr_name, write=False
            )
        except HydroDatasetError:
            raise
        except Exception as exc:
            self._raise_if_permission_denied(
                exc, f"resolving cloud {kind} Zarr location"
            )
            raise
        try:
            staging_id = getattr(self, "_staging_id", None)
            if self._publishing_release and staging_id is not None:
                bucket, prefix, _ = self._zarr_storage_config()
                manifest = read_manifest(
                    self._make_s3fs(),
                    bucket,
                    prefix,
                    self._release_dataset_id(),
                    release_id,
                    staging_id=staging_id,
                )
                if not isinstance(manifest, dict) or not manifest.get(kind):
                    raise ReleaseNotReadyError(
                        f"{kind} Zarr is not available as a completed "
                        f"component of staging build {staging_id!r}",
                        dataset=self._release_dataset_id(),
                        store=out,
                    )
            return self._open_zarr_pref_consolidated(out, opts)
        except (_zarr.errors.GroupNotFoundError, FileNotFoundError) as err:
            # While publishing a new release, a writer may need to read the
            # other component (for example to compute p_mean from the
            # precipitation timeseries).  The new release store may not exist
            # yet, so fall back to the pre-release flat store without writing.
            if (
                self._publishing_release
                and use_release
                and getattr(self, "_staging_id", None) is None
            ):
                try:
                    return self._open_zarr_pref_consolidated(
                        self._legacy_zarr_uri(zarr_name), opts
                    )
                except (
                    _zarr.errors.GroupNotFoundError,
                    FileNotFoundError,
                ):
                    pass
            current_release_missing = (
                use_release
                and self.release is None
                and release_id != self._active_release_id
            )
            if (
                self.read_only
                or self.release is not None
                or current_release_missing
                or getattr(self, "_staging_id", None) is not None
            ):
                raise ReleaseNotReadyError(
                    f"{kind} Zarr is not available for "
                    f"{'release ' + str(release_id) if release_id else 'this dataset'}"
                    f": {out}"
                ) from err
            print(f"{kind.capitalize()} zarr not found at {out}, generating...")
            try:
                if kind == "attributes":
                    self.cache_attributes_to_zarr()
                else:
                    self.cache_timeseries_to_zarr()
            except HydroDatasetError:
                raise
            except Exception as gen_err:
                self._raise_if_permission_denied(
                    gen_err, f"generating cloud {kind} Zarr"
                )
                if isinstance(gen_err, (FileNotFoundError, OSError)):
                    error_cls = (
                        ReleaseNotReadyError if use_release else DatasetNotReadyError
                    )
                    raise error_cls(
                        f"{kind} Zarr is not ready at {out}; generation failed "
                        f"({type(gen_err).__name__}).",
                        dataset=self._release_dataset_id(),
                        store=out,
                    ) from gen_err
                raise
            out, opts, _release_id, _kind, _use_release = self._resolve_zarr_path(
                zarr_name, write=False
            )
            try:
                return self._open_zarr_pref_consolidated(out, opts)
            except (_zarr.errors.GroupNotFoundError, FileNotFoundError) as err:
                error_cls = (
                    ReleaseNotReadyError if use_release else DatasetNotReadyError
                )
                raise error_cls(
                    f"{kind} Zarr is not available after generation: {out}",
                    dataset=self._release_dataset_id(),
                    store=out,
                ) from err
            except HydroDatasetError:
                raise
            except Exception as exc:
                self._raise_if_permission_denied(
                    exc, f"opening cloud {kind} Zarr"
                )
                raise
        except HydroDatasetError:
            raise
        except Exception as exc:
            self._raise_if_permission_denied(
                exc, f"opening cloud {kind} Zarr"
            )
            raise

    def _load_attr_dataset(self) -> xr.Dataset:
        """Load the attributes dataset. Cloud → zarr on OSS; local → NC cache."""
        if self._is_cloud():
            zarr_name = self._release_zarr_name("attributes")
            return self._load_cloud_zarr_or_generate(zarr_name, "attributes")
        attr_cache_file = self.cache_dir.joinpath(self._attributes_cache_filename)
        return self._open_local_cache(
            attr_cache_file,
            kind="attributes",
            generator=self.cache_attributes_xrdataset,
            operation="reading local attribute cache",
        )

    def _load_ts_dataset(self, **kwargs):
        """Load the timeseries dataset. Cloud → zarr on OSS; local → NC cache."""
        if self._is_cloud():
            zarr_name = self._release_zarr_name("timeseries")
            return self._load_cloud_zarr_or_generate(zarr_name, "timeseries")
        ts_cache_file = self.cache_dir.joinpath(self._timeseries_cache_filename)
        return self._open_local_cache(
            ts_cache_file,
            kind="timeseries",
            generator=lambda: self.cache_timeseries_xrdataset(),
            operation="reading local timeseries cache",
        )

    def _raise_if_permission_denied(self, exc: Exception, operation: str) -> None:
        """Raise a typed permission error if ``exc`` is an ACL/S3 denial."""
        translated = as_permission_error(
            exc,
            dataset=self._release_dataset_id(),
            operation=operation,
        )
        if translated is not None:
            raise translated from exc

    def _open_local_cache(self, path, *, kind: str, generator, operation: str):
        """Open a local NC cache, classifying missing/permission failures.

        A missing cache is generated on demand.  If generation fails because
        the raw data is absent, or if the expected cache still does not exist
        afterwards, the caller gets ``DatasetNotReadyError``.  Filesystem
        permission failures get ``DatasetPermissionError``.
        """
        try:
            return xr.open_dataset(path)
        except FileNotFoundError:
            pass
        except Exception as exc:
            self._raise_if_permission_denied(exc, operation)
            if isinstance(exc, OSError):
                raise DatasetNotReadyError(
                    f"Local {kind} cache could not be opened at {path}.",
                    dataset=self._release_dataset_id(),
                    store=str(path),
                ) from exc
            raise

        try:
            generator()
        except HydroDatasetError:
            raise
        except Exception as exc:
            self._raise_if_permission_denied(exc, f"generating local {kind} cache")
            if isinstance(exc, (FileNotFoundError, OSError)):
                raise DatasetNotReadyError(
                    f"Local {kind} cache is not available at {path}; "
                    f"cache generation failed ({type(exc).__name__}).",
                    dataset=self._release_dataset_id(),
                    store=str(path),
                ) from exc
            raise

        try:
            return xr.open_dataset(path)
        except Exception as exc:
            self._raise_if_permission_denied(exc, operation)
            if isinstance(exc, (FileNotFoundError, OSError)):
                raise DatasetNotReadyError(
                    f"Local {kind} cache is not available at {path} after "
                    "cache generation.",
                    dataset=self._release_dataset_id(),
                    store=str(path),
                ) from exc
            raise

    def _select_requested_basins(
        self, ds: xr.Dataset, gage_id_lst, *, kind: str
    ) -> list:
        """Return requested station ids, raising if any are absent."""
        requested = list(dict.fromkeys(str(gid) for gid in gage_id_lst))
        available = set(str(value) for value in ds["basin"].values)
        missing = [gid for gid in requested if gid not in available]
        if missing:
            raise StationNotFoundError(
                f"Requested station(s) not found in {kind} data: {missing}",
                missing=missing,
                dataset=self._release_dataset_id(),
                kind=kind,
            )
        return requested

    def _ensure_local_batch_files(self, pattern: str, *, generator) -> list:
        """Return batch cache files, generating them on first use.

        Missing/failed generation is reported as ``DatasetNotReadyError`` and
        filesystem permission failures as ``DatasetPermissionError`` instead of
        leaking a bare ``FileNotFoundError`` from a batch reader.
        """
        import glob

        batch_files = sorted(glob.glob(pattern))
        if batch_files:
            return batch_files

        print("No batch cache files found, starting cache creation...")
        try:
            generator()
        except HydroDatasetError:
            raise
        except Exception as exc:
            self._raise_if_permission_denied(
                exc, "generating local timeseries batch cache"
            )
            if isinstance(exc, (FileNotFoundError, OSError)):
                raise DatasetNotReadyError(
                    "Timeseries batch cache could not be generated.",
                    dataset=self._release_dataset_id(),
                ) from exc
            raise

        batch_files = sorted(glob.glob(pattern))
        if not batch_files:
            raise DatasetNotReadyError(
                "Timeseries batch cache is not available after generation.",
                dataset=self._release_dataset_id(),
            )
        return batch_files

    def read_ts_xrdataset(
        self,
        gage_id_lst: list = None,
        t_range: list = None,
        var_lst: list = None,
        sources: dict = None,
        **kwargs,
    ):
        """Read time series with standardized variable and source names.

        Raises:
            StationNotFoundError: A requested basin is absent from the store.
            VariableNotFoundError: A requested variable/source is unavailable.
            DatasetPermissionError: The local cache or S3 store is not readable.
            DatasetNotReadyError: The cache/release is missing or not ready.
        """
        if (
            not hasattr(self, "_dynamic_variable_mapping")
            or not self._dynamic_variable_mapping
        ):
            raise NotImplementedError(
                "This dataset does not support the standardized variable mapping."
            )

        if var_lst is None:
            var_lst = list(self._dynamic_variable_mapping.keys())

        if t_range is None:
            t_range = self.default_t_range

        target_vars_to_fetch = []
        rename_map = {}

        for std_name in var_lst:
            if std_name not in self._dynamic_variable_mapping:
                raise VariableNotFoundError(
                    f"'{std_name}' is not a recognized standard variable for this dataset.",
                    missing=[std_name],
                    dataset=self._release_dataset_id(),
                    kind="timeseries",
                )

            mapping_info = self._dynamic_variable_mapping[std_name]

            # Determine which source(s) to use and if they were explicitly requested
            is_explicit_source = sources and std_name in sources
            sources_to_use = []
            if is_explicit_source:
                provided_sources = sources[std_name]
                if isinstance(provided_sources, list):
                    sources_to_use.extend(provided_sources)
                else:
                    sources_to_use.append(provided_sources)
            else:
                sources_to_use.append(mapping_info["default_source"])

            # A suffix is only needed if the user explicitly requested multiple sources
            needs_suffix = is_explicit_source and len(sources_to_use) > 1
            for source in sources_to_use:
                if source not in mapping_info["sources"]:
                    raise VariableNotFoundError(
                        f"Source '{source}' is not available for variable '{std_name}'.",
                        missing=[std_name],
                        dataset=self._release_dataset_id(),
                        kind="timeseries",
                    )

                actual_var_name = mapping_info["sources"][source]["specific_name"]
                target_vars_to_fetch.append(actual_var_name)
                output_name = f"{std_name}_{source}" if needs_suffix else std_name
                rename_map[actual_var_name] = output_name

        # Read data from cache using actual variable names
        try:
            ts = self._load_ts_dataset(**kwargs)
        except HydroDatasetError:
            raise
        except Exception as exc:
            self._raise_if_permission_denied(exc, "reading timeseries data")
            raise
        missing_vars = [v for v in target_vars_to_fetch if v not in ts.data_vars]
        if missing_vars:
            # To provide a better error message, map back to standard names
            missing_std_vars = [rename_map.get(v, v) for v in missing_vars]
            raise VariableNotFoundError(
                "The following variables are missing from the cache file: "
                f"{missing_std_vars}",
                missing=missing_std_vars,
                dataset=self._release_dataset_id(),
                kind="timeseries",
            )

        ds_subset = ts[target_vars_to_fetch]

        if gage_id_lst is None:
            gage_id_lst = [str(gid) for gid in ds_subset["basin"].values]
        valid_gages = self._select_requested_basins(
            ds_subset, gage_id_lst, kind="timeseries"
        )

        ds_selected = ds_subset.sel(
            basin=valid_gages, time=slice(t_range[0], t_range[1])
        )
        final_ds = ds_selected.rename(rename_map)
        return final_ds

    def get_available_dynamic_features(self) -> dict:
        """
        Returns a dictionary of available standard dynamic feature names
        and their possible sources.
        """
        if (
            not hasattr(self, "_dynamic_variable_mapping")
            or not self._dynamic_variable_mapping
        ):
            return {}

        feature_info = {}
        for std_name, mapping_info in self._dynamic_variable_mapping.items():
            feature_info[std_name] = {
                "default_source": mapping_info.get("default_source"),
                "available_sources": list(mapping_info.get("sources", {}).keys()),
            }
        return feature_info

    def get_available_static_features(self) -> list:
        """Returns a list of available standard static feature names."""
        return list(self._static_variable_definitions.keys())

    @property
    def available_static_features(self) -> list:
        """Returns a list of available static attribute names."""
        return self.get_available_static_features()

    @property
    def available_dynamic_features(self) -> dict:
        """Returns a dictionary of available dynamic feature names and their possible sources."""
        return self.get_available_dynamic_features()

    def read_area(self, gage_id_lst: list[str]) -> xr.Dataset:
        """Reads the catchment area for a list of basins.

        Args:
            gage_id_lst: A list of basin identifiers for which to retrieve the area.

        Returns:
            An xarray Dataset containing the area data for the requested basins.
        """
        data_ds = self.read_attr_xrdataset(gage_id_lst=gage_id_lst, var_lst=["area"])
        return data_ds

    def _p_mean_from_precip(self, basin_ids) -> list:
        """Per-basin mean of the precipitation timeseries (mm/day).

        For datasets whose raw attributes lack a single ``p_mean`` column, the
        local ``cache_attributes_xrdataset`` override computes it from the
        precipitation timeseries. The cloud ``cache_attributes_to_zarr`` path
        uses this helper to do the same so cloud matches the local NC cache.
        """
        basin_ids = [str(b) for b in basin_ids]
        prcp = self.read_ts_xrdataset(
            gage_id_lst=basin_ids,
            t_range=self.default_t_range,
            var_lst=["precipitation"],
        )["precipitation"]
        # scale the per-timestep mean to mm/day (no-op for daily data, x24 for
        # hourly) so p_mean is consistent regardless of timeseries resolution
        times = pd.DatetimeIndex(prcp["time"].values)
        if len(times) > 1:
            step_hours = (times[1] - times[0]).total_seconds() / 3600.0
            steps_per_day = 24.0 / step_hours if step_hours else 1.0
        else:
            steps_per_day = 1.0
        series = (prcp.mean(dim="time") * steps_per_day).to_series()
        return [float(series.get(b, float("nan"))) for b in basin_ids]

    def read_mean_prcp(self, gage_id_lst: list[str], unit: str = "mm/d") -> xr.Dataset:
        """Reads the mean daily precipitation for a list of basins, with unit conversion.

        Args:
            gage_id_lst: A list of basin identifiers.
            unit: The desired unit for the output precipitation. Defaults to "mm/d".
                Supported units: ['mm/d', 'mm/day', 'mm/h', 'mm/hour', 'mm/3h',
                'mm/3hour', 'mm/8d', 'mm/8day'].

        Returns:
            An xarray Dataset containing the mean precipitation data in the specified units.

        Raises:
            ValueError: If an unsupported unit is provided.
        """
        prcp_var_name = "p_mean"
        data_ds = self.read_attr_xrdataset(
            gage_id_lst=gage_id_lst, var_lst=[prcp_var_name]
        )
        # No conversion needed
        if unit in ["mm/d", "mm/day"]:
            return data_ds

        # Conversion needed, create a new dataset
        converted_ds = data_ds.copy()
        # After renaming, the variable in the dataset is now the standard name
        if unit in ["mm/h", "mm/hour"]:
            converted_ds[prcp_var_name] = data_ds[prcp_var_name] / 24
        elif unit in ["mm/3h", "mm/3hour"]:
            converted_ds[prcp_var_name] = data_ds[prcp_var_name] / 8
        elif unit in ["mm/8d", "mm/8day"]:
            converted_ds[prcp_var_name] = data_ds[prcp_var_name] * 8
        else:
            raise ValueError(
                "unit must be one of ['mm/d', 'mm/day', 'mm/h', 'mm/hour', 'mm/3h', 'mm/3hour', 'mm/8d', 'mm/8day']"
            )
        return converted_ds
