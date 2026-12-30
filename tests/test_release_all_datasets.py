"""Release-versioning coverage for every cloud Zarr dataset wrapper."""

from __future__ import annotations

import inspect
import json

import numpy as np
import pandas as pd
import pytest
import zarr

from hydrodataset import open_dataset
from hydrodataset.camels_us import CamelsUs
from hydrodataset.configs import release
from hydrodataset.hydro_dataset import HydroDataset


class _FakeS3:
    """Small in-memory stand-in for the s3fs methods used by release code."""

    def __init__(self):
        self.files = {}

    @staticmethod
    def _key(path):
        return str(path).removeprefix("s3://")

    def add(self, path, data):
        self.files[self._key(path)] = (
            data.encode("utf-8") if isinstance(data, str) else data
        )

    def exists(self, path):
        key = self._key(path).rstrip("/")
        return key in self.files or any(
            p.startswith(key + "/") for p in self.files
        )

    def rm(self, path, recursive=False):
        key = self._key(path).rstrip("/")
        matches = [
            p
            for p in self.files
            if p == key or (recursive and p.startswith(key + "/"))
        ]
        for p in matches:
            del self.files[p]

    def find(self, path, detail=False, **_kwargs):
        key = self._key(path).rstrip("/")
        prefix = key + "/"
        matches = sorted(
            p for p in self.files if p == key or p.startswith(prefix)
        )
        if detail:
            return {
                p: {
                    "name": p,
                    "size": len(self.files[p]),
                    "type": "file",
                }
                for p in matches
            }
        return matches

    def open(self, path, mode="rb", **_kwargs):
        import io

        key = self._key(path)
        if "r" in mode:
            if key not in self.files:
                raise FileNotFoundError(key)
            return io.BytesIO(self.files[key])

        class _Writer(io.BytesIO):
            def close(self_inner):
                self.files[key] = self_inner.getvalue()
                super().close()

        return _Writer()


@pytest.fixture
def fake_s3(monkeypatch):
    fs = _FakeS3()
    monkeypatch.setattr(
        HydroDataset,
        "_make_s3fs",
        lambda self: fs,
    )
    monkeypatch.setattr(
        "hydrodataset.configs.settings.get_s3_config",
        lambda: {
            "bucket": "bucket",
            "prefix": "",
            "endpoint_url": "https://example.invalid",
            "access_key_id": "key",
            "secret_access_key": "secret",
        },
    )

    def _put(fs_arg, bucket, key, data):
        full = f"{bucket}/{key}"
        if fs_arg.exists(full):
            return False
        fs_arg.add(full, data)
        return True

    monkeypatch.setattr(release, "_conditional_put_object", _put)
    return fs


class _AutoReleaseDataset(HydroDataset):
    """Synthetic release-aware reader exercising the generic writer hook."""

    _dataset_id = "auto_release"
    _use_release_versioning = True

    def __init__(self, uri, *, release=None, read_only=False):
        super().__init__(uri, release=release, read_only=read_only)
        self.lock_probe = lambda: False
        self.lock_observations = []

    @property
    def _attributes_cache_filename(self):
        return "auto_release_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        return "auto_release_timeseries.nc"

    @property
    def default_t_range(self):
        return ["2000-01-01", "2000-01-03"]

    def cache_attributes_to_zarr(self):
        out, opts = self._zarr_path_and_opts(
            "auto_release_attributes.zarr", write=True
        )
        self.lock_observations.append(self.lock_probe())
        root = zarr.open_group(out, mode="w", zarr_format=2)
        basin = root.create_array("basin", shape=(2,), chunks=(2,), dtype=str)
        basin[:] = ["b", "a"]
        basin.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
        area = root.create_array(
            "area_km2", shape=(2,), chunks=(2,), dtype="float64"
        )
        area[:] = [1.0, 2.0]
        area.attrs["_ARRAY_DIMENSIONS"] = ["basin"]

    def cache_timeseries_to_zarr(self):
        out, opts = self._zarr_path_and_opts(
            "auto_release_timeseries.zarr", write=True
        )
        self.lock_observations.append(self.lock_probe())
        root = zarr.open_group(out, mode="w", zarr_format=2)
        basin = root.create_array("basin", shape=(2,), chunks=(2,), dtype=str)
        basin[:] = ["b", "a"]
        basin.attrs["_ARRAY_DIMENSIONS"] = ["basin"]
        times = pd.date_range("2000-01-01", periods=3, freq="D").asi8
        time = root.create_array("time", shape=(3,), chunks=(3,), dtype="int64")
        time[:] = times
        time.attrs["_ARRAY_DIMENSIONS"] = ["time"]
        time.attrs["units"] = "nanoseconds since 1970-01-01"
        values = root.create_array(
            "q_cms_obs", shape=(2, 3), chunks=(2, 3), dtype="float64"
        )
        values[:] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        values.attrs["_ARRAY_DIMENSIONS"] = ["basin", "time"]

    def read_object_ids(self):
        raise AssertionError("raw object-id reader must not be used")


class _AutoReleaseCustomIds(_AutoReleaseDataset):
    pass


class _AutoReleaseRawIds(HydroDataset):
    _dataset_id = "auto_raw"
    _use_release_versioning = True

    @property
    def _attributes_cache_filename(self):
        return "auto_raw_attributes.nc"

    @property
    def _timeseries_cache_filename(self):
        return "auto_raw_timeseries.nc"

    @property
    def default_t_range(self):
        return ["2000-01-01", "2000-01-03"]

    def read_object_ids(self):
        return np.array(["raw"])


@pytest.fixture
def auto_release(tmp_path, monkeypatch, fake_s3):
    ds = _AutoReleaseDataset("s3://bucket/", release="rel-A")
    attr_path = tmp_path / "attrs.zarr"
    ts_path = tmp_path / "ts.zarr"

    def _resolve(zarr_name, write=False):
        if str(zarr_name).endswith("_attributes.zarr"):
            return str(attr_path), {}, "rel-A", "attributes", True
        return str(ts_path), {}, "rel-A", "timeseries", True

    monkeypatch.setattr(ds, "_resolve_zarr_path", _resolve)
    lock_path = "bucket/zarr/auto_release/locks/releases/rel-A"
    ds.lock_probe = lambda: fake_s3.exists(lock_path)
    calls = []

    def _update(
        kind,
        stations=None,
        *,
        variables=None,
        time_axis=None,
        **kwargs,
    ):
        calls.append(
            {
                "kind": kind,
                "stations": stations,
                "variables": variables,
                "time_axis": time_axis,
                "staging_id": kwargs.get("staging_id"),
            }
        )
        ds._last_release_metadata_kind = kind
        return {}

    monkeypatch.setattr(ds, "_update_release_metadata", _update)
    return ds, calls, fake_s3, lock_path


def test_generic_writer_locks_and_updates_manifest(auto_release):
    ds, calls, fake_s3, lock_path = auto_release
    ds.cache_attributes_to_zarr()
    assert ds.lock_observations == [True]
    assert ds._held_publish_lock is None
    assert fake_s3.exists(
        f"{lock_path}/00000000000000000001.released.json"
    )
    assert calls[0]["kind"] == "attributes"
    assert calls[0]["stations"] == ["b", "a"]
    assert calls[0]["variables"]["area_km2"]["dims"] == ["basin"]
    assert calls[0]["time_axis"] is None

    ds.cache_timeseries_to_zarr()
    assert ds.lock_observations == [True, True]
    assert ds._held_publish_lock is None
    assert fake_s3.exists(
        f"{lock_path}/00000000000000000002.released.json"
    )
    ts_call = calls[1]
    assert ts_call["kind"] == "timeseries"
    assert ts_call["stations"] == ["b", "a"]
    assert ts_call["variables"]["q_cms_obs"]["dims"] == ["basin", "time"]
    assert ts_call["time_axis"]["start"] == "2000-01-01T00:00:00"
    assert ts_call["time_axis"]["end"] == "2000-01-03T00:00:00"
    assert ts_call["time_axis"]["length"] == 3
    assert ts_call["time_axis"]["step"].startswith("P1D")


def test_generic_writer_read_only_guard(auto_release):
    ds, _calls, _fake_s3, _lock_path = auto_release
    ds.read_only = True
    ds._zarr_path_and_opts = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("writer touched storage")
    )
    with pytest.raises(PermissionError, match="read-only"):
        ds.cache_attributes_to_zarr()


def test_generic_read_object_ids_uses_release_store(
    auto_release, monkeypatch
):
    ds, _calls, _fake_s3, _lock_path = auto_release
    ds.read_only = True
    seen = []

    def _read(zarr_name):
        seen.append(zarr_name)
        if "attributes" in zarr_name:
            return np.array(["b", "a"])
        return np.array(["a", "b"])

    monkeypatch.setattr(ds, "_read_cloud_zarr_object_ids", _read)
    ids = ds.read_object_ids()
    assert ids.tolist() == ["a", "b"]
    assert seen == [
        "auto_release_attributes.zarr",
        "auto_release_timeseries.zarr",
    ]
    assert ds.__class__.read_object_ids.__wrapped__ is not None


def test_generic_read_object_ids_requires_complete_release(
    auto_release, monkeypatch
):
    ds, _calls, _fake_s3, _lock_path = auto_release
    ds.read_only = True

    def _read(zarr_name):
        if "attributes" in zarr_name:
            return np.array(["b", "a"])
        return None

    monkeypatch.setattr(ds, "_read_cloud_zarr_object_ids", _read)
    with pytest.raises(release.ReleaseNotReadyError):
        ds.read_object_ids()


def test_publishing_readers_use_raw_object_ids():
    ds = _AutoReleaseRawIds(
        "s3://bucket/", release="rel-A", read_only=False
    )
    ds._publishing_release = True
    assert ds.read_object_ids().tolist() == ["raw"]


def test_publishing_reads_fallback_to_legacy_store(fake_s3, monkeypatch):
    ds = _AutoReleaseDataset("s3://bucket/", release="rel-A")
    ds._publishing_release = True
    opened = []

    def _open(out, opts):
        opened.append(out)
        if "/releases/" in out:
            raise zarr.errors.GroupNotFoundError("store", "path")
        return "legacy"

    monkeypatch.setattr(ds, "_open_zarr_pref_consolidated", _open)
    result = ds._load_cloud_zarr_or_generate(
        "auto_release_timeseries.zarr", "timeseries"
    )
    assert result == "legacy"
    assert opened[0].endswith(
        "/zarr/auto_release/releases/rel-A/timeseries.zarr"
    )
    assert opened[1] == "s3://bucket/zarr/auto_release_timeseries.zarr"


def test_unreserved_final_release_cannot_be_resumed(fake_s3):
    ds = _AutoReleaseDataset("s3://bucket/", release="rel-A")
    fake_s3.add(
        "bucket/zarr/auto_release/releases/rel-A/attributes.zarr/.zgroup",
        b"{}",
    )
    with pytest.raises(release.ReleaseError, match="already exists|reserve"):
        ds._resolve_zarr_path("auto_release_attributes.zarr", write=True)

    # Staging is the supported resumable build area.
    staging = _AutoReleaseDataset("s3://bucket/", release="rel-A")
    with staging.staging_publication("build-1"):
        out, _opts, release_id, kind, use_release = staging._resolve_zarr_path(
            "auto_release_attributes.zarr", write=True
        )
    assert release_id == "rel-A"
    assert kind == "attributes"
    assert use_release is True
    assert out.endswith("/staging/build-1/attributes.zarr")


def test_optional_stations_component_is_versioned_and_verified(fake_s3):
    base = "bucket/zarr/lamah_ce/releases/rel-A"
    release.reserve_release(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="lamah_ce",
        release_id="rel-A",
        build_token="token",
    )
    fake_s3.add(f"{base}/stations.zarr/.zgroup", b"{}")
    manifest = release.update_release_metadata(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="lamah_ce",
        release_id="rel-A",
        kind="stations",
        variables={
            "NEXTDOWNID": {
                "dtype": "str",
                "dims": ["ID"],
                "units": None,
                "standard_names": [],
                "sources": [],
                "missing": {
                    "count": None,
                    "fraction": None,
                    "fill_value": None,
                },
            }
        },
        build_token="token",
    )
    assert manifest["stations"] == "stations.zarr"
    assert "stations" in manifest["checksum"]["components"]
    assert "bucket/zarr/lamah_ce/current.json" not in fake_s3.files

    for kind in ("attributes", "timeseries"):
        fake_s3.add(f"{base}/{kind}.zarr/.zgroup", b"{}")
        release.update_release_metadata(
            fake_s3,
            bucket="bucket",
            prefix="",
            dataset_id="lamah_ce",
            release_id="rel-A",
            kind=kind,
            stations=["1", "2"],
            build_token="token",
        )

    report = release.verify_release_integrity(
        fake_s3,
        bucket="bucket",
        prefix="",
        dataset_id="lamah_ce",
        release_id="rel-A",
    )
    assert report["verified"] is True
    assert set(report["components"]) == {
        "attributes",
        "timeseries",
        "stations",
    }


def test_parallel_tree_checksum_matches_sequential(fake_s3, monkeypatch):
    for index in range(12):
        fake_s3.add(
            f"bucket/zarr/parallel/releases/rel-A/attributes.zarr/part-{index}",
            f"chunk-{index}".encode(),
        )
    monkeypatch.setenv("HYDRODATASET_CHECKSUM_WORKERS", "1")
    sequential = release.collect_zarr_tree_checksum(
        fake_s3,
        "s3://bucket/zarr/parallel/releases/rel-A/attributes.zarr",
    )
    monkeypatch.setenv("HYDRODATASET_CHECKSUM_WORKERS", "8")
    parallel = release.collect_zarr_tree_checksum(
        fake_s3,
        "s3://bucket/zarr/parallel/releases/rel-A/attributes.zarr",
    )
    assert parallel == sequential
    assert len(parallel["objects"]) == 12


def test_all_cloud_zarr_wrappers_are_release_aware():
    import hydrodataset.bull as bull
    import hydrodataset.camels_aus as camels_aus
    import hydrodataset.camels_br as camels_br
    import hydrodataset.camels_ch as camels_ch
    import hydrodataset.camels_cl as camels_cl
    import hydrodataset.camels_col as camels_col
    import hydrodataset.camels_de as camels_de
    import hydrodataset.camels_dk as camels_dk
    import hydrodataset.camels_fi as camels_fi
    import hydrodataset.camels_fr as camels_fr
    import hydrodataset.camels_gb as camels_gb
    import hydrodataset.camels_ind as camels_ind
    import hydrodataset.camels_lux as camels_lux
    import hydrodataset.camels_nz as camels_nz
    import hydrodataset.camels_pe as camels_pe
    import hydrodataset.camels_se as camels_se
    import hydrodataset.camelsh as camelsh
    import hydrodataset.camelsh_kr as camelsh_kr
    import hydrodataset.caravan as caravan
    import hydrodataset.caravan_dk as caravan_dk
    import hydrodataset.estreams as estreams
    import hydrodataset.grdc_caravan as grdc_caravan
    import hydrodataset.hysets as hysets
    import hydrodataset.lamah_ce as lamah_ce
    import hydrodataset.lamah_ice as lamah_ice
    import hydrodataset.simbi as simbi

    wrappers = [
        (bull.BULL, "bull", "s3://bucket/prefix"),
        (camels_aus.CamelsAus, "camels_aus", "s3://bucket/prefix"),
        (camels_br.CamelsBr, "camels_br", "s3://bucket/prefix"),
        (camels_ch.CamelsCh, "camels_ch", "s3://bucket/prefix"),
        (camels_cl.CamelsCl, "camels_cl", "s3://bucket/prefix"),
        (camels_col.CamelsCol, "camels_col", "s3://bucket/prefix"),
        (camels_de.CamelsDe, "camels_de", "s3://bucket/prefix"),
        (camels_dk.CamelsDk, "camels_dk", "s3://bucket/prefix"),
        (camels_fi.CamelsFi, "camels_fi", "s3://bucket/prefix"),
        (camels_fr.CamelsFr, "camels_fr", "s3://bucket/prefix"),
        (camels_gb.CamelsGb, "camels_gb", "s3://bucket/prefix"),
        (camels_ind.CamelsInd, "camels_ind", "s3://bucket/prefix"),
        (camels_lux.CamelsLux, "camels_lux", "s3://bucket/prefix"),
        (camels_nz.CamelsNz, "camels_nz_d", "s3://bucket/prefix"),
        (camels_pe.CamelsPe, "camels_pe", "s3://bucket/prefix"),
        (camels_se.CamelsSe, "camels_se", "s3://bucket/prefix"),
        (CamelsUs, "camels_us", "s3://bucket/prefix"),
        (camelsh.Camelsh, "camelsh", "s3://bucket/prefix"),
        (camelsh_kr.CamelshKr, "camelsh_kr", "s3://bucket/prefix"),
        (
            caravan.Caravan,
            "caravan",
            "s3://bucket/prefix/CARAVAN/Caravan/Caravan",
        ),
        (caravan_dk.CaravanDK, "caravan_dk", "s3://bucket/prefix"),
        (estreams.Estreams, "estreams", "s3://bucket/prefix"),
        (
            grdc_caravan.GrdcCaravan,
            "grdc_caravan",
            "s3://bucket/prefix",
        ),
        (hysets.Hysets, "hysets", "s3://bucket/prefix"),
        (lamah_ce.LamahCe, "lamah_ce", "s3://bucket/prefix"),
        (lamah_ice.LamahIce, "lamah_ice", "s3://bucket/prefix"),
        (simbi.simbi, "simbi", "s3://bucket/prefix"),
    ]
    for cls, dataset_id, uri in wrappers:
        assert cls._use_release_versioning is True, cls.__name__
        assert hasattr(cls.cache_attributes_to_zarr, "__wrapped__"), cls.__name__
        assert hasattr(cls.cache_timeseries_to_zarr, "__wrapped__"), cls.__name__
        assert hasattr(cls.read_object_ids, "__wrapped__"), cls.__name__
        sig = inspect.signature(cls.__init__)
        for name in (
            "release",
            "read_only",
            "storage_options",
            "attributes_uri",
            "timeseries_uri",
        ):
            assert name in sig.parameters, (cls.__name__, name)
        ds = cls(uri, release="rel-A", read_only=True)
        assert ds.release_id == "rel-A"
        attr_path, _ = ds._zarr_path_and_opts(
            ds._release_zarr_name("attributes")
        )
        ts_path, _ = ds._zarr_path_and_opts(
            ds._release_zarr_name("timeseries")
        )
        assert attr_path == (
            f"s3://bucket/prefix/zarr/{dataset_id}/releases/rel-A/"
            "attributes.zarr"
        ), cls.__name__
        assert ts_path == (
            f"s3://bucket/prefix/zarr/{dataset_id}/releases/rel-A/"
            "timeseries.zarr"
        ), cls.__name__

    lamah = lamah_ce.LamahCe(
        "s3://bucket/prefix", release="rel-A", read_only=True
    )
    assert lamah._release_zarr_name("stations") == (
        "lamahce_stations.zarr"
    )
    stations_path, _ = lamah._zarr_path_and_opts(
        lamah._release_zarr_name("stations")
    )
    assert stations_path == (
        "s3://bucket/prefix/zarr/lamah_ce/releases/rel-A/stations.zarr"
    )
    assert hasattr(lamah.cache_stations_to_zarr, "__wrapped__")


def test_open_dataset_forwards_release_for_other_reader():
    ds = open_dataset(
        "camels_fi",
        source="cloud",
        uri="s3://bucket/prefix",
        release="rel-A",
        read_only=True,
    )
    assert isinstance(ds, HydroDataset)
    assert ds.release_id == "rel-A"


def test_camels_nz_release_roots_differ_by_timestep():
    from hydrodataset.camels_nz import CamelsNz

    daily = CamelsNz("s3://bucket/prefix", release="rel-A", read_only=True)
    hourly = CamelsNz(
        "s3://bucket/prefix", release="rel-A", read_only=True, timestep="H"
    )
    assert daily._release_dataset_id() == "camels_nz_d"
    assert hourly._release_dataset_id() == "camels_nz_h"


def test_caravan_timeseries_reader_delegates_to_release_base(
    monkeypatch,
):
    from hydrodataset.caravan import Caravan

    ds = Caravan(
        "s3://bucket/prefix/CARAVAN/Caravan/Caravan",
        release="rel-A",
        read_only=True,
    )
    assert ds._bound_bucket == "bucket"
    assert ds._bound_prefix == "prefix"
    seen = []

    def _load(zarr_name, kind):
        seen.append((zarr_name, kind))
        return "loaded"

    monkeypatch.setattr(ds, "_load_cloud_zarr_or_generate", _load)
    assert ds._load_ts_dataset() == "loaded"
    assert seen == [("caravan_timeseries.zarr", "timeseries")]

    regional = Caravan(
        "s3://bucket/prefix/CARAVAN/Caravan/Caravan",
        region="US",
        release="rel-A",
        read_only=True,
    )
    assert regional._release_dataset_id() == "caravan_us"
    attr_path, _ = regional._zarr_path_and_opts(
        regional._release_zarr_name("attributes")
    )
    assert attr_path == (
        "s3://bucket/prefix/zarr/caravan_us/releases/rel-A/attributes.zarr"
    )
