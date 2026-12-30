"""CAMELS-FR attribute writer must ignore long-format attribute tables."""

from __future__ import annotations

import fsspec
import numpy as np
import zarr

from hydrodataset.camels_fr import CamelsFr


def test_camels_fr_attributes_skips_long_format(tmp_path, monkeypatch):
    attr_dir = tmp_path / "attrs"
    attr_dir.mkdir()
    (attr_dir / "CAMELS_FR_geology_attributes.csv").write_text(
        "sta_code_h3;geo_x\nA140202001;1\n", encoding="utf-8"
    )
    # This file has several rows per station and must not be joined as columns.
    (attr_dir / "CAMELS_FR_soil_general_attributes.csv").write_text(
        "sta_code_h3;soil_x\nA140202001;1\nA140202001;2\n",
        encoding="utf-8",
    )
    (attr_dir / "CAMELS_FR_site_general_attributes.csv").write_text(
        "sit_code_h3;area\nA1402020;10\n", encoding="utf-8"
    )
    fs = fsspec.filesystem("file", skip_instance_cache=True)
    ds = CamelsFr.__new__(CamelsFr)
    ds.data_source_dir = tmp_path
    ds.cache_dir = tmp_path
    ds._ATTR_REL = "attrs"
    ds._storage_options = None
    ds.release = None
    ds.read_only = False
    ds._attributes_uri = None
    ds._timeseries_uri = None
    ds._active_release_id = None
    ds._held_publish_lock = None
    ds._static_variable_definitions = {
        **CamelsFr._base_static_definitions,
        **CamelsFr._subclass_static_definitions,
    }
    monkeypatch.setattr(ds, "_make_s3fs", lambda: fs)
    monkeypatch.setattr(
        ds, "read_object_ids", lambda: np.array(["A140202001"])
    )
    monkeypatch.setattr(
        ds, "_p_mean_from_precip", lambda ids: [1.0 for _ in ids]
    )
    out = tmp_path / "camels_fr_v3.2_attributes.zarr"
    monkeypatch.setattr(
        ds,
        "_zarr_path_and_opts",
        lambda name, write=False: (str(out), {}),
    )

    ds.cache_attributes_to_zarr()
    root = zarr.open_group(str(out), mode="r")
    keys = list(root.array_keys())
    assert "geo_x" in keys
    assert not any(key.startswith("soil_x") for key in keys)
