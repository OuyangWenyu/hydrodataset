"""Regression tests for unit metadata checked against source documentation."""

from hydrodataset import StandardVariable as SV
from hydrodataset.bull import BULL
from hydrodataset.camels_de import CamelsDe
from hydrodataset.camels_dk import CamelsDk
from hydrodataset.camels_fi import CamelsFi
from hydrodataset.camels_fr import CamelsFr
from hydrodataset.camels_se import CamelsSe
from hydrodataset.camels_us import CamelsUs
from hydrodataset.camelsh import Camelsh
from hydrodataset.caravan_dk import CaravanDK
from hydrodataset.estreams import Estreams
from hydrodataset.grdc_caravan import GrdcCaravan
from hydrodataset.hysets import Hysets
from hydrodataset.lamah_ce import LamahCe


def _source(cls, std_var, source=None):
    mapping = cls._dynamic_variable_mapping[std_var]
    source = source or mapping["default_source"]
    return mapping["sources"][source]


def test_bull_and_caravan_dk_streamflow_is_mm_per_day():
    for cls in (BULL, CaravanDK):
        src = _source(cls, SV.STREAMFLOW)
        assert src == {"specific_name": "streamflow", "unit": "mm/day"}


def test_caravan_pressure_and_swe_units():
    for cls in (BULL, CaravanDK, GrdcCaravan):
        for std_var in (
            SV.SURFACE_PRESSURE,
            SV.SURFACE_PRESSURE_MIN,
            SV.SURFACE_PRESSURE_MAX,
        ):
            assert _source(cls, std_var)["unit"] == "kPa"
    for std_var in (
        SV.SNOW_WATER_EQUIVALENT,
        SV.SNOW_WATER_EQUIVALENT_MIN,
        SV.SNOW_WATER_EQUIVALENT_MAX,
    ):
        assert _source(GrdcCaravan, std_var)["unit"] == "mm"


def test_camels_us_vapor_pressure_is_hpa_and_swe_is_mm():
    assert _source(CamelsUs, SV.VAPOR_PRESSURE) == {
        "specific_name": "vp_hpa",
        "unit": "hPa",
    }
    assert _source(CamelsUs, SV.SNOW_WATER_EQUIVALENT)["unit"] == "mm"


def test_hysets_pressure_is_converted_to_hpa():
    assert _source(Hysets, SV.SURFACE_PRESSURE) == {
        "specific_name": "airpres_hpa",
        "unit": "hPa",
    }
    assert Hysets._DYN_FACTORS["surface_pressure"] == 0.01


def test_camels_fr_streamflow_is_cms():
    assert _source(CamelsFr, SV.STREAMFLOW) == {
        "specific_name": "q_cms_obs",
        "unit": "m^3/s",
    }


def test_camels_fi_snow_depth_is_m():
    assert _source(CamelsFi, SV.SNOW_DEPTH) == {
        "specific_name": "snowdepth_m",
        "unit": "m",
    }


def test_camelsh_pet_is_mm_per_hour():
    assert _source(Camelsh, SV.POTENTIAL_EVAPOTRANSPIRATION) == {
        "specific_name": "pet_mm",
        "unit": "mm/h",
    }


def test_camels_de_water_level_is_cm():
    assert _source(CamelsDe, SV.WATER_LEVEL) == {
        "specific_name": "water_level_obs",
        "unit": "cm",
    }


def test_camels_se_temperature_name_and_unit():
    assert _source(CamelsSe, SV.TEMPERATURE_MEAN) == {
        "specific_name": "airtemp_c_mean",
        "unit": "°C",
    }


def test_lamahce_pressure_is_hpa_and_streamflow_is_cms():
    assert _source(LamahCe, SV.SURFACE_PRESSURE)["unit"] == "hPa"
    assert _source(LamahCe, SV.STREAMFLOW)["unit"] == "m^3/s"


def test_estreams_pressure_uses_sp_mean_hpa():
    assert _source(Estreams, SV.SURFACE_PRESSURE) == {
        "specific_name": "sp_mean",
        "unit": "hPa",
    }


def test_camels_dk_area_and_coordinate_definitions():
    defs = CamelsDk._subclass_static_definitions
    assert defs["area"] == {"specific_name": "area_km2", "unit": "km^2"}
    assert defs["gauge_lat"]["unit"] == "degree"
    assert defs["gauge_lon"]["unit"] == "degree"
    # Stored raw attributes are converted in CamelsDk.cache_attributes_*;
    # the public names must advertise the converted units.
    assert (
        CamelsDk._attributes_cache_filename.fget(None)
        == "camels_dk_v2_attributes.nc"
    )
