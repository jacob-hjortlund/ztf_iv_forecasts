import pickle
import re
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from ztf_iv_forecasts import sky
from ztf_iv_forecasts.sky import LazySFDQuery, SkyPositionSampler, check_dustmaps, dustmaps_dir, milky_way_dust


def _draw(n, seed=0):
    state = SkyPositionSampler(node_label="sky").sample_parameters(num_samples=n, rng_info=np.random.default_rng(seed))
    return state["sky"]["ra"], state["sky"]["dec"]


def test_positions_avoid_the_plane_and_the_far_south():
    ra, dec = _draw(50_000)
    b = SkyCoord(ra * u.deg, dec * u.deg).galactic.b.deg
    assert dec.min() >= -31.0 and np.abs(b).min() >= 7.0
    assert ra.min() >= 0.0 and ra.max() < 360.0


def test_positions_are_uniform_over_the_allowed_sky():
    ra, dec = _draw(200_000)
    rng = np.random.default_rng(1)
    ref_ra = rng.uniform(0, 360, 2_000_000)
    ref_dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 2_000_000)))
    ok = (ref_dec >= -31.0) & (np.abs(SkyCoord(ref_ra * u.deg, ref_dec * u.deg).galactic.b.deg) >= 7.0)
    for lo in (-31.0, 0.0, 30.0, 60.0):
        assert np.mean(dec > lo) == pytest.approx(np.mean(ref_dec[ok] > lo), abs=0.005)
    assert np.mean(ra < 180.0) == pytest.approx(np.mean(ref_ra[ok] < 180.0), abs=0.005)


def test_a_single_draw_is_scalar():
    ra, dec = _draw(1)
    assert np.ndim(ra) == 0 and np.ndim(dec) == 0


def test_dust_is_recalibrated_sfd_applied_in_the_observer_frame():
    from dustmaps.sfd import SFDQuery

    node, effect = milky_way_dust(ra=150.0, dec=20.0)
    assert effect.rest_frame is False
    ebv = node.sample_parameters(num_samples=1)["mw_ebv"]["ebv"]
    position = SkyCoord(150.0 * u.deg, 20.0 * u.deg)
    assert ebv == pytest.approx(0.86 * float(LazySFDQuery().query(position)))
    assert ebv == pytest.approx(0.86 * float(SFDQuery(map_dir=str(dustmaps_dir() / "sfd")).query(position)))


class _StandInMap:
    """A dust map that gives E(B-V) = 0.1 everywhere, in place of the SFD maps."""

    def query(self, coords):
        return np.full(np.shape(coords.ra.deg), 0.1)[()]


def test_the_reddening_is_the_map_value_times_the_schlafly_finkbeiner_factor(monkeypatch):
    assert sky.SFD_RECALIBRATION == 0.86
    monkeypatch.setattr(sky, "LazySFDQuery", _StandInMap)
    node, _ = milky_way_dust(ra=150.0, dec=20.0)
    assert node.sample_parameters(num_samples=1)["mw_ebv"]["ebv"] == pytest.approx(0.086, rel=1e-12)
    sky_node = SkyPositionSampler(node_label="sky")
    linked, _ = milky_way_dust(ra=sky_node.ra, dec=sky_node.dec)
    ebv = linked.sample_parameters(num_samples=3, rng_info=np.random.default_rng(0))["mw_ebv"]["ebv"]
    np.testing.assert_allclose(ebv, 0.086, rtol=1e-12)


def test_the_recalibrated_dust_node_survives_pickling_to_a_worker(monkeypatch):
    import cloudpickle

    monkeypatch.setattr(sky, "LazySFDQuery", _StandInMap)
    node, _ = milky_way_dust(ra=150.0, dec=20.0)
    for module in (pickle, cloudpickle):          # the executor pickles the model with the standard pickle
        clone = pickle.loads(module.dumps(node))
        assert clone.sample_parameters(num_samples=1)["mw_ebv"]["ebv"] == pytest.approx(0.086, rel=1e-12)


def test_the_lazy_query_pickles_small():
    query = LazySFDQuery()
    query.query(SkyCoord(150.0 * u.deg, 20.0 * u.deg))
    assert len(pickle.dumps(query)) < 10_000


def test_querying_dust_does_not_write_the_dustmaps_configuration(monkeypatch):
    import dustmaps.config

    def forbid(*args, **kwargs):
        raise AssertionError("LazySFDQuery must not write the dustmaps configuration")

    monkeypatch.setattr(dustmaps.config.Configuration, "save", forbid)
    query = pickle.loads(pickle.dumps(LazySFDQuery()))
    ebv = float(query.query(SkyCoord(150.0 * u.deg, 20.0 * u.deg)))
    assert 0.0 < ebv < 1.0


def test_the_dust_maps_check_names_the_directory_and_the_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("ZTF_IV_DUSTMAPS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError) as err:
        check_dustmaps()
    assert str(tmp_path / "sfd") in str(err.value) and "ZTF_IV_DUSTMAPS_DIR" in str(err.value)
    (tmp_path / "sfd").mkdir()
    (tmp_path / "sfd" / "SFD_dust_4096_ngp.fits").write_text("x")
    with pytest.raises(FileNotFoundError, match="SFD_dust_4096_sgp.fits"):
        check_dustmaps()
    (tmp_path / "sfd" / "SFD_dust_4096_sgp.fits").write_text("x")
    check_dustmaps()


def test_an_empty_dustmaps_variable_means_the_default_directory(monkeypatch, tmp_path):
    # A stand-in default, so the test does not need the workstation's directory.
    monkeypatch.setattr(sky, "_DEFAULT_DUSTMAPS_DIR", str(tmp_path))
    monkeypatch.delenv("ZTF_IV_DUSTMAPS_DIR", raising=False)
    default = dustmaps_dir()
    monkeypatch.setenv("ZTF_IV_DUSTMAPS_DIR", "")
    assert dustmaps_dir() == default == tmp_path and default != Path(".")
    with pytest.raises(FileNotFoundError, match=re.escape(str(tmp_path / "sfd"))):
        check_dustmaps()                                              # checked in the default directory
    (tmp_path / "sfd").mkdir()
    for name in ("SFD_dust_4096_ngp.fits", "SFD_dust_4096_sgp.fits"):
        (tmp_path / "sfd" / name).write_text("x")
    check_dustmaps()
