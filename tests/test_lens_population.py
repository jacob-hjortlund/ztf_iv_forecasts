import numpy as np
import pytest
from astropy import units as u
from astropy.constants import c
from scipy.integrate import quad

from ztf_iv_forecasts import lens_population as lp
from ztf_iv_forecasts.cosmology import COSMO


def test_vdf_has_the_one_over_sigma_form():
    norm = quad(lp.vdf, 0, np.inf)[0]
    mean = quad(lambda s: s * lp.vdf(s), 0, np.inf)[0] / norm
    assert norm == pytest.approx(2.099e-2, rel=1e-3)      # integrates to phi_*
    assert mean == pytest.approx(63.53, abs=0.05)         # Bernardi tabulates 63.70


def test_lens_density_and_moments():
    assert lp.n_lens() == pytest.approx(0.01081, rel=2e-3)
    assert lp.mean_sigma4() ** 0.25 == pytest.approx(129.3, abs=0.3)
    grid = np.linspace(50, 400, 20001)
    assert lp.vdf_tilted(grid) == pytest.approx(lp.vdf(grid) * grid**4)


def test_lens_redshift_is_uniform_in_volume_below_the_source():
    zs = np.full(5, 1.5)
    q = np.array([0.0, 0.125, 0.5, 0.9, 0.999999])
    zl = lp.lens_redshift_from_volume_quantile(zs, q)
    assert zl[0] == 0.0 and np.all(np.diff(zl) > 0) and np.all(zl < 1.5)
    dc = COSMO.comoving_distance(zl).value / COSMO.comoving_distance(1.5).value
    assert dc == pytest.approx(np.cbrt(q), abs=1e-4)


def test_massive_lenses_are_rounder():
    assert lp.ellipticity_scale(250.0) == pytest.approx(0.235)
    u_grid = (np.arange(20000) + 0.5) / 20000
    mean_q = {s: lp.axis_ratio_from_quantile(u_grid, np.full(20000, s)).mean() for s in (100.0, 250.0, 350.0)}
    assert mean_q[250.0] == pytest.approx(0.706, abs=0.01)
    assert mean_q[100.0] < mean_q[250.0] < mean_q[350.0]
    assert lp.axis_ratio_from_quantile(np.array([0.0, 0.999999]), np.array([100.0, 100.0])) == pytest.approx([1.0, 0.2], abs=1e-3)


def test_einstein_radius():
    zl, zs, sig = np.array([0.5]), np.array([2.0]), np.array([220.0])
    ratio = COSMO.angular_diameter_distance(zl, zs) / COSMO.angular_diameter_distance(zs)
    want = (4 * np.pi * (sig / c.to_value(u.km / u.s)) ** 2 * ratio.value) * u.rad.to(u.arcsec)
    assert lp.einstein_radius_arcsec(zl, zs, sig) == pytest.approx(want)


def test_shear_draws():
    gamma, g1, g2 = lp.shear_from_quantiles(np.array([0.0, 1 - np.exp(-0.5)]), np.array([0.3, 0.3]))
    assert gamma == pytest.approx([0.0, 0.05])
    assert np.hypot(g1, g2) == pytest.approx(gamma)
    assert g1[1] == pytest.approx(0.05 * np.cos(0.6)) and g2[1] == pytest.approx(0.05 * np.sin(0.6))


def test_mesh_follows_the_einstein_radius():
    fov, sep = lp.mesh_settings(np.array([0.1, 1.0, 2.0]))
    assert fov == pytest.approx([0.5, 5.0, 10.0])
    assert sep == pytest.approx([1e-3, 1e-2, 1e-2])


def test_sigma_from_quantile_follows_the_velocity_dispersion_function():
    u = (np.arange(200_000) + 0.5) / 200_000
    plain, tilted = lp.sigma_from_quantile(u, tilted=False), lp.sigma_from_quantile(u, tilted=True)
    for s in (plain, tilted):
        assert s.min() >= 50.0 and s.max() <= 400.0 and np.all(np.diff(s) >= 0)
    assert lp.sigma_from_quantile(np.array([0.0]), tilted=False)[0] == pytest.approx(50.0, abs=0.01)
    assert plain.mean() == pytest.approx(101.4, abs=0.2) and tilted.mean() == pytest.approx(185.0, abs=0.5)
    assert np.mean(plain < 100.0) == pytest.approx(0.586, abs=0.003)
    assert np.mean((plain >= 100.0) & (plain < 150.0)) == pytest.approx(0.280, abs=0.003)
    assert np.mean(tilted < 100.0) == pytest.approx(0.072, abs=0.003)
    assert np.mean((tilted >= 150.0) & (tilted < 200.0)) == pytest.approx(0.314, abs=0.003)
