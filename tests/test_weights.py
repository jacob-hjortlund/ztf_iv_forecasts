import numpy as np
import pytest
from astropy import units as u
from astropy.constants import c
from scipy.integrate import quad

from ztf_iv_forecasts import lens_population as lp
from ztf_iv_forecasts import weights as w
from ztf_iv_forecasts.cosmology import COSMO, H70_SCALE, dvc_dz_per_sr


def _sis_optical_depth(z):
    # 16 pi^3 n <sigma^4> / c^4 * D_c^3 / 30, flat universe, constant comoving density
    dc = COSMO.comoving_distance(z).value
    return 16 * np.pi**3 * lp.n_lens() * H70_SCALE * lp.mean_sigma4() / c.to_value(u.km / u.s) ** 4 * dc**3 / 30


def _draw(n, tilted, rng):
    grid = np.linspace(lp.SIGMA_MIN, lp.SIGMA_MAX, 20001)
    pdf = lp.vdf_tilted(grid) if tilted else lp.vdf(grid)
    cdf = np.cumsum(pdf) / pdf.sum()
    return np.interp(rng.uniform(size=n), cdf, grid)


@pytest.mark.parametrize("tilted", [False, True])
def test_weights_reproduce_the_sis_optical_depth(tilted):
    rng = np.random.default_rng(0)
    n, zs = 400_000, 1.0
    sigma = _draw(n, tilted, rng)
    zl = lp.lens_redshift_from_volume_quantile(np.full(n, zs), rng.uniform(size=n))
    area = np.pi * lp.einstein_radius_arcsec(zl, np.full(n, zs), sigma) ** 2
    wt = w.rate_weight("Ia", np.full(n, zs), sigma, area, z_min=0.0, z_max=1.0, tilted=tilted)
    source_factor = w.sn_rate("Ia", zs) * 1e-9 * H70_SCALE / (1 + zs) * dvc_dz_per_sr(zs)
    assert wt.mean() / source_factor == pytest.approx(_sis_optical_depth(zs), rel=0.03 if not tilted else 0.01)
    assert _sis_optical_depth(1.0) == pytest.approx(2.2e-4, rel=0.1)


def test_weights_integrate_to_the_all_sky_lensed_rate():
    rng = np.random.default_rng(1)
    n = 400_000
    zs = rng.uniform(0.01, 2.0, n)
    sigma = _draw(n, True, rng)
    zl = lp.lens_redshift_from_volume_quantile(zs, rng.uniform(size=n))
    area = np.pi * lp.einstein_radius_arcsec(zl, zs, sigma) ** 2
    wt = w.rate_weight("Ia", zs, sigma, area, z_min=0.01, z_max=2.0, tilted=True)
    want = quad(lambda z: float(w.sn_rate("Ia", z)) * 1e-9 * H70_SCALE / (1 + z)
                * float(dvc_dz_per_sr(z)) * _sis_optical_depth(z), 0.01, 2.0)[0]
    assert wt.mean() == pytest.approx(want, rel=0.02)


def test_failed_systems_and_unknown_classes():
    wt = w.rate_weight("II", np.array([0.5, 0.5]), np.array([200.0, 200.0]), np.array([np.nan, 1.0]),
                       z_min=0.01, z_max=2.0, tilted=True)
    assert wt[0] == 0.0 and wt[1] > 0.0
    with pytest.raises(ValueError):
        w.sn_rate("Ibn", 0.5)
    assert w.SR_PER_1000_DEG2 == pytest.approx(0.30462, rel=1e-4)
