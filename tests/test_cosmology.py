import numpy as np
import pytest
from astropy.cosmology import default_cosmology

from ztf_iv_forecasts import conditions
from ztf_iv_forecasts.cosmology import COSMO, H70_SCALE, caustics_cosmology, distmod, dvc_dz_per_sr, vc_per_sr


def test_cosmology_is_the_astropy_default_made_flat():
    ref = default_cosmology.get()
    assert COSMO.H0 == ref.H0 and COSMO.Om0 == ref.Om0 and COSMO.Ok0 == 0.0


def test_h70_scale():
    assert H70_SCALE == pytest.approx((COSMO.h / 0.7) ** 3)
    assert 0.89 < H70_SCALE < 0.92


def test_volume_helpers_match_astropy():
    z = np.array([0.5, 1.0, 2.0])
    assert vc_per_sr(z) * 4 * np.pi == pytest.approx(COSMO.comoving_volume(z).value)
    assert dvc_dz_per_sr(z) == pytest.approx(COSMO.differential_comoving_volume(z).value)
    assert distmod(z) == pytest.approx(COSMO.distmod(z).value)


def test_caustics_cosmology_uses_the_same_parameters():
    cosmo = caustics_cosmology()
    assert float(cosmo.h0.value) == pytest.approx(COSMO.h)
    assert float(cosmo.Om0.value) == pytest.approx(COSMO.Om0)


def test_fixed_conditions():
    assert conditions.DEPTH_5SIGMA == {"g": 20.88, "r": 20.65, "i": 20.52}
    assert conditions.ZERO_POINT == {"g": 26.20, "r": 26.17, "i": 25.70}
    assert conditions.GAIN == 6.2 and conditions.MAX_EXPOSURES == 4
