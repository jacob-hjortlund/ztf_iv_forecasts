import numpy as np
import pytest

from ztf_iv_forecasts import noise


def test_magnitudes():
    assert noise.flux_to_mag(noise.mag_to_flux(np.array([15.0, 20.0, 31.4]))) == pytest.approx([15.0, 20.0, 31.4])
    assert noise.mag_to_flux(31.4) == pytest.approx(1.0)
    assert np.all(np.isinf(noise.flux_to_mag(np.array([0.0, -5.0, np.nan]))))


def test_single_exposure_noise_constants():
    assert noise.SKY_SIGMA == pytest.approx([3228.7, 3990.5, 4498.1], rel=1e-4)
    assert noise.FLUX_PER_ELECTRON == pytest.approx([19.391, 19.935, 30.733], rel=1e-4)


def test_a_source_at_the_depth_is_just_under_five_sigma_once_shot_noise_is_added():
    at_depth = noise.mag_to_flux(np.array([20.88, 20.65, 20.52]))
    assert at_depth / noise.SKY_SIGMA == pytest.approx(5.0)
    assert at_depth / noise.noise_sigma(at_depth, (1, 1, 1)) == pytest.approx([4.927, 4.939, 4.917], abs=2e-3)


def test_exposures_and_bad_fluxes():
    flux = np.array([[1000.0, 1000.0, 1000.0], [-50.0, 0.0, np.nan]])
    one, four = noise.noise_sigma(flux, (1, 1, 1)), noise.noise_sigma(flux, (4, 4, 4))
    assert four[0] == pytest.approx(one[0] / 2.0)
    assert one[1, :2] == pytest.approx(noise.SKY_SIGMA[:2]) and np.isnan(one[1, 2])
    assert noise.noise_sigma(flux, (1, 2, 4))[0] == pytest.approx(one[0] / np.sqrt([1, 2, 4]))
    assert noise.noise_sigma(flux, (1.15, 1.15, 1.15))[0] == pytest.approx(one[0] / np.sqrt(1.15))
