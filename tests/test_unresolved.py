import numpy as np
import pandas as pd
import pytest

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.models.basic_models import LinearTimeModel
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.obstable.location_free_obstable import LocationFreeObsTable
from lightcurvelynx.simulate import simulate_lightcurves
from lightcurvelynx.survey_info import SurveyInfo
from ztf_iv_forecasts.unresolved import UnresolvedStrongLensModel

T0 = 100.0
TIMES = np.array([95.0, 100.0, 104.0, 112.5, 120.0, 140.0])
WAVES = np.array([4000.0, 6000.0, 8000.0])


def _source():
    # flux = 10 + 2 * max(0, t - t0), flat in wavelength
    return LinearTimeModel(linear_base=10.0, linear_scale=2.0, t0=T0, ra=10.0, dec=-30.0, redshift=0.0,
                           node_label="source")


def _lensed(mu, dt, n):
    return UnresolvedStrongLensModel(_source(), macro_magnifications=mu, time_delays=dt, num_images=n,
                                     node_label="lensed")


def _source_flux(t):
    return 10.0 + 2.0 * np.maximum(0.0, t - T0)


def _sed(model):
    state = model.sample_parameters(num_samples=1)
    return model.evaluate_sed(TIMES, WAVES, state)


def test_one_unit_image_is_the_source():
    sed = _sed(_lensed([1.0, np.nan], [0.0, np.nan], 1))
    assert sed.shape == (len(TIMES), len(WAVES))
    assert sed[:, 0] == pytest.approx(_source_flux(TIMES))


def test_images_are_scaled_shifted_and_summed():
    sed = _sed(_lensed([2.0, 0.5, 0.0], [0.0, 12.5, np.nan], 2))
    want = 2.0 * _source_flux(TIMES) + 0.5 * _source_flux(TIMES - 12.5)
    assert sed[:, 1] == pytest.approx(want)


def test_padding_beyond_num_images_is_ignored():
    sed = _sed(_lensed([2.0, 99.0, 99.0], [0.0, 3.0, 7.0], 1))
    assert sed[:, 0] == pytest.approx(2.0 * _source_flux(TIMES))


def test_a_system_without_images_has_no_flux():
    sed = _sed(_lensed([0.0, 0.0], [np.nan, np.nan], 0))
    assert np.all(sed == 0.0)


@pytest.mark.slow
def test_simulation_gives_one_row_per_system():
    nights = np.arange(90.0, 150.0)
    table = pd.DataFrame({"time": np.concatenate([nights, nights + 0.02]),
                          "filter": np.repeat(["g", "r"], len(nights))})
    passbands = PassbandGroup.from_preset("ZTF")
    survey = SurveyInfo(LocationFreeObsTable(table), passbands=passbands,
                        noise_model=ConstantFluxNoiseModel(0.0))
    res = simulate_lightcurves(_lensed([2.0, 0.5], [0.0, 12.5], 2), 3, survey,
                               rng=np.random.default_rng(0), progress_bar=False)
    assert len(res) == 3
    # Expected values go through the passbands: their response to a flat spectrum is not exactly 1 here.
    source = _source()
    state = source.sample_parameters(num_samples=1)
    for i in range(len(res)):
        lc = res.iloc[i]["lightcurve"]
        t = np.asarray(lc["mjd"], dtype=float)
        filters = np.asarray(lc["filter"])
        want = (2.0 * source.evaluate_bandfluxes(passbands, t, filters, state)
                + 0.5 * source.evaluate_bandfluxes(passbands, t - 12.5, filters, state))
        want = np.ravel(want)
        assert np.asarray(lc["flux_perfect"], dtype=float) == pytest.approx(want, rel=1e-6)
