import warnings

import numpy as np
import pandas as pd
import pytest

from ztf_iv_forecasts import conditions, pilot_report, reduce
from ztf_iv_forecasts.cosmology import distmod
from ztf_iv_forecasts.identify import Cuts
from ztf_iv_forecasts.magnification_bound import (
    MU_CAP,
    MU_FLOOR,
    MU_MARGIN_MAG,
    bound_settings,
    bounded_mu_min,
    magnitude_limits,
    needed_magnification,
)

DEEPEST = conditions.DEEPEST_DEPTH
FAR, NEAR = 0.6, 0.2            # a far lens, where the depth limits, and a near one, where the cut limits
MARGIN = 10 ** (0.4 * 1.5)      # the magnification factor of a 1.5 mag margin, about 3.98, which the cases name


def _unlensed(needs, limits):
    """Unlensed peak magnitudes in g, r, i that need the magnifications ``needs`` to reach ``limits``
    (``None`` for a filter without flux)."""
    return np.array([np.inf if mu is None else lim + 2.5 * np.log10(mu) for mu, lim in zip(needs, limits)])


def test_the_constants():
    assert (MU_CAP, MU_MARGIN_MAG, MU_FLOOR) == (30.0, 0.5, 3.0) and MU_MARGIN_MAG == conditions.MIN_MARGIN_MAG
    assert conditions.M_CUT == -20.5
    assert DEEPEST == pytest.approx({f: conditions.DEPTH_5SIGMA[f] + 1.25 * np.log10(4) for f in "gri"})
    assert bound_settings() == {"mu_cap": 30.0, "mu_margin_mag": 0.5, "mu_floor": 3.0, "m_cut": -20.5,
                                "deepest_depth": DEEPEST}


def test_one_definition_of_the_limits_is_shared_by_the_simulation_and_the_summary():
    assert pilot_report.M_CUT is conditions.M_CUT and Cuts().m_cut == conditions.M_CUT
    np.testing.assert_array_equal(pilot_report._DEEPEST_DEPTH, [DEEPEST[f] for f in "gri"])
    np.testing.assert_array_equal(reduce._DEEPEST_DEPTH, [DEEPEST[f] for f in "gri"])
    # The summary's needed magnification of a simulated system is the bound's, from its unlensed peaks.
    frame = pd.DataFrame({"num_images": [2, 3], "mu_total": [4.0, 12.5], "z_lens": [FAR, NEAR],
                          "peak_mag_g": [22.0, np.inf], "peak_mag_r": [21.5, 20.0], "peak_mag_i": [np.inf, 19.0]})
    peaks = frame[["peak_mag_g", "peak_mag_r", "peak_mag_i"]].to_numpy() + 2.5 * np.log10(frame[["mu_total"]].to_numpy())
    np.testing.assert_allclose(pilot_report._needed_magnification(frame),
                               needed_magnification(peaks, frame["z_lens"].to_numpy()), rtol=1e-12)


def test_the_limit_is_the_depth_for_a_far_lens_and_the_cut_for_a_near_one():
    assert conditions.M_CUT + distmod(FAR) > max(DEEPEST.values())
    assert conditions.M_CUT + distmod(NEAR) < min(DEEPEST.values())
    np.testing.assert_allclose(magnitude_limits(FAR), [DEEPEST[f] for f in "gri"])
    np.testing.assert_allclose(magnitude_limits(NEAR), np.full(3, conditions.M_CUT + distmod(NEAR)))
    assert magnitude_limits(np.array([FAR, NEAR])).shape == (2, 3)


def test_the_needed_magnification_is_the_smallest_over_the_filters():
    far, near = magnitude_limits(FAR), magnitude_limits(NEAR)
    assert needed_magnification(_unlensed([50.0, None, None], far), FAR) == pytest.approx(50.0)     # depth-limited
    assert needed_magnification(_unlensed([None, None, 80.0], near), NEAR) == pytest.approx(80.0)   # cut-limited
    assert needed_magnification(_unlensed([200.0, 40.0, 90.0], far), FAR) == pytest.approx(40.0)
    assert needed_magnification(_unlensed([0.5, None, None], far), FAR) == pytest.approx(0.5)       # bright unlensed
    both = needed_magnification(np.array([_unlensed([50.0, None, None], far), _unlensed([None, 7.0, None], near)]),
                                np.array([FAR, NEAR]))
    assert both == pytest.approx([50.0, 7.0])


def test_a_peak_without_flux_needs_an_infinite_magnification():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert needed_magnification(np.full(3, np.inf), FAR) == np.inf
        assert needed_magnification(np.array([np.nan, np.inf, np.nan]), FAR) == np.inf
        assert np.isnan(bounded_mu_min(needed_magnification(np.full(3, np.inf), FAR)))   # whatever the margin


def test_the_minimum_is_the_needed_magnification_less_the_margin_below_the_cap():
    m = {"mu_margin_mag": 1.5}                                                     # MARGIN's 1.5 mag
    assert bounded_mu_min(100.0, **m) == pytest.approx(100.0 / MARGIN)            # the margin
    assert bounded_mu_min(MU_CAP * MARGIN * 0.999, **m) == pytest.approx(MU_CAP * 0.999)
    assert bounded_mu_min(1000.0, **m) == MU_CAP and bounded_mu_min(1e9, **m) == MU_CAP    # the cap
    assert bounded_mu_min(MU_FLOOR * MARGIN, **m) == pytest.approx(MU_FLOOR)       # at the floor: bounded
    assert np.isnan(bounded_mu_min(MU_FLOOR * MARGIN * 0.999, **m))                # below it: caustic mode
    assert np.isnan(bounded_mu_min(0.5, **m))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for value in (np.inf, np.nan, -np.inf):                                   # not finite: caustic mode
            assert np.isnan(bounded_mu_min(value, **m))
        many = bounded_mu_min(np.array([100.0, 1000.0, 5.0, np.inf, np.nan]), **m)
    np.testing.assert_allclose(many, [100.0 / MARGIN, MU_CAP, np.nan, np.nan, np.nan])
    assert np.ndim(bounded_mu_min(100.0, **m)) == 0
    assert bounded_mu_min(10.0) == pytest.approx(10.0 / 10 ** (0.4 * 0.5))      # the default margin, 0.5 mag


def test_the_bound_of_a_system_from_its_unlensed_peaks_and_lens_redshift():
    from ztf_iv_forecasts.magnification_bound import system_bound

    far = magnitude_limits(FAR)
    g, r, i = _unlensed([40.0, 90.0, None], far)
    mu_need, mu_min, estimate = system_bound(g, r, i, FAR, mu_margin_mag=1.5)
    assert mu_need == pytest.approx(40.0) and mu_min == pytest.approx(40.0 / MARGIN) and estimate
    many = system_bound(np.array([g, 15.0]), np.array([r, 15.0]), np.array([i, 15.0]), np.array([FAR, FAR]),
                        mu_margin_mag=1.5)
    assert many[0][1] < 1.0 and np.isnan(many[1][1])                 # a bright supernova: caustic mode
    assert many[2].tolist() == [True, False]


# The margin as a run option.


def test_the_margin_changes_the_minimum_as_the_formula_says():
    factor = 10 ** (0.4 * 0.75)                                               # about 1.995
    assert bounded_mu_min(40.0, mu_margin_mag=0.75) == pytest.approx(40.0 / factor)
    assert bounded_mu_min(1000.0, mu_margin_mag=0.75) == MU_CAP                # the cap is unchanged
    assert bounded_mu_min(MU_FLOOR * factor, mu_margin_mag=0.75) == pytest.approx(MU_FLOOR)
    assert np.isnan(bounded_mu_min(MU_FLOOR * factor * 0.999, mu_margin_mag=0.75))   # the floor is unchanged
    assert not np.isnan(bounded_mu_min(10.0, mu_margin_mag=0.75)) and np.isnan(bounded_mu_min(10.0, mu_margin_mag=1.5))
    from ztf_iv_forecasts.magnification_bound import system_bound

    g, r, i = _unlensed([40.0, None, None], magnitude_limits(FAR))
    assert system_bound(g, r, i, FAR, mu_margin_mag=0.75)[1] == pytest.approx(40.0 / factor)
    assert bound_settings(mu_margin_mag=0.75)["mu_margin_mag"] == 0.75
    assert bound_settings() == bound_settings(mu_margin_mag=MU_MARGIN_MAG)
    assert bounded_mu_min(40.0, mu_margin_mag=conditions.MIN_MARGIN_MAG) == pytest.approx(40.0 / 10 ** 0.2)


@pytest.mark.parametrize("margin", [0.49, 0.0, -1.0, np.nan, np.inf])
def test_a_margin_below_the_minimum_or_not_finite_is_refused(margin):
    from ztf_iv_forecasts.magnification_bound import system_bound

    for call in (lambda: bounded_mu_min(100.0, mu_margin_mag=margin),
                 lambda: system_bound(20.0, 20.0, 20.0, FAR, mu_margin_mag=margin),
                 lambda: bound_settings(mu_margin_mag=margin)):
        with pytest.raises(ValueError, match="mu_margin_mag"):
            call()


def test_the_smallest_margin_is_one_definition_with_the_reports():
    from ztf_iv_forecasts import report

    assert conditions.MIN_MARGIN_MAG == 0.5 and report.MIN_FAINT_MARGIN_MAG is conditions.MIN_MARGIN_MAG
