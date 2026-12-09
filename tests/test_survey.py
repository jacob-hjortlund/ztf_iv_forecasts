import numpy as np

from ztf_iv_forecasts import survey


def test_the_table_has_one_epoch_per_night_and_filter():
    info = survey.nightly_survey(10)
    table = info.obstable
    assert len(table) == 30
    for f in "gri":
        times = np.sort(table["time"][table["filter"] == f].to_numpy())
        assert np.allclose(times, 60000.0 + np.arange(10) + survey.NIGHT_FRACTION[f])
    assert sorted(info.passbands.filters) == ["g", "i", "r"]


def test_every_light_curve_fits_inside_the_table():
    last = survey.MJD_START + survey.N_NIGHTS - 1
    for before, after in survey.REST_WINDOW.values():
        assert survey.T0_MIN + 3.0 * before >= survey.MJD_START
        assert survey.T0_MAX + 3.0 * after <= last
    assert survey.T0_MAX - survey.T0_MIN == 365.0
    assert set(survey.REST_WINDOW) == {"Ia", "II", "IIb", "IIn", "Ib", "Ic", "Ic-BL"}
