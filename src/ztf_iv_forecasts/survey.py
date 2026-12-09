"""The nightly observation table: one noiseless epoch per night and filter."""

import numpy as np
from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.noise_models.base_noise_models import ConstantFluxNoiseModel
from lightcurvelynx.obstable.location_free_obstable import LocationFreeObsTable
from lightcurvelynx.survey_info import SurveyInfo

from ztf_iv_forecasts.conditions import FILTERS

MJD_START = 60000.0
N_NIGHTS = 1300
# The time of each filter's epoch within a night, in days.
NIGHT_FRACTION = {"g": 0.30, "r": 0.32, "i": 0.34}

# Range of supernova reference times: one year.
T0_MIN = 60200.0
T0_MAX = 60565.0

# Rest-frame days around t0 that are simulated.
_CORE_COLLAPSE_WINDOW = (-55.0, 220.0)
REST_WINDOW = {
    "Ia": (-25.0, 110.0),
    **{cls: _CORE_COLLAPSE_WINDOW for cls in ("II", "IIb", "IIn", "Ib", "Ic", "Ic-BL")},
}


def nightly_survey(n_nights: int = N_NIGHTS) -> SurveyInfo:
    """Build a survey observing every night in each filter, with no noise."""
    nights = np.arange(n_nights)
    times = np.concatenate([MJD_START + nights + NIGHT_FRACTION[f] for f in FILTERS])
    filters = np.repeat(FILTERS, n_nights)
    table = LocationFreeObsTable({"time": times, "filter": filters})
    return SurveyInfo(
        table,
        passbands=PassbandGroup.from_preset("ZTF"),
        noise_model=ConstantFluxNoiseModel(0.0),
    )
