"""Magnitude and flux conversion and the noise of a ZTF observation.

Fluxes are in nJy. Only numpy and the shared constants are imported, so the
post-processing can run without the simulation stack.
"""

import numpy as np

from ztf_iv_forecasts.conditions import AB_ZP_NJY, DEPTH_5SIGMA, FILTERS, GAIN, ZERO_POINT


def mag_to_flux(mag):
    """AB magnitude to flux in nJy."""
    return 10.0 ** (-0.4 * (np.asarray(mag, dtype=float) - AB_ZP_NJY))


def flux_to_mag(flux):
    """Flux in nJy to AB magnitude; inf where the flux is zero, negative or NaN."""
    flux = np.asarray(flux, dtype=float)
    positive = flux > 0
    mag = np.full(flux.shape, np.inf)
    mag[positive] = AB_ZP_NJY - 2.5 * np.log10(flux[positive])
    return mag


# The sky noise of one exposure, from the 5 sigma depth.
SKY_SIGMA = mag_to_flux([DEPTH_5SIGMA[f] for f in FILTERS]) / 5.0
# The flux of one detected electron, for the shot noise of the source.
FLUX_PER_ELECTRON = mag_to_flux([ZERO_POINT[f] for f in FILTERS]) / GAIN


def noise_sigma(flux, exposures):
    """The 1 sigma flux noise for `flux` of shape (..., 3) and one exposure count per filter."""
    flux = np.asarray(flux, dtype=float)
    exposures = np.asarray(exposures, dtype=float)
    return np.sqrt((SKY_SIGMA**2 + np.clip(flux, 0, None) * FLUX_PER_ELECTRON) / exposures)
