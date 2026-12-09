"""Population of lens galaxies as pure numpy functions.

Velocity dispersions are in km/s, Einstein radius and mesh in arcsec and
redshifts are dimensionless. Everything is a plain module-level function so it
can be pickled to worker processes.
"""

from functools import cache

import numpy as np
from astropy import units as u
from astropy.constants import c
from scipy.integrate import cumulative_trapezoid, quad
from scipy.special import gamma as gamma_function

from ztf_iv_forecasts.cosmology import COSMO

SIGMA_MIN = 50.0
SIGMA_MAX = 400.0
PHI_STAR = 2.099e-2
SIGMA_STAR = 113.78
VDF_ALPHA = 0.94
VDF_BETA = 1.85
SHEAR_SCALE = 0.05
MAX_ELLIPTICITY = 0.8
FOV_FACTOR = 5.0
MIN_IMG_SEP_FRACTION = 0.01
MIN_IMG_SEP_MAX = 1e-2

REDSHIFT_GRID = np.linspace(0.0, 3.0, 150_001)
COMOVING_DISTANCE_GRID = COSMO.comoving_distance(REDSHIFT_GRID).to_value(u.Mpc)
SIGMA_GRID = np.linspace(SIGMA_MIN, SIGMA_MAX, 20_001)

_C_KM_S = c.to_value(u.km / u.s)
_RAD_TO_ARCSEC = u.rad.to(u.arcsec)


def vdf(sigma_vd):
    """Velocity dispersion function dn/dsigma in Mpc^-3 (km/s)^-1 for H0 = 70."""
    sigma_vd = np.asarray(sigma_vd, dtype=float)
    x = sigma_vd / SIGMA_STAR
    return (
        PHI_STAR
        * x**VDF_ALPHA
        * np.exp(-(x**VDF_BETA))
        * VDF_BETA
        / gamma_function(VDF_ALPHA / VDF_BETA)
        / sigma_vd
    )


def vdf_tilted(sigma_vd):
    """The velocity dispersion function weighted by sigma^4."""
    sigma_vd = np.asarray(sigma_vd, dtype=float)
    return vdf(sigma_vd) * sigma_vd**4


@cache
def _sigma_cdf(tilted: bool) -> np.ndarray:
    """CDF on SIGMA_GRID of vdf_tilted (if tilted) or vdf, normalised on the lens range."""
    pdf = vdf_tilted(SIGMA_GRID) if tilted else vdf(SIGMA_GRID)
    cdf = cumulative_trapezoid(pdf, SIGMA_GRID, initial=0.0)
    return cdf / cdf[-1]


def sigma_from_quantile(sigma_quantile, *, tilted):
    """Velocity dispersion in km/s at a quantile of vdf_tilted (if tilted) or vdf on the lens range."""
    quantile = np.asarray(sigma_quantile, dtype=float)
    if np.any(~np.isfinite(quantile)) or np.any((quantile < 0.0) | (quantile > 1.0)):
        raise ValueError("sigma_quantile must be finite and in [0, 1].")
    return np.interp(quantile, _sigma_cdf(bool(tilted)), SIGMA_GRID)


@cache
def n_lens() -> float:
    """Number density of galaxies with SIGMA_MIN <= sigma <= SIGMA_MAX in Mpc^-3."""
    return float(quad(vdf, SIGMA_MIN, SIGMA_MAX)[0])


@cache
def mean_sigma4() -> float:
    """Mean of sigma^4 under the velocity dispersion function on the lens range."""
    return float(quad(vdf_tilted, SIGMA_MIN, SIGMA_MAX)[0] / n_lens())


def lens_redshift_from_volume_quantile(source_redshift, volume_quantile):
    """Invert the comoving-volume CDF below each source (uniform in volume)."""
    source_redshift = np.asarray(source_redshift, dtype=float)
    volume_quantile = np.asarray(volume_quantile, dtype=float)
    if np.any(~np.isfinite(source_redshift)) or np.any(
        (source_redshift <= 0.0) | (source_redshift > REDSHIFT_GRID[-1])
    ):
        raise ValueError("source_redshift must be finite and in (0, z_max].")
    if np.any(~np.isfinite(volume_quantile)) or np.any((volume_quantile < 0.0) | (volume_quantile >= 1.0)):
        raise ValueError("volume_quantile must be finite and in [0, 1).")

    # In a flat cosmology V_c(<z) is proportional to D_c(z)^3.
    source_distance = COSMO.comoving_distance(source_redshift).to_value(u.Mpc)
    target_distance = np.cbrt(volume_quantile) * source_distance
    lens_redshift = np.interp(target_distance, COMOVING_DISTANCE_GRID, REDSHIFT_GRID)
    # Keep z_lens < z_source against interpolation rounding.
    return np.minimum(lens_redshift, np.nextafter(source_redshift, 0.0))


def ellipticity_scale(sigma_vd):
    """Rayleigh scale of the ellipticity distribution for a velocity dispersion."""
    return 0.378 - 5.72e-4 * np.asarray(sigma_vd, dtype=float)


def axis_ratio_from_quantile(ellipticity_quantile, sigma_vd):
    """Axis ratio q = 1 - e, with e drawn from a Rayleigh truncated at MAX_ELLIPTICITY."""
    quantile = np.asarray(ellipticity_quantile, dtype=float)
    if np.any(~np.isfinite(quantile)) or np.any((quantile < 0.0) | (quantile >= 1.0)):
        raise ValueError("ellipticity_quantile must be finite and in [0, 1).")
    scale = ellipticity_scale(sigma_vd)
    truncated_cdf = -np.expm1(-(MAX_ELLIPTICITY**2) / (2.0 * scale**2))
    ellipticity = scale * np.sqrt(-2.0 * np.log1p(-quantile * truncated_cdf))
    return 1.0 - ellipticity


def einstein_radius_arcsec(lens_redshift, source_redshift, sigma_vd):
    """Singular isothermal ellipsoid Einstein radius in arcsec."""
    lens_redshift = np.asarray(lens_redshift, dtype=float)
    source_redshift = np.asarray(source_redshift, dtype=float)
    sigma_vd = np.asarray(sigma_vd, dtype=float)
    if np.any(lens_redshift < 0.0) or np.any(lens_redshift >= source_redshift):
        raise ValueError("Expected 0 <= lens_redshift < source_redshift.")
    d_s = COSMO.angular_diameter_distance(source_redshift).to_value(u.Mpc)
    d_ls = COSMO.angular_diameter_distance(lens_redshift, source_redshift).to_value(u.Mpc)
    return 4.0 * np.pi * (sigma_vd / _C_KM_S) ** 2 * d_ls / d_s * _RAD_TO_ARCSEC


def shear_from_quantiles(shear_quantile, shear_angle):
    """External shear [gamma, gamma_1, gamma_2] from a Rayleigh magnitude and an angle."""
    shear_quantile = np.asarray(shear_quantile, dtype=float)
    shear_angle = np.asarray(shear_angle, dtype=float)
    gamma = SHEAR_SCALE * np.sqrt(-2.0 * np.log1p(-shear_quantile))
    return [gamma, gamma * np.cos(2.0 * shear_angle), gamma * np.sin(2.0 * shear_angle)]


def mesh_settings(rein):
    """Lens-plane mesh settings [fov, min_img_sep] in arcsec for an Einstein radius."""
    rein = np.asarray(rein, dtype=float)
    return [FOV_FACTOR * rein, np.minimum(MIN_IMG_SEP_MAX, MIN_IMG_SEP_FRACTION * rein)]
