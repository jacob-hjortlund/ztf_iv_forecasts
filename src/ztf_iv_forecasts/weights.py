"""Rate weights: turn simulated counts into physical rates per unit sky area and time."""

import numpy as np

from ztf_iv_forecasts.conditions import SR_PER_1000_DEG2  # noqa: F401 (re-exported)
from ztf_iv_forecasts.cosmology import H70_SCALE, dvc_dz_per_sr, vc_per_sr
from ztf_iv_forecasts.lens_population import mean_sigma4, n_lens
from ztf_iv_forecasts.sources_cc import CC_CLASSES, cc_rate
from ztf_iv_forecasts.sources_ia import snia_rate

ARCSEC2_TO_SR = (np.pi / 180 / 3600) ** 2


def sn_rate(sn_class, z):
    """Volumetric supernova rate per Gpc^3 per year (H0 = 70) for a class."""
    if sn_class == "Ia":
        return np.asarray(snia_rate(z), dtype=float)
    if sn_class in CC_CLASSES:
        return np.asarray(cc_rate(z, sn_class), dtype=float)
    raise ValueError(f"unknown supernova class {sn_class!r}")


def rate_weight(sn_class, z_source, sigma_vd, area_arcsec2, *, z_min, z_max, tilted):
    """Weight of each sample in yr^-1 sr^-1; a NaN area (a failed system) gives zero."""
    z_source = np.asarray(z_source, dtype=float)
    ratio = mean_sigma4() / np.asarray(sigma_vd, dtype=float) ** 4 if tilted else 1.0
    area = np.nan_to_num(np.asarray(area_arcsec2, dtype=float), nan=0.0)
    return (
        (z_max - z_min)
        * (sn_rate(sn_class, z_source) * 1e-9 * H70_SCALE / (1.0 + z_source))
        * dvc_dz_per_sr(z_source)
        * vc_per_sr(z_source)
        * (n_lens() * H70_SCALE)
        * ratio
        * area
        * ARCSEC2_TO_SR
    )
