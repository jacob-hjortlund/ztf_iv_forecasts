"""The SN Ia source population: volumetric rate, stretch and colour distributions, SALT3 wiring."""

import numpy as np
from lightcurvelynx.astro_utils.snia_utils import DistModFromRedshift, X0FromDistMod
from lightcurvelynx.base_models import FunctionNode
from lightcurvelynx.math_nodes.basic_math_node import BasicMathNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
from lightcurvelynx.utils.extrapolate import LinearDecay, ZeroPadding

from ztf_iv_forecasts.cosmology import COSMO

# Nicolas et al. 2021 stretch modes: (mean, sd) and the high-mode share among the old population.
_HIGH_MODE = (0.37, 0.61)
_LOW_MODE = (-1.22, 0.56)
_OLD_HIGH_MODE_FRACTION = 0.51


def snia_rate(z):
    """Volumetric SN Ia rate per Gpc^3 per year (H0 = 70), broken power law at z = 1."""
    z = np.asarray(z, dtype=float)
    rising = 2.35e4 * (1.0 + z) ** 1.5
    falling = 2.35e4 * 2.0**1.5 * ((1.0 + z) / 2.0) ** -0.5
    return np.where(z < 1.0, rising, falling)


def young_fraction(z):
    """Fraction of SNe Ia from the young (prompt) population at redshift z."""
    return 1.0 / ((1.0 + np.asarray(z, dtype=float)) ** -2.8 / 0.87 + 1.0)


def stretch_from_draws(redshift, u_population, u_mode, gauss):
    """SALT x1 from the Nicolas et al. 2021 two-mode mixture, given uniform and normal draws."""
    high = (np.asarray(u_population) < young_fraction(redshift)) | (np.asarray(u_mode) < _OLD_HIGH_MODE_FRACTION)
    mean = np.where(high, _HIGH_MODE[0], _LOW_MODE[0])
    sd = np.where(high, _HIGH_MODE[1], _LOW_MODE[1])
    return mean + sd * np.asarray(gauss)


class NonNegativeSncosmoModel(SncosmoWrapperModel):
    """An sncosmo model whose negative flux densities, which are unphysical, are set to zero."""

    def compute_sed(self, times, wavelengths, graph_state=None, **kwargs):
        return np.clip(super().compute_sed(times, wavelengths, graph_state, **kwargs), 0.0, None)


def build_snia_source(*, redshift, t0, ra, dec):
    """Wire the SN Ia population into a SALT3 model as lightcurvelynx nodes."""
    u_population = NumpyRandomFunc("uniform", low=0.0, high=1.0, outputs=["u"], node_label="stretch_u_population")
    u_mode = NumpyRandomFunc("uniform", low=0.0, high=1.0, outputs=["u"], node_label="stretch_u_mode")
    gauss = NumpyRandomFunc("normal", loc=0.0, scale=1.0, outputs=["g"], node_label="stretch_gauss")
    stretch = FunctionNode(
        stretch_from_draws,
        redshift=redshift,
        u_population=u_population.u,
        u_mode=u_mode.u,
        gauss=gauss.g,
        outputs=["x1"],
        node_label="stretch",
    )
    colour_intrinsic = NumpyRandomFunc(
        "normal", loc=-0.085, scale=0.030, outputs=["c_int"], node_label="colour_intrinsic"
    )
    colour_dust = NumpyRandomFunc("exponential", scale=0.155, outputs=["c_dust"], node_label="colour_dust")
    colour = BasicMathNode(
        "c_int + c_dust",
        c_int=colour_intrinsic.c_int,
        c_dust=colour_dust.c_dust,
        outputs=["c"],
        node_label="colour",
    )
    m_abs = NumpyRandomFunc("normal", loc=-19.3, scale=0.10, outputs=["m_abs"], node_label="m_abs")
    distmod = DistModFromRedshift(redshift, cosmology=COSMO, node_label="distmod")
    x0 = X0FromDistMod(
        distmod, stretch.x1, colour.c, alpha=0.161, beta=3.05, m_abs=m_abs.m_abs, node_label="x0"
    )
    return NonNegativeSncosmoModel(
        "salt3",
        t0=t0,
        x0=x0,
        x1=stretch.x1,
        c=colour.c,
        redshift=redshift,
        ra=ra,
        dec=dec,
        wave_extrapolation=(LinearDecay(500.0), None),
        time_extrapolation=(ZeroPadding(), LinearDecay(50.0)),
        node_label="source",
    )
