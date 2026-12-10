"""The core-collapse source populations: Vincenzi et al. 2019 template sets, rates, host dust, and the
brightness of each class under one of two luminosity-function models (``conditions.LF_MODELS``).

- ``"vincenzi21"``: each class gets one magnitude offset and one Gaussian smear, applied to all its
  templates, so that its peak Bessell R (Vega) absolute magnitudes after host dust have the mean and
  r.m.s. of ``LF_TARGETS``; the templates keep their relative brightness.
- ``"goldstein19"`` (the default, ``conditions.DEFAULT_LF_MODEL``): each draw's peak Bessell B (Vega)
  absolute magnitude before host dust comes from the Gaussian functions of Goldstein et al. 2019
  (``GOLDSTEIN19_LF``, mapped onto our classes by ``GOLDSTEIN19_MIXTURE``), and the drawn template is
  scaled so that its own B-band peak equals it; the templates do not keep their relative brightness and
  ``TEMPLATE_MAG_CORRECTION`` plays no part.

In both, the host dust is applied on top, and the template is chosen with equal weights.
"""

import functools
from dataclasses import dataclass

import astropy.units as u
import extinction
import numpy as np
import sncosmo
from lightcurvelynx.astro_utils.snia_utils import DistModFromRedshift
from lightcurvelynx.astro_utils.unit_utils import flam_to_fnu
from lightcurvelynx.base_models import FunctionNode
from lightcurvelynx.effects.extinction import ExtinctionEffect
from lightcurvelynx.math_nodes.basic_math_node import BasicMathNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.physical_model import SEDModel
from lightcurvelynx.utils.extrapolate import LinearDecay, ZeroPadding
from scipy.integrate import quad

from ztf_iv_forecasts.conditions import CC_CLASSES, DEFAULT_LF_MODEL, LF_MODELS
from ztf_iv_forecasts.cosmology import COSMO

# Shivvers et al. 2017 class percentages, as tabulated by Vincenzi et al. 2019.
_SHIVVERS_PERCENT = {"II": 64.9, "IIb": 10.9, "IIn": 4.7, "Ib": 10.8, "Ic": 7.5, "Ic-BL": 1.1}
CC_FRACTIONS = {k: v / sum(_SHIVVERS_PERCENT.values()) for k, v in _SHIVVERS_PERCENT.items()}

# Mean and r.m.s. of the peak absolute magnitude after host dust, Bessell R, Vega.
LF_TARGETS = {
    "II": (-15.97, 1.31),
    "IIn": (-17.90, 0.95),
    "IIb": (-16.69, 1.38),
    "Ib": (-16.07, 1.34),
    "Ic": (-16.75, 0.97),
    "Ic-BL": (-16.79, 0.95),
}

# Goldstein, Nugent & Goobar 2019 (arXiv:1809.10147), Table 1: Gaussian luminosity functions of the
# peak absolute magnitude, rest-frame Bessell B, Vega system, as (mean, sigma), for their four classes.
GOLDSTEIN19_LF = {"IIP": (-16.9, 1.12), "IIL": (-17.46, 0.38), "IIn": (-19.05, 0.5), "Ib/c": (-17.51, 0.74)}
# The volume-limited percentages of SNe II-P and II-L among SNe II, Li et al. 2011 (MNRAS 412, 1441),
# Table 7. They set the share of the IIL function among type II draws.
LI11_II_PERCENT = {"IIP": 69.9, "IIL": 9.7}
# The probability that a type II draw uses the IIL function (it uses IIP otherwise): about 0.122.
GOLDSTEIN19_IIL_FRACTION = LI11_II_PERCENT["IIL"] / (LI11_II_PERCENT["IIP"] + LI11_II_PERCENT["IIL"])
# Each of our classes as a mixture of Goldstein et al. functions: (function, probability) pairs, the
# probabilities summing to one. A class with one function always uses it. Any type II template can
# receive either of the two type II functions; the templates are not split into IIP and IIL sets.
GOLDSTEIN19_MIXTURE = {
    "II": (("IIL", GOLDSTEIN19_IIL_FRACTION), ("IIP", 1.0 - GOLDSTEIN19_IIL_FRACTION)),
    "IIn": (("IIn", 1.0),),
    "IIb": (("Ib/c", 1.0),),
    "Ib": (("Ib/c", 1.0),),
    "Ic": (("Ib/c", 1.0),),
    "Ic-BL": (("Ib/c", 1.0),),
}

# Native offsets for two templates that peak about 4 mag fainter than the rest of their classes:
# their own DES offsets (Vincenzi et al. 2021) minus their class offsets.
TEMPLATE_MAG_CORRECTION = {"v19-1993j-corr": -2.23, "v19-2011bm-corr": -3.30}

# Template-to-class assignments that differ from sncosmo's metadata.
_RECLASSIFIED = {"v19-1999dn-corr": "Ib"}
_EXCLUDED = {"v19-1987a-corr"}

_HOST_AV_MAX = 3.0
_HOST_AV_GRID = np.linspace(0.0, _HOST_AV_MAX, 3001)

_FLAM_UNIT = u.erg / u.second / u.cm**2 / u.AA


def _star_formation_density(z):
    """Madau & Dickinson 2014 cosmic star-formation rate density, in Msun / yr / Mpc^3."""
    return 0.015 * (1.0 + z) ** 2.7 / (1.0 + ((1.0 + z) / 2.9) ** 5.6)


def cc_rate(z, sn_class):
    """Volumetric rate of one core-collapse class per Gpc^3 per year (H0 = 70)."""
    z = np.asarray(z, dtype=float)
    return 1.01e5 * _star_formation_density(z) / _star_formation_density(0.0) * CC_FRACTIONS[sn_class]


def templates_for_class(sn_class):
    """Sorted names of the host-dust-corrected Vincenzi et al. 2019 sncosmo templates of one class."""
    if sn_class not in CC_CLASSES:
        raise ValueError(f"Unknown core-collapse class {sn_class!r}; expected one of {CC_CLASSES}.")
    names = []
    for meta in sncosmo.models._SOURCES.get_loaders_metadata():
        name = meta["name"]
        if not (name.startswith("v19-") and name.endswith("-corr")) or name in _EXCLUDED:
            continue
        klass = _RECLASSIFIED.get(name, meta["type"].removeprefix("SN "))
        if klass == sn_class:
            names.append(name)
    return sorted(names)


def host_av_pdf(av):
    """Unnormalised host-galaxy A_V distribution on 0 <= A_V <= 3, zero outside."""
    av = np.asarray(av, dtype=float)
    density = np.exp(-av / 1.7) + 4.0 * np.exp(-(av**2) / (2.0 * 0.6**2))
    return np.where((av >= 0.0) & (av <= _HOST_AV_MAX), density, 0.0)


def _tabulated_host_av_cdf():
    pdf = host_av_pdf(_HOST_AV_GRID)
    cdf = np.concatenate(([0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(_HOST_AV_GRID))))
    return cdf / cdf[-1]


_HOST_AV_CDF = _tabulated_host_av_cdf()


def host_av_from_quantile(u):
    """Host A_V (mag) at quantile u of host_av_pdf, by inverting its tabulated CDF."""
    return np.interp(u, _HOST_AV_CDF, _HOST_AV_GRID)


def _host_av_moment_integrand(av, power):
    return av**power * float(host_av_pdf(av))


def _host_av_moment(power):
    """E[A_V**power] under host_av_pdf, by quadrature."""
    norm = quad(_host_av_moment_integrand, 0.0, _HOST_AV_MAX, args=(0,))[0]
    return quad(_host_av_moment_integrand, 0.0, _HOST_AV_MAX, args=(power,))[0] / norm


_HOST_AV_MEAN = _host_av_moment(1)
_HOST_AV_VAR = _host_av_moment(2) - _HOST_AV_MEAN**2

# A_R / A_V for CCM89 with R_V = 3.1, at the effective wavelength of Bessell R.
R_EXTINCTION_COEFF = float(
    extinction.ccm89(np.array([sncosmo.get_bandpass("bessellr").wave_eff]), 1.0, 3.1)[0]
)


@functools.cache
def _template_source(name):
    """This process's private copy of an sncosmo template, at its default amplitude."""
    return sncosmo.get_source(name, copy=True)


@functools.cache
def native_peak_mag(template):
    """Peak absolute magnitude (Bessell R, Vega) of a template, including its native correction."""
    raw = _template_source(template).peakmag("bessellr", "vega")
    return float(raw) + TEMPLATE_MAG_CORRECTION.get(template, 0.0)


@dataclass
class ClassCalibration:
    """Magnitude offset and Gaussian smear that bring a class's templates onto its luminosity function.

    ``matched`` is False when the templates and host dust alone already exceed the target r.m.s.,
    in which case ``smear`` is 0.
    """

    offset: float
    smear: float
    matched: bool


def calibrate_class(sn_class):
    """Offset and smear matching a class's peak magnitudes, after host dust, to LF_TARGETS."""
    native = np.array([native_peak_mag(name) for name in templates_for_class(sn_class)])
    target_mean, target_rms = LF_TARGETS[sn_class]
    offset = target_mean - native.mean() - R_EXTINCTION_COEFF * _HOST_AV_MEAN
    smear_sq = target_rms**2 - native.var() - R_EXTINCTION_COEFF**2 * _HOST_AV_VAR
    if smear_sq < 0.0:
        return ClassCalibration(offset=float(offset), smear=0.0, matched=False)
    return ClassCalibration(offset=float(offset), smear=float(np.sqrt(smear_sq)), matched=True)


def mag_shift_for_template(template_index, smear_draw, *, shifts):
    """Magnitude shift of the chosen template: its entry in shifts plus the smear draw."""
    return np.asarray(shifts)[np.asarray(template_index, dtype=int)] + smear_draw


def check_lf_model(lf_model):
    """Raise ValueError unless ``lf_model`` names one of the luminosity-function models ``LF_MODELS``."""
    if lf_model not in LF_MODELS:
        raise ValueError(f"Unknown luminosity-function model {lf_model!r}; expected one of {LF_MODELS}.")


def goldstein19_components(sn_class):
    """The class's Goldstein et al. 2019 luminosity function as ``(probability, mean, sigma)`` components,
    in the order of ``GOLDSTEIN19_MIXTURE``; mean and sigma are peak Bessell B (Vega) magnitudes."""
    return tuple((probability, *GOLDSTEIN19_LF[name]) for name, probability in GOLDSTEIN19_MIXTURE[sn_class])


@functools.cache
def template_peak_mag_b(template):
    """Peak absolute magnitude (Bessell B, Vega) of a template at its default amplitude, as sncosmo's
    ``peakmag`` defines the peak. No native correction is added."""
    return float(_template_source(template).peakmag("bessellb", "vega"))


def peak_mag_b_from_draws(u_component, gauss, *, components):
    """Peak Bessell B magnitude from a mixture of Gaussians, given a uniform and a standard-normal draw.

    ``components`` are ``(probability, mean, sigma)``, the probabilities summing to one. The uniform draw
    ``u_component`` in [0, 1) picks the first component whose cumulative probability exceeds it, and the
    magnitude is that component's ``mean + sigma * gauss``.
    """
    cumulative = np.cumsum([probability for probability, _, _ in components])
    pick = np.minimum(np.searchsorted(cumulative, np.asarray(u_component), side="right"), len(components) - 1)
    means = np.array([mean for _, mean, _ in components])
    sigmas = np.array([sigma for _, _, sigma in components])
    return means[pick] + sigmas[pick] * np.asarray(gauss)


def mag_shift_to_peak(template_index, peak_mag, *, template_peaks):
    """Magnitude shift that brings the chosen template's own peak (its entry in ``template_peaks``) to
    ``peak_mag``."""
    return peak_mag - np.asarray(template_peaks)[np.asarray(template_index, dtype=int)]


class TemplateSetModel(SEDModel):
    """An SED model that evaluates one sncosmo template, chosen per sample, from a set.

    Parameterized values include, beyond those of SEDModel:

    * template_index - Index into template_names of the template to evaluate.
    * mag_shift - Magnitude shift applied to the template (mag).
    * distmod - Distance modulus (mag).

    The templates are evaluated at their default amplitude, so a template's own flux scale plus
    ``mag_shift`` sets its absolute magnitude. A template's spectrum is emitted as it is, negative
    flux densities included: the templates are built to reproduce band photometry with them, and
    setting them to zero would add light that is not there (up to about 0.5 mag in a band for a
    few templates). The lensed model clips the band fluxes it returns at zero instead.

    Parameters
    ----------
    template_names : sequence of str
        The sncosmo source names, in index order.
    template_index : parameter
        Index of the template to evaluate.
    mag_shift : parameter
        Magnitude shift applied to the template (mag).
    distmod : parameter
        Distance modulus (mag).
    **kwargs : dict, optional
        Passed to SEDModel (ra, dec, redshift, t0, node_label, extrapolation models, ...).
    """

    def __init__(self, template_names, *, template_index, mag_shift, distmod, **kwargs):
        super().__init__(**kwargs)
        self.template_names = tuple(template_names)
        self.add_parameter("template_index", template_index, description="Index of the template to evaluate.")
        self.add_parameter("mag_shift", mag_shift, description="Magnitude shift of the template (mag).")
        self.add_parameter("distmod", distmod, description="Distance modulus (mag).")

    def _selected_source(self, graph_state):
        params = self.get_local_params(graph_state)
        return _template_source(self.template_names[int(params["template_index"])])

    def _all_sources(self):
        return [_template_source(name) for name in self.template_names]

    def minwave(self, graph_state=None, **kwargs):
        """Minimum rest wavelength (angstroms) of the selected template, or the largest over the set."""
        if graph_state is None:
            return max(source.minwave() for source in self._all_sources())
        return self._selected_source(graph_state).minwave()

    def maxwave(self, graph_state=None, **kwargs):
        """Maximum rest wavelength (angstroms) of the selected template, or the smallest over the set."""
        if graph_state is None:
            return min(source.maxwave() for source in self._all_sources())
        return self._selected_source(graph_state).maxwave()

    def minphase(self, graph_state=None, **kwargs):
        """Minimum rest phase (days) of the selected template, or the latest over the set."""
        if graph_state is None:
            return max(source.minphase() for source in self._all_sources())
        return self._selected_source(graph_state).minphase()

    def maxphase(self, graph_state=None, **kwargs):
        """Maximum rest phase (days) of the selected template, or the earliest over the set."""
        if graph_state is None:
            return min(source.maxphase() for source in self._all_sources())
        return self._selected_source(graph_state).maxphase()

    def compute_sed(self, times, wavelengths, graph_state, **kwargs):
        """Effect-free rest-frame flux densities (nJy), a len(times) x len(wavelengths) matrix, negative
        where the template is.

        Parameters
        ----------
        times : numpy.ndarray
            A length T array of rest frame timestamps (MJD).
        wavelengths : numpy.ndarray
            A length N array of rest frame wavelengths (angstroms).
        graph_state : GraphState
            An object mapping graph parameters to their values.
        """
        params = self.get_local_params(graph_state)
        source = self._selected_source(graph_state)
        model_flam = source.flux(times - params["t0"], wavelengths)
        model_flam = model_flam * 10.0 ** (-0.4 * (params["distmod"] + params["mag_shift"]))
        return flam_to_fnu(
            model_flam,
            wavelengths,
            wave_unit=u.AA,
            flam_unit=_FLAM_UNIT,
            fnu_unit=u.nJy,
        )


def _vincenzi21_mag_shift(sn_class, templates, template):
    """The ``mag_shift`` node of the default model: the class offset, the template's native correction
    and a Gaussian smear (node ``smear``), calibrated by ``calibrate_class``."""
    calibration = calibrate_class(sn_class)
    shifts = tuple(calibration.offset + TEMPLATE_MAG_CORRECTION.get(name, 0.0) for name in templates)
    smear = NumpyRandomFunc(
        "normal", loc=0.0, scale=calibration.smear, outputs=["smear_draw"], node_label="smear"
    )
    return FunctionNode(
        mag_shift_for_template,
        template_index=template.template_index,
        smear_draw=smear.smear_draw,
        fixed_params={"shifts": shifts},
        outputs=["mag_shift"],
        node_label="mag_shift",
    )


def _goldstein19_mag_shift(sn_class, templates, template):
    """The ``mag_shift`` node of the Goldstein et al. 2019 model.

    The node ``lf_component`` draws a uniform number that picks the component of the class's mixture
    (it is drawn, and unused, for a class with one component too), ``lf_gauss`` a standard-normal
    number, and ``peak_mag_b`` (output ``peak_mag_b``) turns them into the peak Bessell B (Vega)
    absolute magnitude before host dust. ``mag_shift`` scales the chosen template so that its own peak
    in B, ``template_peak_mag_b``, equals that magnitude.
    """
    component = NumpyRandomFunc("uniform", low=0.0, high=1.0, outputs=["u"], node_label="lf_component")
    gauss = NumpyRandomFunc("normal", loc=0.0, scale=1.0, outputs=["gauss"], node_label="lf_gauss")
    peak = FunctionNode(
        peak_mag_b_from_draws,
        u_component=component.u,
        gauss=gauss.gauss,
        fixed_params={"components": goldstein19_components(sn_class)},
        outputs=["peak_mag_b"],
        node_label="peak_mag_b",
    )
    return FunctionNode(
        mag_shift_to_peak,
        template_index=template.template_index,
        peak_mag=peak.peak_mag_b,
        fixed_params={"template_peaks": tuple(template_peak_mag_b(name) for name in templates)},
        outputs=["mag_shift"],
        node_label="mag_shift",
    )


def build_cc_source(sn_class, *, redshift, t0, ra, dec, lf_model=DEFAULT_LF_MODEL):
    """Wire one core-collapse class into a TemplateSetModel with host dust, as lightcurvelynx nodes.

    ``lf_model`` names the luminosity-function model (``LF_MODELS``; see the module docstring). Either
    way the node ``mag_shift`` (output ``mag_shift``) gives the magnitude shift applied to the chosen
    template at its default amplitude. The default is ``conditions.DEFAULT_LF_MODEL`` (``"goldstein19"``).
    With ``"vincenzi21"`` the nodes, their labels and the order of the random draws are those of the model
    before the option was added.

    Raises
    ------
    ValueError
        If ``sn_class`` is not a core-collapse class or ``lf_model`` is not in ``LF_MODELS``.
    """
    check_lf_model(lf_model)
    templates = templates_for_class(sn_class)

    template = NumpyRandomFunc(
        "integers", low=0, high=len(templates), outputs=["template_index"], node_label="template"
    )
    host_av_quantile = NumpyRandomFunc(
        "uniform", low=0.0, high=1.0, outputs=["u"], node_label="host_av_quantile"
    )
    host_av = FunctionNode(host_av_from_quantile, u=host_av_quantile.u, outputs=["av"], node_label="host_av")
    host_ebv = BasicMathNode("av / 3.1", av=host_av.av, outputs=["ebv"], node_label="host_ebv")
    if lf_model == "goldstein19":
        mag_shift = _goldstein19_mag_shift(sn_class, templates, template)
    else:
        mag_shift = _vincenzi21_mag_shift(sn_class, templates, template)
    distmod = DistModFromRedshift(redshift, cosmology=COSMO, node_label="distmod")
    source = TemplateSetModel(
        templates,
        template_index=template.template_index,
        mag_shift=mag_shift.mag_shift,
        distmod=distmod,
        redshift=redshift,
        t0=t0,
        ra=ra,
        dec=dec,
        wave_extrapolation=(LinearDecay(500.0), None),
        time_extrapolation=(ZeroPadding(), ZeroPadding()),
        node_label="source",
    )
    source.add_effect(ExtinctionEffect("ccm89", ebv=host_ebv.ebv, frame="rest", r_v=3.1, backend="extinction"))
    return source
