"""The simulation model for one supernova class: source, sky, Milky Way dust and lens wired together.

Node labels and output names are an interface: later stages read parameters as
``"<node_label>.<output>"``.
"""

from dataclasses import dataclass

from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.survey_info import SurveyInfo

from ztf_iv_forecasts.conditions import DEFAULT_LF_MODEL, SN_CLASSES
from ztf_iv_forecasts.lens_system import build_lens_nodes
from ztf_iv_forecasts.magnification_bound import MU_MARGIN_MAG, bound_settings, check_mu_margin
from ztf_iv_forecasts.sky import SkyPositionSampler, milky_way_dust
from ztf_iv_forecasts.sources_cc import build_cc_source, check_lf_model
from ztf_iv_forecasts.sources_ia import build_snia_source
from ztf_iv_forecasts.survey import N_NIGHTS, REST_WINDOW, T0_MAX, T0_MIN, nightly_survey
from ztf_iv_forecasts.unlensed_peak import UnlensedPeakMags
from ztf_iv_forecasts.unresolved import UnresolvedStrongLensModel

# Range of source redshifts. The survey table and the range of reference epochs are built for
# sources out to Z_MAX_DEFAULT, so it is also the largest z_max allowed.
Z_MIN = 0.01
Z_MAX_DEFAULT = 2.0


@dataclass
class SimulationSetup:
    """What ``simulate_lightcurves`` needs for one class, and the settings that produced it."""

    model: UnresolvedStrongLensModel
    survey: SurveyInfo
    rest_window: tuple[float, float]
    settings: dict


def build_setup(sn_class, *, z_max=Z_MAX_DEFAULT, tilt_sigma=True, n_nights=N_NIGHTS,
                lf_model=DEFAULT_LF_MODEL, mu_bounded=True, mu_margin_mag=MU_MARGIN_MAG) -> SimulationSetup:
    """Build the lensed model, the survey and the rest-frame window for one supernova class.

    The Milky Way dust is an observer-frame effect on the ``lensed`` model, so it dims the
    summed flux of the images after any host dust in the source.

    Parameters
    ----------
    sn_class : str
        One of ``SN_CLASSES``.
    z_max : float, optional
        Upper limit of the uniform source redshift, with ``Z_MIN < z_max <= Z_MAX_DEFAULT``.
        Default: ``Z_MAX_DEFAULT``.
    tilt_sigma : bool, optional
        Draw lens velocity dispersions from the sigma^4-weighted function. Default: True.
    n_nights : int, optional
        Number of nights in the observation table. Default: ``N_NIGHTS``.
    lf_model : str, optional
        The luminosity-function model of the core-collapse classes, one of ``conditions.LF_MODELS``
        (see ``sources_cc``). It is checked, and recorded in the settings, for SN Ia too, whose source
        it leaves unchanged. Default: ``conditions.DEFAULT_LF_MODEL`` (``"goldstein19"``).
    mu_bounded : bool, optional
        Draw each system's source position where the total magnification is at least a minimum set
        from the supernova's unlensed peak magnitudes (node ``unlensed``) and the lens redshift (node
        ``mu_bound``), as ``magnification_bound`` describes, or inside the caustics where that minimum
        is unset. Default: True (the author's choice); False draws every source position inside the
        caustics.
    mu_margin_mag : float, optional
        The margin of the bound in magnitudes (``magnification_bound``), recorded in the settings of a
        bounded run; at least ``conditions.MIN_MARGIN_MAG``. Default: ``MU_MARGIN_MAG`` (0.5, the smallest
        allowed).

    Returns
    -------
    SimulationSetup
        The model, survey, rest-frame window and settings.

    Raises
    ------
    ValueError
        If ``sn_class`` is not one of ``SN_CLASSES``, ``z_max`` is outside ``(Z_MIN, Z_MAX_DEFAULT]``,
        ``lf_model`` is not one of ``conditions.LF_MODELS``, ``mu_margin_mag`` is not the default without
        ``mu_bounded`` (it would be unused), or it is not finite or below ``conditions.MIN_MARGIN_MAG``.
    """
    if sn_class not in SN_CLASSES:
        raise ValueError(f"Unknown supernova class {sn_class!r}; expected one of {SN_CLASSES}.")
    check_lf_model(lf_model)
    if mu_bounded:
        check_mu_margin(mu_margin_mag)
    elif mu_margin_mag != MU_MARGIN_MAG:
        raise ValueError(f"mu_margin_mag = {mu_margin_mag} is given without mu_bounded, where it would be unused.")
    if not Z_MIN < z_max <= Z_MAX_DEFAULT:
        raise ValueError(
            f"z_max must satisfy {Z_MIN} < z_max <= {Z_MAX_DEFAULT}, got {z_max}: the survey table and the "
            "range of reference epochs are built for sources out to that redshift."
        )

    source_z = NumpyRandomFunc("uniform", low=Z_MIN, high=z_max, outputs=["redshift"], node_label="source_z")
    # Despite its label, this node's t0 is the source's reference epoch, not the explosion time: the
    # SALT3 B-band maximum for SN Ia, and phase 0 of the template for core collapse.
    explosion = NumpyRandomFunc("uniform", low=T0_MIN, high=T0_MAX, outputs=["t0"], node_label="explosion")
    sky = SkyPositionSampler(node_label="sky")
    source_params = {"redshift": source_z.redshift, "t0": explosion.t0, "ra": sky.ra, "dec": sky.dec}
    if sn_class == "Ia":
        source = build_snia_source(**source_params)
    else:
        source = build_cc_source(sn_class, lf_model=lf_model, **source_params)

    rest_window = REST_WINDOW[sn_class]
    survey = nightly_survey(n_nights)
    if mu_bounded:
        unlensed = UnlensedPeakMags(source, survey.passbands, rest_window, node_label="unlensed")
    else:
        unlensed = None
    lens = build_lens_nodes(source_z.redshift, tilt_sigma=tilt_sigma, unlensed_peaks=unlensed,
                            mu_margin_mag=mu_margin_mag)
    lensed = UnresolvedStrongLensModel(
        source,
        macro_magnifications=lens.system.macro_magnifications,
        time_delays=lens.system.time_delays,
        num_images=lens.system.num_images,
        node_label="lensed",
    )
    _, mw_dust = milky_way_dust(sky.ra, sky.dec)
    lensed.add_effect(mw_dust)

    settings = {
        "sn_class": sn_class,
        "z_min": Z_MIN,
        "z_max": z_max,
        "tilt_sigma": tilt_sigma,
        "n_nights": n_nights,
        "rest_window": rest_window,
        "lf_model": lf_model,
        "sampling": "mu_bounded" if mu_bounded else "caustic",
    }
    if mu_bounded:
        settings |= bound_settings(mu_margin_mag)
    return SimulationSetup(model=lensed, survey=survey, rest_window=rest_window, settings=settings)
