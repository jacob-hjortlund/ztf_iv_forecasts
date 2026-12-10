"""Lens-population sampling nodes and a caustics lens system that flags solver failures.

Node labels and output names are an interface: later stages read parameters as
``"<node_label>.<output>"``.
"""

import logging
from dataclasses import dataclass

import caustics
import numpy as np
from lightcurvelynx.base_models import FunctionNode, ParameterizedNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.caustics_lens_system import CausticsStrongLensSystem, _check_mu_bounds, _describe_system

from ztf_iv_forecasts.cosmology import caustics_cosmology
from ztf_iv_forecasts.lens_population import (
    axis_ratio_from_quantile,
    einstein_radius_arcsec,
    lens_redshift_from_volume_quantile,
    mesh_settings,
    shear_from_quantiles,
    sigma_from_quantile,
)
from ztf_iv_forecasts.magnification_bound import MU_MARGIN_MAG, system_bound

logger = logging.getLogger(__name__)

# Outputs of CausticsStrongLensSystem with one entry per image.
_PER_IMAGE_OUTPUTS = (
    "image_x",
    "image_y",
    "macro_magnifications",
    "time_delays",
    "convergences",
    "shear_1",
    "shear_2",
)


class FlaggedCausticsStrongLensSystem(CausticsStrongLensSystem):
    """A ``CausticsStrongLensSystem`` that flags a system the solver cannot solve.

    An exception of any type from the solve of one system (the parent raises ``RuntimeError``
    when the mesh does not close, there is no strong-lensing region, or there are too few or
    too many images; caustics itself can raise ``ValueError`` and others) no longer aborts the
    batch: that system gets ``failed = True``, ``num_images = 0``, ``n_draws = 0``, zero
    magnifications and NaN for every other output, and the exception's type and message are
    logged at WARNING level with the system's index. A run is deterministic, so an uncaught
    exception would stop a resubmitted run at the same system every time.

    A bad input to the node still raises ``ValueError``: the parent's own checks (the lens at or
    behind the source, ``z_l >= z_s``, or an invalid pair of ``mu_min`` and ``mu_max``) are made
    here before the solve, since the parent raises the same type for them as caustics may raise
    from inside the solve.
    Each system's random seed is drawn before any system is solved, so a failure leaves
    the other systems' draws unchanged.
    """

    OUTPUTS = CausticsStrongLensSystem.OUTPUTS + ("failed",)

    def _solve_system(self, lens, values, rng, device, system_index):
        """Check the system's inputs, then solve it as the parent does; log any exception from the
        solve and return a failed row.

        Raises
        ------
        ValueError
            If ``z_l >= z_s``, or ``mu_min`` and ``mu_max`` are invalid.
        """
        self._check_inputs(values, system_index)
        try:
            row = super()._solve_system(lens, values, rng, device, system_index)
        except Exception as err:
            logger.warning("Lens system %d failed and is flagged: %s: %s", system_index, type(err).__name__, err)
            return self._failed_row()
        row["failed"] = False
        return row

    def _check_inputs(self, values, system_index):
        """The input checks the parent makes before its solve, raising the same ``ValueError``."""
        z_l = values[self._z_l_name] if self._z_l_name is not None else self._z_l_value
        if z_l is not None and z_l >= values["z_s"]:
            raise ValueError(
                f"{_describe_system(system_index, values)}: z_l ({z_l}) must be less than z_s ({values['z_s']})."
            )
        try:
            _check_mu_bounds(values["mu_min"], values["mu_max"])
        except ValueError as err:
            raise ValueError(f"{_describe_system(system_index, values)}: {err}") from None

    def _failed_row(self):
        """The output row of a system the solver could not solve."""
        row = {name: np.nan for name in self.OUTPUTS}
        row |= {name: np.full(self._max_images, np.nan) for name in _PER_IMAGE_OUTPUTS}
        row |= {
            "macro_magnifications": np.zeros(self._max_images),
            "num_images": 0,
            "n_draws": 0,
            "failed": True,
        }
        return row


@dataclass
class LensNodes:
    """The lens-population nodes a simulation reads parameters from.

    ``mu_bound`` is the node of the magnification bound (label ``mu_bound``, outputs ``mu_need``,
    ``mu_min`` and ``estimate_mc_area``, see ``magnification_bound.system_bound``) in a bounded build,
    and None otherwise.
    """

    lens_redshift: ParameterizedNode
    sigma: ParameterizedNode
    axis_ratio: ParameterizedNode
    position_angle: ParameterizedNode
    shear: ParameterizedNode
    einstein_radius: ParameterizedNode
    mesh: ParameterizedNode
    system: FlaggedCausticsStrongLensSystem
    mu_bound: ParameterizedNode | None = None


def _uniform(node_label, output, high=1.0):
    """A node drawing one value uniformly in [0, high) per sample."""
    return NumpyRandomFunc("uniform", low=0.0, high=high, outputs=[output], node_label=node_label)


def build_lens_nodes(source_redshift, *, tilt_sigma: bool = True, unlensed_peaks=None,
                     mu_margin_mag=MU_MARGIN_MAG) -> LensNodes:
    """Build the lens population and the lens system for a source redshift.

    Parameters
    ----------
    source_redshift : parameter
        The source redshift, usually a link to the source model's ``redshift``.
    tilt_sigma : bool, optional
        Draw velocity dispersions from the sigma^4-weighted velocity dispersion
        function (``vdf_tilted``) instead of ``vdf``. Default: True.
    unlensed_peaks : ParameterizedNode, optional
        A node with outputs ``peak_mag_g``, ``peak_mag_r`` and ``peak_mag_i``, the supernova's
        unlensed peak AB magnitudes (``unlensed_peak.UnlensedPeakMags``). If given, the build is
        magnification-bounded: a node ``mu_bound`` turns them and the lens redshift into each system's
        ``mu_min`` and ``estimate_mc_area`` (``magnification_bound.system_bound``), which the lens
        system takes, so a system with a finite ``mu_min`` is drawn where the total magnification is at
        least ``mu_min`` and reports a Monte Carlo area, and any other in caustic mode. It draws no
        random numbers, so the draws of the other nodes are those of an unbounded build. Default: None,
        the unbounded build (``mu_min`` unset, ``estimate_mc_area`` false for every system).
    mu_margin_mag : float, optional
        The margin of the bound (mag), a plain value passed to ``system_bound``; used only with
        ``unlensed_peaks``. Default: ``magnification_bound.MU_MARGIN_MAG``.

    Returns
    -------
    LensNodes
        The lens nodes; ``system`` depends on all the others.
    """
    lens_quantile = _uniform("lens_quantile", "volume_quantile")
    lens_z = FunctionNode(
        lens_redshift_from_volume_quantile,
        source_redshift=source_redshift,
        volume_quantile=lens_quantile.volume_quantile,
        outputs=["lens_redshift"],
        node_label="lens_z",
    )
    sigma_quantile = _uniform("sigma_quantile", "sigma_quantile")
    sigma = FunctionNode(
        sigma_from_quantile,
        fixed_params={"tilted": tilt_sigma},
        sigma_quantile=sigma_quantile.sigma_quantile,
        outputs=["sigma_vd"],
        node_label="sigma",
    )
    ellipticity_quantile = _uniform("ellipticity_quantile", "ellipticity_quantile")
    axis_ratio = FunctionNode(
        axis_ratio_from_quantile,
        ellipticity_quantile=ellipticity_quantile.ellipticity_quantile,
        sigma_vd=sigma.sigma_vd,
        outputs=["q"],
        node_label="axis_ratio",
    )
    position_angle = _uniform("position_angle", "phi", high=2.0 * np.pi)
    shear_quantile = _uniform("shear_quantile", "shear_quantile")
    shear_angle = _uniform("shear_angle", "shear_angle", high=np.pi)
    shear = FunctionNode(
        shear_from_quantiles,
        shear_quantile=shear_quantile.shear_quantile,
        shear_angle=shear_angle.shear_angle,
        outputs=["gamma", "gamma_1", "gamma_2"],
        node_label="shear",
    )
    einstein_radius = FunctionNode(
        einstein_radius_arcsec,
        lens_redshift=lens_z.lens_redshift,
        source_redshift=source_redshift,
        sigma_vd=sigma.sigma_vd,
        outputs=["Rein"],
        node_label="einstein_radius",
    )
    mesh = FunctionNode(
        mesh_settings,
        rein=einstein_radius.Rein,
        outputs=["fov", "min_img_sep"],
        node_label="mesh",
    )

    if unlensed_peaks is None:
        mu_bound, mu_min, estimate_mc_area = None, None, False
    else:
        mu_bound = FunctionNode(
            system_bound,
            peak_mag_g=unlensed_peaks.peak_mag_g,
            peak_mag_r=unlensed_peaks.peak_mag_r,
            peak_mag_i=unlensed_peaks.peak_mag_i,
            lens_redshift=lens_z.lens_redshift,
            fixed_params={"mu_margin_mag": mu_margin_mag},
            outputs=["mu_need", "mu_min", "estimate_mc_area"],
            node_label="mu_bound",
        )
        mu_min, estimate_mc_area = mu_bound.mu_min, mu_bound.estimate_mc_area

    cosmo = caustics_cosmology()
    lens = caustics.SinglePlane(
        cosmology=cosmo,
        name="lens",
        lenses=[
            caustics.SIE(cosmology=cosmo, name="sie", x0=0.0, y0=0.0, s=0.0),
            caustics.ExternalShear(cosmology=cosmo, name="shear", x0=0.0, y0=0.0),
        ],
    )
    system = FlaggedCausticsStrongLensSystem(
        lens,
        lens_parameters={
            "lens.z_l": lens_z.lens_redshift,
            "sie.q": axis_ratio.q,
            "sie.phi": position_angle.phi,
            "sie.Rein": einstein_radius.Rein,
            "shear.gamma_1": shear.gamma_1,
            "shear.gamma_2": shear.gamma_2,
        },
        z_s=source_redshift,
        fov=mesh.fov,
        min_img_sep=mesh.min_img_sep,
        init_res=32,
        max_images=5,
        mu_min=mu_min,
        estimate_mc_area=estimate_mc_area,
        node_label="system",
    )
    return LensNodes(
        lens_redshift=lens_z,
        sigma=sigma,
        axis_ratio=axis_ratio,
        position_angle=position_angle,
        shear=shear,
        einstein_radius=einstein_radius,
        mesh=mesh,
        system=system,
        mu_bound=mu_bound,
    )
