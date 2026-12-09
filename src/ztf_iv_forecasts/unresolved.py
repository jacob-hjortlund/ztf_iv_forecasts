"""An unresolved strong-lens model: the images of a lensed source summed into one object."""

import numpy as np
from lightcurvelynx.models.multi_object_model import MultiObjectModel
from lightcurvelynx.models.physical_model import BandfluxModel, SEDModel


class UnresolvedStrongLensModel(MultiObjectModel):
    """A strongly lensed source whose images are not resolved, so their fluxes add up.

    The observed SED is the sum over the active images of the magnified, delayed source::

        f(t, w) = sum_{i < num_images} mu_i * f_source(t - dt_i, w)

    followed by this model's observer-frame effects. Unlike lightcurvelynx's
    ``ResolvedStrongLensModel``, sampling does not expand the graph state: there is one row
    (and one light curve) per lens system. ``ra``, ``dec``, ``redshift``, ``t0`` and
    ``distance`` are the source's.

    The image inputs follow a fixed-width convention (``I`` entries per system, of which the
    leading ``num_images`` are active and the rest are padding, NaN or 0, that is ignored):

    ==================== ========== ========= ==========================================
    Parameter            One system S systems Meaning
    ==================== ========== ========= ==========================================
    macro_magnifications (I,)       (S, I)    Absolute (dimensionless) magnifications.
    time_delays          (I,)       (S, I)    Arrival delays in observer-frame days.
    num_images           int        (S,)      Number of active leading entries.
    ==================== ========== ========= ==========================================

    Delays are used as given, so the source's ``t0`` is the arrival time of an image with zero
    delay. A system with ``num_images == 0`` has no flux.

    The band fluxes this model returns are clipped at zero (NaN stays NaN), so noise-free band
    fluxes are never negative. Its spectrum (``evaluate_sed``) is not clipped: the sources emit
    their templates' spectra as they are, negative flux densities included, since the templates
    reproduce band photometry only when integrated with them.

    Notes
    -----
    * The source applies its own redshift (and its own effects); this model does not apply it
      again. Rest-frame effects added through this model are added to the source and so
      apply to every image; observer-frame effects added to it apply to the summed flux.
    * The source is evaluated once per image at ``t - dt_i``, so a source that draws random
      numbers at evaluation time gets independent randomness per image.
    * Only SED sources are supported.

    Parameters
    ----------
    source_model : SEDModel
        The physical source to lens.
    macro_magnifications : parameter
        The fixed-width absolute (dimensionless) image magnifications.
    time_delays : parameter
        The fixed-width image arrival delays in observer-frame days.
    num_images : parameter
        The number of active leading image entries.
    node_label : str, optional
        The label for this node.

    Attributes
    ----------
    source_model : SEDModel
        The lensed source.

    Raises
    ------
    TypeError
        If ``source_model`` is a ``BandfluxModel``.
    """

    def __init__(self, source_model, *, macro_magnifications, time_delays, num_images, node_label=None):
        if isinstance(source_model, BandfluxModel):
            raise TypeError("UnresolvedStrongLensModel needs an SED source, not a BandfluxModel.")
        super().__init__(
            [source_model],
            ra=source_model.ra,
            dec=source_model.dec,
            redshift=source_model.redshift,
            t0=source_model.t0,
            distance=source_model.distance,
            node_label=node_label,
        )
        self.source_model = source_model

        image_params = {
            "macro_magnifications": (macro_magnifications, "Absolute image magnifications (fixed width)."),
            "time_delays": (time_delays, "Image arrival delays in observer-frame days (fixed width)."),
            "num_images": (num_images, "Number of active leading image entries."),
        }
        for name, (setter, description) in image_params.items():
            self.add_parameter(name, setter, description=description, allow_gradient=False)

        # The source applies its own redshift; the wrapper must not apply it again.
        self.apply_redshift = False

    def minwave(self, graph_state=None):
        """Get the source's minimum supported wavelength (in angstroms) or None."""
        return self.source_model.minwave(graph_state=graph_state)

    def maxwave(self, graph_state=None):
        """Get the source's maximum supported wavelength (in angstroms) or None."""
        return self.source_model.maxwave(graph_state=graph_state)

    def _evaluate_single(self, times, wavelengths, state, **kwargs):
        """Evaluate one system's SED: the sum of the magnified, delayed source SEDs over the
        active images, followed by this model's observer-frame effects at the observed times.

        Parameters
        ----------
        times : numpy.ndarray
            A length T array of observer frame timestamps in MJD.
        wavelengths : numpy.ndarray
            A length N array of wavelengths (in angstroms).
        state : GraphState
            An object mapping graph parameters to their values with num_samples=1.
        **kwargs : dict, optional
            Additional keyword arguments passed to the source.

        Returns
        -------
        flux_density : numpy.ndarray
            A length T x N matrix of SED values (in nJy).
        """
        params = self.get_local_params(state)
        num_images = int(params["num_images"])
        magnifications = np.asarray(params["macro_magnifications"], dtype=float)[:num_images]
        delays = np.asarray(params["time_delays"], dtype=float)[:num_images]

        flux_density = np.zeros((len(times), len(wavelengths)))
        for magnification, delay in zip(magnifications, delays, strict=True):
            flux_density += magnification * self.source_model.evaluate_sed(
                times - delay, wavelengths, state, **kwargs
            )
        for effect in self.obs_frame_effects:
            flux_density = effect.apply(flux_density, times=times, wavelengths=wavelengths, **params)
        return flux_density

    def _evaluate_bandfluxes_single(self, passband_group, times, filters, state):
        """Evaluate one system's band fluxes by integrating its SED over each passband.

        Parameters
        ----------
        passband_group : PassbandGroup
            The passband group to use.
        times : numpy.ndarray
            A length T array of observer frame timestamps in MJD.
        filters : numpy.ndarray
            A length T array of filter names.
        state : GraphState
            An object mapping graph parameters to their values with num_samples=1.

        Returns
        -------
        bandfluxes : numpy.ndarray
            A length T array of band fluxes (in nJy), clipped at zero; NaN stays NaN.
        """
        # MultiObjectModel disables this path, so use the SEDModel integration directly.
        bandfluxes = SEDModel._evaluate_bandfluxes_single(self, passband_group, times, filters, state)
        # The integrated spectrum can be slightly negative where a template is; np.clip keeps NaN.
        return np.clip(bandfluxes, 0.0, None)
