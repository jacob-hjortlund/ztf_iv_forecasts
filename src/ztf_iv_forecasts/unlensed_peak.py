"""The unlensed peak magnitudes of a supernova, as a graph node, for the magnification-bounded sampling.

The node evaluates the source model itself through lightcurvelynx, so its peaks are those of the
pipeline's own unlensed band fluxes: with the source's redshift, its parameters (SALT3 parameters, or
template and magnitude shift) and its rest-frame effects (host dust), in the ZTF passbands, without
the Milky Way dust (an observer-frame effect of the lensed model, which only dims; leaving it out
makes the bound built on these peaks more cautious) and without lensing.
"""

import numpy as np
from lightcurvelynx.base_models import FunctionNode

from ztf_iv_forecasts.conditions import FILTERS
from ztf_iv_forecasts.noise import flux_to_mag

# The step, in rest-frame days, of the grid on which the source's band fluxes are evaluated for their
# peaks. Some core-collapse templates peak sharply (up to about 0.5 mag per day on either side), so a
# half-day grid missed their peaks by up to 0.13 mag; at 0.05 days the sampled peaks of every class lie
# within 0.005 mag of the true ones (tests/test_unlensed_peak.py), for about 50 ms per system.
PEAK_STEP_REST_DAYS = 0.05


def unlensed_peak_mags(source, passbands, state, rest_phases) -> np.ndarray:
    """The peak AB magnitude in each of ``FILTERS`` of ``source`` for one sampled ``state``.

    The band fluxes are evaluated at the observer-frame times ``t0 + (1 + z) * rest_phases``, with the
    source's own ``t0`` and ``redshift``; a filter without positive flux gets ``inf``.
    """
    params = source.get_local_params(state)
    times = params["t0"] + (1.0 + params["redshift"]) * np.asarray(rest_phases, dtype=float)
    flux = source.evaluate_bandfluxes(passbands, np.tile(times, len(FILTERS)), np.repeat(FILTERS, len(times)), state)
    flux = np.asarray(flux, dtype=float).reshape(len(FILTERS), len(times))
    return flux_to_mag(np.where(np.isfinite(flux), flux, 0.0).max(axis=1))


class UnlensedPeakMags(FunctionNode):
    """The unlensed, observer-frame peak AB magnitudes of a source in g, r and i.

    Outputs ``peak_mag_g``, ``peak_mag_r`` and ``peak_mag_i``, one per system: the brightest band flux
    of the source alone (no lensing, no Milky Way dust) on a grid of ``step`` rest-frame days over
    ``rest_window`` around its ``t0``, the window the simulation covers; ``inf`` in a filter without
    positive flux. The source's redshift and ``t0`` are linked as inputs, so the source is sampled
    first; the node evaluates the source for each sampled system's whole state and draws no random
    numbers.

    Parameters
    ----------
    source : SEDModel
        The source model, as it is wired into the lensed model.
    passbands : PassbandGroup
        The passbands of g, r and i (the survey's).
    rest_window : tuple of float
        The rest-frame days around ``t0`` that the simulation covers.
    step : float, optional
        The grid step in rest-frame days. Default: ``PEAK_STEP_REST_DAYS``.
    node_label : str, optional
        The label of the node.
    """

    def __init__(self, source, passbands, rest_window, *, step=PEAK_STEP_REST_DAYS, node_label=None):
        super().__init__(
            self._non_func,
            node_label=node_label,
            outputs=[f"peak_mag_{f}" for f in FILTERS],
            source_redshift=source.redshift,
            source_t0=source.t0,
        )
        self.source_model = source
        self.passbands = passbands
        start, stop = rest_window
        self.rest_phases = np.arange(start, stop + 0.5 * step, step)

    def compute(self, graph_state, rng_info=None, **kwargs):
        """Evaluate each system's unlensed peak magnitudes and save them in ``graph_state``.

        Returns
        -------
        list
            The magnitudes in g, r and i: floats for one system, arrays otherwise.
        """
        peaks = np.array([unlensed_peak_mags(self.source_model, self.passbands, state, self.rest_phases)
                          for state in graph_state])
        results = [peaks[:, k] for k in range(len(FILTERS))]
        if graph_state.num_samples == 1:
            results = [float(value[0]) for value in results]
        self._save_results(results, graph_state)
        return results
