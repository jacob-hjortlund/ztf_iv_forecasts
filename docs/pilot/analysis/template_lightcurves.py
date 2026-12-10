"""The light curves of the SN 2011fu (IIb) and SN 2006aj (Ic-BL) templates in four rest-frame bands, AB magnitudes at
10 pc before any class offset. Backs the descriptions of these two templates in docs/pilot/pilot-results.md. Run from
the repository root as `PYTHONPATH=src python docs/pilot/analysis/template_lightcurves.py` (it needs the sncosmo
templates, not runs/pilot).
"""
import warnings

import numpy as np
import sncosmo

warnings.simplefilter("ignore")


def band_mags(source, phases, lo, hi):
    """AB magnitude at 10 pc, at the template's default amplitude, in a flat rest-frame band lo..hi Angstrom."""
    wave = np.linspace(lo, hi, 80)
    flux = source.flux(phases, wave)
    fnu = np.trapezoid(flux * wave, wave, axis=1) / np.trapezoid(2.998e18 / wave, wave)
    return -2.5 * np.log10(np.clip(fnu, 1e-300, None)) - 48.6


PHASES = {
    "v19-2011fu-corr": [-3.99, -3.5, -3, -2.5, -2, -1.5, -1, 0, 2, 4, 6, 8, 10, 14, 18, 22, 26, 30, 40, 60],
    "v19-2006aj-corr": [-0.5, -0.25, 0, 0.25, 0.5, 1, 1.5, 2, 4, 6, 8, 10, 12, 15, 20, 30],
}
BANDS = [(2000, 2600), (2700, 3400), (3300, 4000), (5500, 7000)]

for name, phases in PHASES.items():
    source = sncosmo.get_source(name)
    phases = np.array(phases, dtype=float)
    phases = phases[(phases >= source.minphase()) & (phases <= source.maxphase())]
    print(name, "first phase", round(source.minphase(), 2))
    print(" phase (days)", " ".join(f"{p:6.2f}" for p in phases))
    for lo, hi in BANDS:
        print(f" {lo}-{hi} A ", " ".join(f"{m:6.2f}" for m in band_mags(source, phases, lo, hi)))
