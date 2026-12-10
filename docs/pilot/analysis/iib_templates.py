"""For every IIb, II and Ib template: the peak AB magnitude at 10 pc in four rest-frame bands, with the class offset and
template correction applied as the model uses them, and the phase of each peak. Backs the comparison of SN 2011fu with
the other IIb templates in docs/pilot/pilot-results.md. Run from the repository root as
`PYTHONPATH=src python docs/pilot/analysis/iib_templates.py` (it needs the sncosmo templates, not runs/pilot).
"""
import sys, warnings
import numpy as np, sncosmo
sys.path.insert(0, "src")
from ztf_iv_forecasts import sources_cc as sc
warnings.simplefilter("ignore")
def band_peak(src, lo, hi):
    """Peak AB mag (at 10 pc, default amplitude) in a top-hat rest-frame band lo..hi Angstrom, and its phase."""
    wave = np.linspace(lo, hi, 60)
    ph = np.linspace(src.minphase(), src.maxphase(), 400)
    f = src.flux(ph, wave)  # erg/s/cm2/A
    fnu = np.trapezoid(f * wave[None, :], wave, axis=1) / np.trapezoid(2.998e18 / wave, wave)
    fnu = np.clip(fnu, 1e-300, None)
    m = -2.5 * np.log10(fnu) - 48.6
    k = np.argmin(m)
    return m[k], ph[k]
for cls in ["IIb", "II", "Ib"]:
    names = sc.templates_for_class(cls)
    cal = sc.calibrate_class(cls)
    native = np.array([sc.native_peak_mag(n) for n in names])
    print(f"\n{cls}: offset {cal.offset:.2f} smear {cal.smear:.2f} matched {cal.matched}; target {sc.LF_TARGETS[cls]}")
    print(f"{'i':>2} {'name':22} {'R_vega':>7} {'R+off':>7} {'minph':>6} {'maxph':>6} {'minw':>6} | rest 2000-2600  2700-3400  3300-4000  4000-5000 (AB at 10pc, +offset) and phase of peak")
    for i, n in enumerate(names):
        s = sc._template_source(n)
        corr = sc.TEMPLATE_MAG_CORRECTION.get(n, 0.0) + cal.offset
        out = []
        for lo, hi in [(2000, 2600), (2700, 3400), (3300, 4000), (4000, 5000)]:
            m, p = band_peak(s, max(lo, s.minwave()), hi)
            out.append(f"{m + corr:7.2f}@{p:5.1f}")
        print(f"{i:>2} {n:22} {native[i]:7.2f} {native[i]+cal.offset:7.2f} {s.minphase():6.1f} {s.maxphase():6.1f} {s.minwave():6.0f} | " + "  ".join(out))
