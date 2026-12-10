"""Per core-collapse class: the shares of the marginalised (y) and direct (x) bright rates beyond 2, 2.5 and 3 r.m.s. of
the class luminosity function, their median M_R and source redshift, and the templates that carry them. Backs the
luminosity-tail table of docs/pilot/pilot-results.md (the "marginalised (y)" lines). Run from the repository root as
`PYTHONPATH=src python docs/pilot/analysis/lf_tail.py`, with the pilot's reduced tables in runs/pilot.
"""
import glob
import warnings

import numpy as np

from ztf_iv_forecasts import pilot_report as pr
from ztf_iv_forecasts import sources_cc as sc
from ztf_iv_forecasts.reduced_io import load_reduced

warnings.simplefilter("ignore")
cols = ["sn_class","seed","z_source","z_lens","num_images","mu_total","template_index","host_av","mag_shift","weight","peak_mag_g","peak_mag_r","peak_mag_i","kept","failed"]
df = load_reduced(sorted(glob.glob("runs/pilot/*_reduced.parquet")), columns=cols)
pool = df.loc[(df.num_images > 0) & np.isfinite(df.mu_total) & (df.mu_total > 0), "mu_total"].to_numpy()
S = pr.magnification_survival(pool)
df["p"] = pr.marginalised_bright_probability(df, S)
df["y"] = df.weight * df.p
df["x"] = np.where(df.kept & pr._bright(df), df.weight, 0.0)


def wq(v, w, q):
    o = np.argsort(v)
    c = np.cumsum(w[o]) / w.sum()
    return np.interp(q, c, v[o])


for cls in sc.CC_CLASSES:
    d = df[df.sn_class == cls]
    names = sc.templates_for_class(cls)
    cal = sc.calibrate_class(cls)
    native = np.array([sc.native_peak_mag(n) for n in names])
    corr = np.array([sc.TEMPLATE_MAG_CORRECTION.get(n, 0.0) for n in names])
    idx = d.template_index.to_numpy().astype(int)
    # smear draw = mag_shift - (class offset + template correction); check by its distribution over all rows
    smear = d.mag_shift.to_numpy() - cal.offset - corr[idx]
    nsig = smear / cal.smear if cal.smear > 0 else np.zeros_like(smear)
    MR = native[idx] - corr[idx] + d.mag_shift.to_numpy() + sc.R_EXTINCTION_COEFF * d.host_av.to_numpy()   # peak R (Vega) after host dust
    tgt_mean, tgt_rms = sc.LF_TARGETS[cls]
    zLF = (MR - tgt_mean) / tgt_rms
    y = d.y.to_numpy()
    x = d.x.to_numpy()
    w = d.weight.to_numpy()
    print(f"\n== {cls}: {len(names)} templates, smear {cal.smear:.2f}; all rows: smear/sigma mean {nsig.mean():+.2f} std {nsig.std():.2f}; M_R mean {MR.mean():.2f} rms {MR.std():.2f} (target {tgt_mean}, {tgt_rms})")
    for lab, ww in [("marginalised (y)", y), ("direct bright (x)", x)]:
        if ww.sum() <= 0:
            continue
        print(f"  {lab}: weighted M_R quantiles 16/50/84%: {wq(MR, ww, 0.16):.2f} {wq(MR, ww, 0.5):.2f} {wq(MR, ww, 0.84):.2f};"
              f" share with class-LF deviation beyond -2 sigma: {ww[zLF < -2].sum()/ww.sum():.2f}, beyond -2.5: {ww[zLF < -2.5].sum()/ww.sum():.2f}, beyond -3: {ww[zLF < -3].sum()/ww.sum():.2f};"
              f" weighted z_source 16/50/84%: {wq(d.z_source.to_numpy(), ww, 0.16):.2f} {wq(d.z_source.to_numpy(), ww, 0.5):.2f} {wq(d.z_source.to_numpy(), ww, 0.84):.2f}")
        sh = np.bincount(idx, weights=ww, minlength=len(names)) / ww.sum()
        top = np.argsort(sh)[::-1][:3]
        print("    template shares: " + ", ".join(f"{names[k]} {sh[k]:.2f}" for k in top))
    print(f"  unweighted share of rows beyond -2 sigma of the class LF: {(zLF < -2).mean():.4f}, -2.5: {(zLF < -2.5).mean():.4f}, -3: {(zLF < -3).mean():.5f}")
# SN Ia for comparison: which x1, c carry the rate
d = df[df.sn_class == "Ia"]
print("\n== Ia: marginalised weighted z_source 16/50/84%:", [round(wq(d.z_source.to_numpy(), d.y.to_numpy(), q), 2) for q in (0.16, 0.5, 0.84)],
      " direct:", [round(wq(d.z_source.to_numpy(), d.x.to_numpy(), q), 2) for q in (0.16, 0.5, 0.84)])
print("   mu_total of direct bright, weighted 16/50/84%:", [round(wq(d.mu_total.to_numpy()[d.x.to_numpy()>0], d.x.to_numpy()[d.x.to_numpy()>0], q), 1) for q in (0.16, 0.5, 0.84)])
for cls in ["II","IIn","IIb"]:
    d = df[df.sn_class == cls]
    m = d.x.to_numpy() > 0
    print(f"   {cls} mu_total of direct bright, weighted 16/50/84%:", [round(wq(d.mu_total.to_numpy()[m], d.x.to_numpy()[m], q), 1) for q in (0.16, 0.5, 0.84)])
