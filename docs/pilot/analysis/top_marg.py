"""For IIb, Ia, II, IIn and Ib: the summed marginalised (y) and direct (x) bright rate weights of the pilot summary and
the four systems that carry most of each. Backs "one system carries about a third" of the IIb marginalised rate in
docs/pilot/pilot-results.md and pilot-summary.md (the largest IIb y over "sum y"). Run from the repository root as
`PYTHONPATH=src python docs/pilot/analysis/top_marg.py`, with the pilot's reduced tables in runs/pilot.
"""
import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from ztf_iv_forecasts import pilot_report as pr
from ztf_iv_forecasts.reduced_io import load_reduced
files = sorted(glob.glob("runs/pilot/*_reduced.parquet"))
df = load_reduced(files)
print(len(df), df.sn_class.value_counts().to_dict())
pool = df.loc[(df.num_images > 0) & np.isfinite(df.mu_total) & (df.mu_total > 0), "mu_total"].to_numpy()
S = pr.magnification_survival(pool)
print("pool", len(pool), "mu_t", S.mu_t, "P(mu>10)", S(np.array([10.0])), "P(mu>30)", S(np.array([30.0])))
p = pr.marginalised_bright_probability(df, S)
df["p"] = p
df["y"] = df.weight * p
bright = df.kept & pr._bright(df)
df["x"] = np.where(bright, df.weight, 0.0)
cols = [c for c in ["seed","z_source","z_lens","sigma","sigma_v","q","mu_total","num_images","weight","p","y","x","peak_mag_g","peak_mag_r","peak_mag_i","template","template_index","area","mc_area","kept"] if c in df.columns]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for c in ["IIb", "Ia", "II", "IIn", "Ib"]:
    d = df[df.sn_class == c]
    print("\n==", c, "sum y", d.y.sum(), "sum x", d.x.sum(), "ess w(all)", d.weight.sum()**2/(d.weight**2).sum())
    print("top y:"); print(d.nlargest(4, "y")[cols].to_string(float_format=lambda v: f"{v:.4g}"))
    print("top x:"); print(d.nlargest(4, "x")[cols].to_string(float_format=lambda v: f"{v:.4g}"))
    print("weight quantiles", np.quantile(d.weight, [0.5, 0.9, 0.99, 0.999, 1.0]))
