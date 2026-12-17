"""Grouped bar plot of chi2/ndof (no reweighting / reweighting / reweighting + ttbar subtraction)
for the reweighting-DNN input variables, one plot per region.
Input: CSV from extract_chi2_from_svg.py.
Usage: python plot_chi2_comparison_bars.py chi2_comparison.csv <defaults_module.py> <outdir> [btag|mass]
"""
import sys, os, importlib.util
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

csv, defaults, outdir = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("defaults", defaults)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def plot_name(coll, var):
    if coll == "events":
        return f"events_{var}"
    if ":" in coll:
        c, idx = coll.split(":")
        return f"{c}_{var}_{idx}"
    return f"{coll}_{var}"

# additional (non-input) variables appended at the bottom of each plot
EXTRA_VARS = [
    "events_sig_bkg_dnn_score_VBFvsBKG",
    "events_sig_bkg_dnn_score_ggFvsBKG",
]

inputs = [plot_name(*v) for v in mod.dnn_input_variables.values()] + EXTRA_VARS
d = pd.read_csv(csv)
missing = sorted(set(inputs) - set(d["var"]))
if missing:
    print("WARNING: input variables without plots:", missing)
inputs = [v for v in inputs if v in set(d["var"])]

methods = [("noRW", "No reweighting", "gray"),
           ("RW", "Reweighting w/o ttbar subtraction", "red"),
           ("RW_ttsub", "Reweighting with ttbar subtraction", "darkorange")]
# the control region is C with the btag (TXbb) morphing direction (default, trained A -> C), B with the mass one
direction = sys.argv[4] if len(sys.argv) > 4 else "btag"
if direction not in ("btag", "mass"):
    sys.exit(f"unknown morphing direction {direction!r}, use btag or mass")
region_label = {"CR": f"Control region ({'C' if direction == 'btag' else 'B'})",
                "SR": "Signal region (D)", "TTBar": "ttbar region (E)"}

# linear y-axis; bars above Y_CAP_QUANTILE of all values in a region are clipped and their value written on top
Y_CAP_QUANTILE = 0.95

os.makedirs(outdir, exist_ok=True)
for region in ["CR", "SR", "TTBar"]:
    g = d[d.region == region].set_index("var").loc[inputs]
    n = len(inputs); x = np.arange(n); w = 0.27
    allvals = np.concatenate([g[f"{m}_chi2"].values for m, _, _ in methods if f"{m}_chi2" in g])
    allvals = allvals[np.isfinite(allvals)]
    ymax = np.ceil(max(1.5, 1.1 * np.quantile(allvals, Y_CAP_QUANTILE)))
    fig, ax = plt.subplots(figsize=(18, 7))
    for k, (m, lab, col) in enumerate(methods):
        if f"{m}_chi2" not in g or g[f"{m}_chi2"].isna().all():
            continue
        vals = g[f"{m}_chi2"].values
        med = np.nanmedian(vals)
        xk = x + (k - 1) * w
        ax.bar(xk, np.minimum(vals, ymax), width=w * 0.92, color=col,
               label=f"{lab} (median {med:.2f})")
        for xi, v in zip(xk, vals):
            if v > ymax:
                ax.text(xi, ymax * 0.99, f"{v:.0f}", rotation=90, ha="center", va="top",
                        fontsize=8, color="white", fontweight="bold")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    n_extra = sum(v in EXTRA_VARS for v in inputs)
    if n_extra:
        ax.axvline(n - n_extra - 0.5, color="black", lw=0.8)
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks(x); ax.set_xticklabels(inputs, rotation=60, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_ylabel(r"$\chi^2$/ndof")
    ax.set_title(rf"$\chi^2$/ndof of reweighting input variables and DNN scores — {region_label[region]}"
                 + f"  (bars above {ymax:g} clipped, value printed)", fontsize=12, pad=30)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=10, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"chi2_comparison_{region}.{ext}"), dpi=150)
    plt.close(fig)
    print(region, "saved, y max", ymax)
