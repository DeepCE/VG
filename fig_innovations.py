"""Generate Figure 2: innovations time series + histogram for PUN and PJM."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde
import os

from preprocessing import preprocess
from innovations import compute_innovations, ALPHA_TCN

OUT = os.path.join(os.path.dirname(__file__), "..", "results")

MARKETS = ["PUN", "PJM"]
COLORS  = {"PUN": "steelblue", "PJM": "firebrick"}
LABELS  = {"PUN": "PUN (Italy)", "PJM": "PJM West Hub (US)"}

fig = plt.figure(figsize=(13, 6))
gs  = gridspec.GridSpec(2, 2, figure=fig,
                        hspace=0.42, wspace=0.28,
                        left=0.07, right=0.97,
                        top=0.93, bottom=0.10)

for row, key in enumerate(MARKETS):
    data     = preprocess(key)
    eps      = compute_innovations(data["detrended"], ALPHA_TCN[key])
    eps_vals = eps.values
    dates    = eps.index
    color    = COLORS[key]

    s    = pd.Series(eps_vals)
    std  = s.std()
    skew = s.skew()
    kurt = s.kurt() + 3      # Pearson kurtosis

    # --- Left panel: time series ---
    ax_ts = fig.add_subplot(gs[row, 0])
    ax_ts.plot(dates, eps_vals, color=color, lw=0.6, alpha=0.85)
    ax_ts.axhline(0, color="black", lw=0.6, ls="--", alpha=0.4)
    ax_ts.set_ylabel(r"$\varepsilon_t$", fontsize=10)
    ax_ts.set_title(f"{LABELS[key]}", fontsize=10, fontweight="bold")
    ax_ts.tick_params(labelsize=8)
    ax_ts.grid(True, alpha=0.25)
    # Annotate moments
    ax_ts.text(0.02, 0.96,
               f"std={std:.4f}  skew={skew:.3f}  kurt={kurt:.2f}",
               transform=ax_ts.transAxes, fontsize=7.5,
               va="top", ha="left",
               bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

    # --- Right panel: histogram + KDE ---
    ax_h = fig.add_subplot(gs[row, 1])
    # Histogram
    ax_h.hist(eps_vals, bins=60, density=True, color=color,
              alpha=0.35, edgecolor="none")
    # KDE
    kde = gaussian_kde(eps_vals, bw_method="silverman")
    x   = np.linspace(eps_vals.min() * 1.05, eps_vals.max() * 1.05, 400)
    ax_h.plot(x, kde(x), color=color, lw=1.8)
    # Normal reference
    from scipy.stats import norm
    x_n = np.linspace(eps_vals.min() * 1.05, eps_vals.max() * 1.05, 400)
    ax_h.plot(x_n, norm.pdf(x_n, 0, std), "k--", lw=0.9,
              alpha=0.55, label=r"$\mathcal{N}(0,\sigma^2)$")
    ax_h.set_xlabel(r"$\varepsilon_t$", fontsize=10)
    ax_h.set_ylabel("Density", fontsize=10)
    ax_h.set_title(f"{LABELS[key]} — distribution", fontsize=10,
                   fontweight="bold")
    ax_h.tick_params(labelsize=8)
    ax_h.legend(fontsize=7.5)
    ax_h.grid(True, alpha=0.25)

fig.suptitle(r"AR(1) innovations $\varepsilon_t$ — PUN and PJM",
             fontsize=11, y=0.98)

path = os.path.join(OUT, "fig2_innovations.pdf")
plt.savefig(path, dpi=200, bbox_inches="tight")
path_png = os.path.join(OUT, "fig2_innovations.png")
plt.savefig(path_png, dpi=180, bbox_inches="tight")
plt.close()
print(f"Saved: {path}")
print(f"Saved: {path_png}")
