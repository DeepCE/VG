"""
Figure 3: NVG illustration with backward features.
Shows a short window of innovations with NVG edges drawn,
highlighting backward edges of the current (last) node.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import os

from preprocessing import preprocess
from innovations import compute_innovations, ALPHA_TCN
from visibility_graph import build_nvg

OUT = os.path.join(os.path.dirname(__file__), "..", "results")

# --- Extract a representative window from PJM ---
data     = preprocess("PJM")
eps      = compute_innovations(data["detrended"], ALPHA_TCN["PJM"])
eps_vals = eps.values

# Find a window where d_t^- >= 3 and ell_t^- > d_t^- (illustrative asymmetry)
W = 18
best_start = 0
best_score = -1
for s in range(0, len(eps_vals) - W, 1):
    win = eps_vals[s:s+W]
    G_tmp = build_nvg(win)
    i_last = W - 1
    bwd = [(j, i_last) for j in range(W) if G_tmp.has_edge(j, i_last) and j < i_last]
    if len(bwd) < 3:
        continue
    dists = [i_last - j for (j, _) in bwd]
    deg   = len(bwd)
    mx    = max(dists)
    if mx <= deg:
        continue
    # Score: reward large gap between ell and deg, and visual range
    score = (mx - deg) + 0.3 * (win.max() - win.min())
    if score > best_score:
        best_score = score
        best_start = s

window = eps_vals[best_start: best_start + W]
n      = len(window)

# Build NVG on window
G = build_nvg(window)

# Compute backward features of LAST node (index n-1)
i_curr = n - 1
bwd_edges = [(j, i_curr) for j in range(n) if G.has_edge(j, i_curr) and j < i_curr]
bwd_deg   = len(bwd_edges)
bwd_dists = [i_curr - j for (j, _) in bwd_edges]
max_bwd   = max(bwd_dists) if bwd_dists else 0

# --- Plot ---
fig, ax = plt.subplots(1, 1, figsize=(10, 4.5))
x  = np.arange(n)
y  = window

# Draw all NVG edges as arcs
for (u, v) in G.edges():
    xu, xv = u, v
    yu, yv = y[u], y[v]
    # arc height proportional to temporal distance
    d = abs(xv - xu)
    # draw as bezier-like arc below bars
    mid_x = (xu + xv) / 2
    arc_y = min(yu, yv) - 0.02 * d
    t  = np.linspace(0, 1, 40)
    bx = (1-t)**2 * xu + 2*(1-t)*t * mid_x + t**2 * xv
    by = (1-t)**2 * yu + 2*(1-t)*t * arc_y  + t**2 * yv
    is_bwd_curr = (u in [j for (j,_) in bwd_edges] and v == i_curr) or \
                  (v in [j for (j,_) in bwd_edges] and u == i_curr)
    if is_bwd_curr:
        ax.plot(bx, by, color="firebrick", lw=1.8, alpha=0.85, zorder=4)
    else:
        ax.plot(bx, by, color="steelblue", lw=0.7, alpha=0.35, zorder=2)

# Draw bars (time series)
ax.bar(x[:-1], window[:-1], color="steelblue", alpha=0.55,
       width=0.6, zorder=3)
ax.bar(x[-1:], window[-1:], color="firebrick", alpha=0.75,
       width=0.6, zorder=3, label=f"Current node ($t$)")

# Annotate backward features — box placed in upper-right, arrow to current node
ax.annotate(
    f"$d_t^- = {bwd_deg}$\n$\\ell_t^- = {max_bwd}$",
    xy=(i_curr, window[i_curr]),
    xytext=(i_curr - 3.5, window.max() * 0.75),
    fontsize=9,
    color="firebrick",
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="firebrick", alpha=0.85),
    arrowprops=dict(arrowstyle="->", color="firebrick", lw=1.0)
)

# Mark max backward edge
if bwd_edges:
    j_max = bwd_edges[np.argmax(bwd_dists)][0]
    ax.annotate("", xy=(j_max, window[j_max]),
                xytext=(i_curr, window[i_curr]),
                arrowprops=dict(arrowstyle="<->",
                                color="darkred", lw=1.2,
                                connectionstyle="arc3,rad=-0.25"))

ax.axhline(0, color="gray", lw=0.6, ls="--", alpha=0.4)
ax.set_xlabel("Time index", fontsize=10)
ax.set_ylabel(r"$\varepsilon_t$", fontsize=10)
ax.set_title("Natural Visibility Graph — backward features", fontsize=10)
ax.tick_params(labelsize=8)
ax.grid(True, alpha=0.2)

# Custom legend
patch_all  = mpatches.Patch(color="steelblue", alpha=0.5, label="NVG edges (other nodes)")
patch_bwd  = mpatches.Patch(color="firebrick", alpha=0.7, label=f"Backward edges of current node")
ax.legend(handles=[patch_all, patch_bwd], fontsize=7, loc="lower left")


plt.tight_layout()
path_pdf = os.path.join(OUT, "fig3_nvg_illustration.pdf")
path_png = os.path.join(OUT, "fig3_nvg_illustration.png")
plt.savefig(path_pdf, dpi=200, bbox_inches="tight")
plt.savefig(path_png, dpi=180, bbox_inches="tight")
plt.close()
print(f"Saved: {path_pdf}")
print(f"Saved: {path_png}")
