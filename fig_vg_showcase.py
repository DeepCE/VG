"""
Figure 7: Natural Visibility Graph — geometric meaning.
Two panels per market (arc visualization on a representative window).
Left panel : arc visualization coloured by temporal distance.
Right panel: full-window NVG drawn as network (spring layout),
             nodes coloured by innovation value, sized by degree.
Layout: 2 rows (PUN, PJM) × 2 columns (arcs | network).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import networkx as nx
import os

from preprocessing import preprocess
from innovations import compute_innovations, ALPHA_TCN
from visibility_graph import build_nvg

OUT = os.path.join(os.path.dirname(__file__), "..", "results")

# ── Window selection ────────────────────────────────────────────────────────
W = 80   # window length for arc panel

def pick_window(eps_vals, w=W):
    """Return start index of the most visually interesting window:
    highest range but at least one clear spike."""
    best_s, best_score = 0, 0
    for s in range(0, len(eps_vals) - w, 5):
        seg = eps_vals[s:s+w]
        rng = seg.max() - seg.min()
        # bonus for having at least one value > 2 std
        spike_bonus = np.sum(np.abs(seg) > 2 * seg.std())
        score = rng + 0.4 * spike_bonus
        if score > best_score:
            best_score = score
            best_s = s
    return best_s


# ── Colour helpers ───────────────────────────────────────────────────────────
def arc_color(dist, max_dist, cmap_name="plasma"):
    cmap = cm.get_cmap(cmap_name)
    return cmap(0.15 + 0.75 * dist / max_dist)

def draw_arc(ax, xu, yu, xv, yv, dist, max_dist, alpha=0.55, lw=None):
    """Draw a quadratic Bezier arc between two bar-tops."""
    if lw is None:
        lw = 0.3 + 0.9 * dist / max_dist
    t   = np.linspace(0, 1, 60)
    mid_x = (xu + xv) / 2
    # Control point: slightly below the minimum of the two endpoints
    sag   = 0.06 * dist
    cy    = min(yu, yv) - sag
    bx = (1-t)**2 * xu + 2*(1-t)*t * mid_x + t**2 * xv
    by = (1-t)**2 * yu + 2*(1-t)*t * cy    + t**2 * yv
    color = arc_color(dist, max_dist)
    ax.plot(bx, by, color=color, lw=lw, alpha=alpha, zorder=2, solid_capstyle="round")


# ── Main figure ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 9),
                         gridspec_kw={"wspace": 0.35, "hspace": 0.42})

title_map  = {"PUN": "PUN (Italy)", "PJM": "PJM West Hub (US)"}
market_color = {"PUN": "#2166ac", "PJM": "#d6604d"}

for row, key in enumerate(["PUN", "PJM"]):
    alpha_ar = ALPHA_TCN[key]
    data     = preprocess(key)
    eps      = compute_innovations(data["detrended"], alpha_ar)
    ev       = eps.values
    n        = len(ev)

    s0   = pick_window(ev, W)
    win  = ev[s0 : s0 + W]
    nw   = len(win)
    G    = build_nvg(win)
    x    = np.arange(nw)

    # ── Left panel: arc visualization ────────────────────────────────────
    ax = axes[row, 0]

    max_dist = max((abs(v - u) for u, v in G.edges()), default=1)

    # Draw arcs (shorter ones last so they appear on top)
    edges_sorted = sorted(G.edges(), key=lambda e: abs(e[1]-e[0]), reverse=True)
    for (u, v) in edges_sorted:
        dist = abs(v - u)
        draw_arc(ax, u, win[u], v, win[v], dist, max_dist, alpha=0.45)

    # Bars coloured by innovation sign
    bar_colors = [market_color[key] if val >= 0 else "#999999" for val in win]
    ax.bar(x, win, color=bar_colors, alpha=0.70, width=0.65, zorder=3)
    ax.axhline(0, color="black", lw=0.6, alpha=0.4)

    # Colour bar for arc distances
    sm = cm.ScalarMappable(
        cmap=cm.get_cmap("plasma"),
        norm=mcolors.Normalize(vmin=1, vmax=max_dist))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.030, pad=0.03)
    cbar.set_label("Temporal distance", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.set_xlabel("Time step", fontsize=9)
    ax.set_ylabel(r"$\varepsilon_t$", fontsize=10)
    ax.set_title(f"{title_map[key]}\nNVG arcs coloured by temporal distance",
                 fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.18, axis="y")

    # ── Right panel: network layout ───────────────────────────────────────
    ax2 = axes[row, 1]

    # Use the same window graph
    degrees   = dict(G.degree())
    node_vals = win            # innovation values for colour

    vmin, vmax = win.min(), win.max()
    cmap_net   = cm.get_cmap("RdBu_r")
    norm_net   = mcolors.TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)
    node_colors = [cmap_net(norm_net(win[i])) for i in range(nw)]
    node_sizes  = [20 + 110 * (degrees[i] / max(degrees.values())) for i in range(nw)]

    # Layout: use kamada_kawai for cleaner structure
    pos = nx.kamada_kawai_layout(G, weight=None)

    nx.draw_networkx_edges(G, pos, ax=ax2, alpha=0.10,
                           edge_color="gray", width=0.5)
    sc = nx.draw_networkx_nodes(G, pos, ax=ax2,
                                node_color=node_colors,
                                node_size=node_sizes,
                                alpha=0.92)

    # Colorbar for node values
    sm2 = cm.ScalarMappable(cmap=cmap_net, norm=norm_net)
    sm2.set_array([])
    cbar2 = fig.colorbar(sm2, ax=ax2, fraction=0.030, pad=0.03)
    cbar2.set_label(r"$\varepsilon_t$ value", fontsize=8)
    cbar2.ax.tick_params(labelsize=7)

    ax2.set_title(f"{title_map[key]}\nNVG network — node size $\\propto$ degree,\n"
                  r"colour $\propto$ $\varepsilon_t$",
                  fontsize=9)
    ax2.axis("off")



path_pdf = os.path.join(OUT, "fig7_vg_showcase.pdf")
path_png = os.path.join(OUT, "fig7_vg_showcase.png")
plt.savefig(path_pdf, dpi=200, bbox_inches="tight")
plt.savefig(path_png, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {path_pdf}")
print(f"Saved: {path_png}")
