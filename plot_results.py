#!/usr/bin/env python3
"""
plot_results.py -- visualise the output of reactor_mc (C++ Monte Carlo).

Usage:  python3 plot_results.py [data_dir=.] [--show]
Needs:  numpy, pandas, matplotlib
Writes: fig1_distributions.png ... fig5_tracks3d.png into data_dir
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

args = [a for a in sys.argv[1:] if not a.startswith("--")]
SHOW = "--show" in sys.argv
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path(args[0]) if args else Path(".")
COL = {"absorbed": "tab:red", "fission": "tab:green", "leaked": "tab:blue"}

hist = pd.read_csv(D / "histories_baseline.csv")
sw = pd.read_csv(D / "sweeps.csv")
tracks = pd.read_csv(D / "tracks.csv")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(D / name, dpi=150)
    print("saved", D / name)


# ---------------------------------------------------------------------------
# Fig 1: baseline distributions of path length / lifetime / scatters, by fate
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
bins_p = np.logspace(-1, np.log10(hist.path_cm.max()), 70)
for fate, g in hist.groupby("fate"):
    ax[0].hist(g.path_cm, bins=bins_p, histtype="step", lw=1.8,
               color=COL[fate], label=f"{fate} ({len(g)/len(hist):.1%})")
    ax[1].hist(g.lifetime_s * 1e3, bins=bins_p / 2.2e5 * 1e3, histtype="step",
               lw=1.8, color=COL[fate], label=fate)
    ax[2].hist(g.n_scatter, bins=np.arange(0, hist.n_scatter.quantile(.995) + 2),
               histtype="step", lw=1.8, color=COL[fate], label=fate)
ax[0].set(xscale="log", yscale="log", xlabel="path length [cm]", ylabel="neutrons",
          title="Path length")
ax[1].set(xscale="log", yscale="log", xlabel="lifetime [ms]", title="Lifetime")
ax[2].set(yscale="log", xlabel="number of scatterings", title="Scatterings")
ax[0].legend()
ax[0].axvline(hist.path_cm.mean(), color="k", ls="--", lw=1)
ax[1].axvline(hist.lifetime_s.mean() * 1e3, color="k", ls="--", lw=1,
              label="mean")
ax[1].legend()
fig.suptitle("Baseline: P_s=0.8, P_a=0.1, P_f=0.1", y=1.02)
save(fig, "fig1_distributions.png")

# ---------------------------------------------------------------------------
# Fig 2-4: one-parameter sweeps (absorption, fission, scattering)
# ---------------------------------------------------------------------------
def sweep_figure(name, xcol, xlabel, fname, title):
    d = sw[sw.sweep == name].sort_values(xcol)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))

    ax[0].errorbar(d[xcol], d.mean_path_cm, yerr=d.se_path_cm, fmt="o-",
                   capsize=3, label="Monte Carlo (finite core)")
    ax[0].plot(d[xcol], d.theory_path_inf_cm.replace(np.inf, np.nan), "k--",
               label="infinite medium  1/(Σt(P_a+P_f))")
    ax[0].set(xlabel=xlabel, ylabel="mean path length [cm]", title="Path length",
              yscale="log")
    ax[0].legend(fontsize=8)

    ax[1].errorbar(d[xcol], d.mean_lifetime_s * 1e3, yerr=d.se_lifetime_s * 1e3,
                   fmt="o-", color="tab:orange", capsize=3, label="Monte Carlo")
    ax[1].plot(d[xcol], d.theory_lifetime_inf_s.replace(np.inf, np.nan) * 1e3,
               "k--", label="infinite medium")
    ax[1].set(xlabel=xlabel, ylabel="mean lifetime [ms]", title="Lifetime",
              yscale="log")
    ax[1].legend(fontsize=8)

    ax[2].stackplot(d[xcol], d.frac_absorbed, d.frac_fission, d.frac_leaked,
                    labels=["absorbed", "fission", "leaked"],
                    colors=[COL["absorbed"], COL["fission"], COL["leaked"]],
                    alpha=0.8)
    ax[2].set(xlabel=xlabel, ylabel="fraction of neutrons", title="Fate",
              ylim=(0, 1), xlim=(d[xcol].min(), d[xcol].max()))
    ax[2].legend(loc="center right", fontsize=8)

    ax[3].errorbar(d[xcol], d.k_eff, yerr=d.se_k_eff, fmt="s-", color="tab:purple",
                   capsize=3)
    ax[3].axhline(1.0, color="k", ls=":", lw=1)
    ax[3].set(xlabel=xlabel, ylabel="k (neutrons/source neutron)",
              title="Multiplication factor")
    fig.suptitle(title, y=1.02)
    save(fig, fname)


sweep_figure("absorption", "p_a", "absorption probability P_a", "fig2_sweep_absorption.png",
             "Effect of absorption probability (P_f = 0.10, P_s = 0.90 − P_a)")
sweep_figure("fission", "p_f", "fission probability P_f", "fig3_sweep_fission.png",
             "Effect of fission probability (P_a = 0.10, P_s = 0.90 − P_f)")
sweep_figure("scattering", "p_s", "scattering probability P_s", "fig4_sweep_scattering.png",
             "Effect of scattering probability (P_a = P_f = (1 − P_s)/2)")

# ---------------------------------------------------------------------------
# Fig 5: 2D maps over (P_a, P_f)
# ---------------------------------------------------------------------------
g = sw[sw.sweep == "grid"]
pa_vals = np.sort(g.p_a.unique())
pf_vals = np.sort(g.p_f.unique())


def grid(col):
    Z = np.full((len(pf_vals), len(pa_vals)), np.nan)
    for _, r in g.iterrows():
        Z[np.searchsorted(pf_vals, r.p_f), np.searchsorted(pa_vals, r.p_a)] = r[col]
    return Z


fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
for a, col, scale, lab, cmap in [
    (ax[0], "mean_path_cm", 1, "mean path length [cm]", "viridis"),
    (ax[1], "mean_lifetime_s", 1e3, "mean lifetime [ms]", "magma"),
    (ax[2], "k_eff", 1, "k (single generation)", "coolwarm"),
]:
    Z = grid(col) * scale
    kw = dict(cmap=cmap, shading="nearest")
    if col == "k_eff":
        kw.update(norm=matplotlib.colors.TwoSlopeNorm(1.0, vmin=min(np.nanmin(Z), 0.5),
                                                      vmax=max(np.nanmax(Z), 1.5)))
    m = a.pcolormesh(pa_vals, pf_vals, Z, **kw)
    fig.colorbar(m, ax=a, label=lab)
    if col == "k_eff":
        a.contour(pa_vals, pf_vals, Z, levels=[1.0], colors="k", linewidths=2)
    a.set(xlabel="absorption probability P_a", ylabel="fission probability P_f",
          title=lab)
fig.suptitle("Joint influence of P_a and P_f (P_s = 1 − P_a − P_f);  black line: k = 1", y=1.02)
save(fig, "fig5_grid_maps.png")

# ---------------------------------------------------------------------------
# Fig 6: 3D trajectories inside the cylindrical core
# ---------------------------------------------------------------------------
R, H = 50.0, 100.0
fig = plt.figure(figsize=(7.5, 7))
ax = fig.add_subplot(111, projection="3d")
th = np.linspace(0, 2 * np.pi, 80)
for z in (-H / 2, H / 2):
    ax.plot(R * np.cos(th), R * np.sin(th), z, color="gray", lw=0.8)
for t in np.linspace(0, 2 * np.pi, 8, endpoint=False):
    ax.plot([R * np.cos(t)] * 2, [R * np.sin(t)] * 2, [-H / 2, H / 2], color="gray", lw=0.5)
for nid, t in tracks.groupby("id"):
    ax.plot(t.x, t.y, t.z, lw=0.9, alpha=0.85)
    ax.scatter(t.x.iloc[0], t.y.iloc[0], t.z.iloc[0], s=12, color="k")
ax.set(xlabel="x [cm]", ylabel="y [cm]", zlabel="z [cm]",
       title="Sample neutron trajectories (dots = birth points)")
save(fig, "fig6_tracks3d.png")

if SHOW:
    plt.show()