"""Main flare light curves and covariance-aware distance comparison."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures/manuscript_revision_20261013"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(top=False, right=False)


def finish(fig, name):
    fig.savefig(OUT / name, dpi=320, facecolor="white")
    plt.close(fig)


def flare_clock():
    data = np.load(ROOT / "results/coupled_flare_positive_case/lightcurves.npz")
    info = json.loads((ROOT / "results/coupled_flare_positive_case/summary.json").read_text())
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.subplots_adjust(left=.16, right=.98, bottom=.19, top=.96)
    for branch, color, line, label in [("control", "#24699A", "--", "No GW"),
                                      ("GW", "#B65638", "-", "With GW")]:
        ax.plot(data["time_s"] / 3600, data[f"flux_{branch}_W_m2"] / 1e-7,
                color=color, lw=2.0, ls=line, label=label)
        ax.scatter(info[branch]["times"]["B_class_s"] / 3600, 1, s=48,
                   facecolors="white", edgecolors=color, linewidths=1.6, zorder=5)
    first = info["GW"]["times"]["B_class_s"] / 3600
    second = info["control"]["times"]["B_class_s"] / 3600
    ax.axhline(1., color="#53636E", lw=1., ls=(0, (3, 3)))
    ax.text(3.53, 1.045, "B1", color="#31414B", fontsize=10, va="bottom")
    ax.annotate("", xy=(second, 1.60), xytext=(first, 1.60),
                arrowprops={"arrowstyle": "<->", "color": "#31414B", "lw": 1.2})
    ax.text((first + second) / 2, 1.66, "21.75 min", ha="center", va="bottom", fontsize=12)
    ax.set(xlim=(3.5, data["time_s"][-1] / 3600), ylim=(0, 1.85))
    ax.set_xlabel(r"$t-t_i$ (h)")
    ax.set_ylabel(r"$\overline{F}_X/(10^{-7}\,\mathrm{W\,m^{-2}})$")
    ax.legend(frameon=False, loc="upper left", handlelength=2.2)
    clean(ax)
    finish(fig, "Figure02_flare_onset.png")


def distance_law():
    data = np.load(ROOT / "results/universal_response_20261009/flare_distance/B1_distance_units.npz")
    info = json.loads((ROOT / "results/manuscript_revision_20261013/physics_statistics.json").read_text())
    fit = info["statistics"]["fixed_power_fit_100_800"]
    grid = np.geomspace(100, 800, 400)
    shape = (100 / grid) ** 2
    coefficient, error = fit["coefficient_s"], fit["sampling_standard_error_s"]
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.subplots_adjust(left=.16, right=.98, bottom=.19, top=.96)
    ax.fill_between(grid, (coefficient - error) * shape, (coefficient + error) * shape,
                    color="#C6BCDD", alpha=.45, lw=0, zorder=1)
    ax.plot(grid, coefficient * shape, color="#354A61", lw=1.5, ls=(0, (4, 3)),
            label=r"$D_L^{-2}$ fit, 100--800 Mpc", zorder=2)
    distance = data["distance_Mpc"]
    in_fit = (grid[0] <= distance) & (distance <= grid[-1])
    for selection, face, label in [
        (in_fit, "#765AA3", "Phase-averaged estimate"),
        (~in_fit, "white", "Outside fit"),
    ]:
        ax.errorbar(distance[selection], data["mean_B1_advance_s"][selection],
                    yerr=data["standard_error_s"][selection], color="#765AA3",
                    fmt="o", markerfacecolor=face, markeredgewidth=1.5, ms=6.5, lw=1.5, capsize=3.5,
                    label=label, zorder=3)
    ax.axhline(0, color="#899099", lw=.7, zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(data["distance_Mpc"], ["50", "100", "200", "400", "800"])
    ax.set(xlim=(42, 960), ylim=(-10, 166))
    ax.set_xlabel(r"Luminosity distance $D_L$ (Mpc)")
    ax.set_ylabel(r"$\langle\Delta t_{B1}\rangle$ (s)")
    ax.legend(frameon=False, loc="upper right", labelspacing=.6)
    clean(ax)
    finish(fig, "Figure03_flare_distance.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
                         "legend.fontsize": 11.5, "axes.linewidth": 1.,
                         "xtick.direction": "out", "ytick.direction": "out"})
    flare_clock()
    distance_law()
    print(OUT)


if __name__ == "__main__":
    main()
