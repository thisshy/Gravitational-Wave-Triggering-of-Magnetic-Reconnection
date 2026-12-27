"""Summarize equal-magnetic-energy release times for the selected paired MHD run."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results" / "selected_energy_release"
source = json.loads((FOLDER / "history.json").read_text())
rows = source["rows"]
t = np.array([row["time_s"] for row in rows])
energy = np.array([[row["branches"][i]["released_magnetic_energy_J"]
                    for row in rows] for i in range(2)])
width = np.array([[row["branches"][i]["flux_halfwidth_over_delta10"]
                   for row in rows] for i in range(2)])
power = np.gradient(energy, t, axis=1, edge_order=2)


def first_crossing(y, level):
    index = np.flatnonzero(y >= level)
    if not len(index):
        return None
    j = int(index[0])
    return float(np.interp(level, y[j - 1:j + 1], t[j - 1:j + 1])) if j else float(t[0])


crossings = []
for level in source["thresholds_J"]:
    control = first_crossing(energy[0], level)
    gw = first_crossing(energy[1], level)
    crossings.append(dict(released_energy_J=level, control_time_s=control,
                          GW_time_s=gw, advance_s=control - gw if control is not None and gw is not None else None))
early_control_power = float(np.median(power[0, :5]))
power_threshold = 2 * early_control_power
power_times = [first_crossing(power[i], power_threshold) for i in range(2)]
power_onset = dict(definition="First magnetic-energy-loss power reaching twice the early control rate",
                   early_control_power_W=early_control_power, threshold_W=power_threshold,
                   control_time_s=power_times[0], GW_time_s=power_times[1],
                   advance_s=power_times[0] - power_times[1] if all(v is not None for v in power_times) else None)
summary = dict(source=source["source"], coherent_guide_length_m=1e8,
               reference="Magnetic energy of each branch at nonlinear matching",
               last_time_s=float(t[-1]), final_release_J=dict(control=float(energy[0, -1]), GW=float(energy[1, -1])),
               final_width_over_delta10=dict(control=float(width[0, -1]), GW=float(width[1, -1])),
               crossings=crossings, power_onset=power_onset)
(FOLDER / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

plt.rcParams.update({"axes.labelsize": 16, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 11.5})
fig, ax = plt.subplots(figsize=(7, 4))
x = (t - t[0]) / 3600
ax.plot(x, energy[1] / 1e9, color="#1F6096", lw=2.35,
        label=r"GW, $\epsilon=-1$")
ax.plot(x, energy[0] / 1e9, color="#B65D35", lw=2.0, ls=(0, (5, 2.2)),
        label="No GW")
ax.fill_between(x, energy[0] / 1e9, energy[1] / 1e9,
                where=energy[1] > energy[0], color="#1F6096", alpha=.11, lw=0)
for event in crossings:
    if event["advance_s"] is None:
        continue
    level = event["released_energy_J"] / 1e9
    xg = (event["GW_time_s"] - t[0]) / 3600
    xc = (event["control_time_s"] - t[0]) / 3600
    ax.plot([xg, xc], [level, level], color="#455468", lw=.8, alpha=.65)
    ax.scatter([xg, xc], [level, level], s=27,
               c=["#1F6096", "#B65D35"], zorder=4)
    ax.annotate(f"{event['advance_s'] / 60:.1f} min", (xc, level),
                xytext=(12, 0), textcoords="offset points", ha="left",
                va="center", fontsize=11.5, color="#27364B")
ax.set_xlabel("Time after continuation checkpoint (h)")
ax.set_ylabel("Magnetic energy released (GJ)")
ax.set_xlim(0, x[-1] + .18)
ax.set_ylim(bottom=0)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(top=False, right=False)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(ROOT / "figures" / "selected_energy_release.png", dpi=320, facecolor="white")
plt.close(fig)
