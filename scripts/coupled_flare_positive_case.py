"""Couple the selected MHD reconnection flux to one near-critical flare reservoir."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import astronomical_unit, mu_0
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nonlinear_sheet import NonlinearSheet

history = json.loads((ROOT / "results/selected_energy_release/history.json").read_text())
case = json.loads((ROOT / "results/nonlinear_interior_reversed/sample_00.json").read_text())
early_rows = case["rows"][:-1]
late_rows = history["rows"]
t_data = np.array([row["time_s"] for row in early_rows + late_rows])
model = NonlinearSheet(N=1201, harmonics=128, n_y=.5)
a = model.result["a_m"]
B_sheet = model.result["B_T"]
L_guide = 1e8
delta = case["metadata"]["reference_inner_width_m"] / a
# The O/X flux barrier is supplied by the original MHD history, then continued.
early_flux = np.array([[row[name]["max_local_reconnected_flux"]
                        for row in early_rows] for name in ("control", "GW")])
late_width = np.array([[row["branches"][i]["flux_halfwidth_over_delta10"]
                        for row in late_rows] for i in (0, 1)])
reconnected_flux = B_sheet * a * L_guide * np.concatenate(
    (early_flux, .5 * (late_width * delta) ** 2), axis=1)

# One declared near-critical active-region configuration, identical for both histories.
B_region = .01
region_length, region_width, region_depth = 5e7, 5e6, 5e6
free_fraction = .2
energy_scale = free_fraction * B_region**2 / (2 * mu_0) * region_length * region_width * region_depth
flux_scale = 1e5
remaining_local_trigger_flux = 3000.
slow_loading = .05
alfven_time = 20.
damping = 1.5
xray_fraction = 1e-3
cooling_time = 120.
fold = 2 / (3 * np.sqrt(3))
area_earth = 4 * np.pi * astronomical_unit**2

# U/E* = x^4/4 - x^2/2 - f*x.  The left equilibrium disappears at f=2/(3 sqrt(3)).
def forcing(index, t):
    local_flux = np.interp(t, t_data, reconnected_flux[index])
    return fold + (local_flux + slow_loading * (t - t_data[0])
                   - remaining_local_trigger_flux) / flux_scale

common_f0 = forcing(0, t_data[0])
initial_x = min(root.real for root in np.roots([1., 0., -1., -common_f0])
                if abs(root.imag) < 1e-10)
time = np.arange(t_data[0], t_data[-1], 1.)
time = np.r_[time, t_data[-1]]


def crossing(y, level):
    indices = np.flatnonzero(y >= level)
    if not len(indices):
        return None
    j = int(indices[0])
    return float(np.interp(level, y[j - 1:j + 1], time[j - 1:j + 1])) if j else float(time[0])


def run(index):
    def rhs(t, state):
        x, velocity, xray_energy, dissipated = state
        heating = energy_scale * damping * velocity**2 / alfven_time
        return [velocity / alfven_time,
                (x - x**3 + forcing(index, t) - damping * velocity) / alfven_time,
                xray_fraction * heating - xray_energy / cooling_time,
                heating]

    solution = solve_ivp(rhs, (time[0], time[-1]), (initial_x, 0., 0., 0.),
                         t_eval=time, max_step=5., rtol=1e-8, atol=1e-9)
    if not solution.success:
        raise RuntimeError(solution.message)
    x, velocity, xray_energy, cumulative_heat = solution.y
    raw_flux = xray_energy / (cooling_time * area_earth)
    # GOES classes are based on one-minute averaged 1--8 Angstrom irradiance.
    integral = np.r_[0., np.cumsum(.5 * (raw_flux[1:] + raw_flux[:-1]) * np.diff(time))]
    lookback = np.maximum(time - 60., time[0])
    flux = (integral - np.interp(lookback, time, integral)) / np.maximum(time - lookback, 1.)
    f = np.array([forcing(index, t) for t in time])
    external_work = -energy_scale * np.sum(.5 * (x[1:] + x[:-1]) * np.diff(f))
    return dict(x=x, flux=flux, forcing=f, external_work_J=float(external_work),
                times=dict(fold_s=crossing(f, fold), eruption_s=crossing(x, 0.),
                           A_class_s=crossing(flux, 1e-8), B_class_s=crossing(flux, 1e-7)),
                peak_flux_W_m2=float(flux.max()),
                total_dissipated_magnetic_energy_J=float(cumulative_heat[-1]))

control, gw = run(0), run(1)
summary = dict(
    interpretation="Conditional two-scale reduced-model positive case, not a 3D MHD flare prediction",
    source=history["source"],
    reconnection_flux_definition="B_sheet*a*L_guide times measured O/X flux barrier; the later barrier is delta^2*w_over_delta^2/2",
    sheet=dict(B_T=B_sheet, a_m=a, guide_length_m=L_guide,
               local_flux_Wb_at_start=dict(control=float(reconnected_flux[0, 0]), GW=float(reconnected_flux[1, 0])),
               local_flux_Wb_at_end=dict(control=float(reconnected_flux[0, -1]), GW=float(reconnected_flux[1, -1]))),
    active_region=dict(B_T=B_region, length_m=region_length, width_m=region_width,
                       depth_m=region_depth, free_energy_fraction=free_fraction,
                       magnetic_free_energy_J=float(energy_scale)),
    reduced_model=dict(potential="U/E*=x^4/4-x^2/2-f*x", critical_f=fold,
                       forcing="f=fcrit+(Phi_rec+Phi_load-Phi_deficit)/Phi_scale",
                       trigger_flux_scale_Wb=flux_scale,
                       initial_trigger_deficit_Wb=remaining_local_trigger_flux,
                       background_loading_Wb_s=slow_loading,
                       alfven_time_s=alfven_time, damping=damping,
                       goes_band_fraction_of_dissipation=xray_fraction,
                       xray_cooling_time_s=cooling_time,
                       common_initial_displacement=initial_x),
    control=dict(times=control["times"], peak_flux_W_m2=control["peak_flux_W_m2"],
                 total_dissipated_magnetic_energy_J=control["total_dissipated_magnetic_energy_J"],
                 external_driving_work_J=control["external_work_J"]),
    GW=dict(times=gw["times"], peak_flux_W_m2=gw["peak_flux_W_m2"],
            total_dissipated_magnetic_energy_J=gw["total_dissipated_magnetic_energy_J"],
            external_driving_work_J=gw["external_work_J"]),
    B_class_advance_s=control["times"]["B_class_s"] - gw["times"]["B_class_s"],
    classification="B1 crossing of trailing 60-s average of an assumed 1--8 Angstrom flux proxy")
folder = ROOT / "results/coupled_flare_positive_case"
folder.mkdir(exist_ok=True)
(folder / "summary.json").write_text(json.dumps(summary, indent=2))
np.savez_compressed(folder / "lightcurves.npz", time_s=time, flux_control_W_m2=control["flux"],
                    flux_GW_W_m2=gw["flux"], displacement_control=control["x"],
                    displacement_GW=gw["x"], local_flux_control_Wb=reconnected_flux[0],
                    local_flux_GW_Wb=reconnected_flux[1], local_time_s=t_data)

plt.rcParams.update({"axes.labelsize": 16, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 11.5})
fig, ax = plt.subplots(figsize=(7, 4))
plot_start = late_rows[0]["time_s"]
shown = time >= plot_start
hours = (time[shown] - plot_start) / 3600
ax.plot(hours, gw["flux"][shown] / 1e-7, color="#1F6096", lw=2.35,
        label=r"GW, $\epsilon=-1$")
ax.plot(hours, control["flux"][shown] / 1e-7, color="#B65D35", lw=2.0,
        ls=(0, (5, 2.2)), label="No GW")
ax.axhline(1., color="#263A50", lw=1.1, ls=(0, (3, 2)))
xg = (gw["times"]["B_class_s"] - plot_start) / 3600
xc = (control["times"]["B_class_s"] - plot_start) / 3600
ax.scatter([xg, xc], [1, 1], s=35, c=["#1F6096", "#B65D35"], zorder=4)
ax.annotate("B1 threshold", (.04, 1), xytext=(0, -8), textcoords="offset points",
            ha="left", va="top", color="#263A50", fontsize=11.5)
ax.annotate(f"{summary['B_class_advance_s']/60:.1f} min earlier", ((xg + xc) / 2, 1.87),
            ha="center", va="bottom", color="#172A40", fontsize=12.5)
ax.annotate("", (xg, 1.81), (xc, 1.81),
            arrowprops=dict(arrowstyle="<->", color="#172A40", lw=1.4))
ax.set_xlabel("Time after MHD continuation checkpoint (h)")
ax.set_ylabel(r"1--8 $\AA$ flux proxy ($10^{-7}$ W m$^{-2}$)")
ax.set_xlim(0, hours[-1])
ax.set_ylim(0, 2.05)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(top=False, right=False)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(ROOT / "figures/coupled_flare_positive_case.png", dpi=320, facecolor="white")
plt.close(fig)
print(json.dumps(summary, indent=2))
