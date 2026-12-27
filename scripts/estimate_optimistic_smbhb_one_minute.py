"""Most favorable one-minute flare advance in the declared two-scale model.

The local GW-minus-control magnetic-flux history is scaled linearly in strain.
The binary population receives the maximum phase/arrival response. All eligible
sources are assumed to encounter the same near-critical solar active region.
"""
from pathlib import Path
import bz2
import json
import sys
import numpy as np
from scipy.constants import astronomical_unit
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from estimate_optimistic_smbhb_trigger_rate import (ROOT, DATA, CATALOGS,
    C_MPC_YR, REF_D, distances)

OUT = ROOT / "results/optimistic_smbhb_one_minute.json"
FIG = ROOT / "figures/optimistic_smbhb_one_minute.png"


def one_minute_fraction():
    folder = ROOT / "results/coupled_flare_positive_case"
    info = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "lightcurves.npz") as d:
        input_time = d["local_time_s"]
        base_flux = d["local_flux_control_Wb"]
        delta_flux = d["local_flux_GW_Wb"] - base_flux
    r = info["reduced_model"]
    energy = info["active_region"]["magnetic_free_energy_J"]
    t = np.r_[np.arange(input_time[0], input_time[-1], 1.0), input_time[-1]]
    earth_area = 4 * np.pi * astronomical_unit ** 2

    def crossing(alpha):
        supplied_flux = base_flux + alpha * delta_flux
        def forcing(now):
            local = np.interp(now, input_time, supplied_flux)
            load = r["background_loading_Wb_s"] * (now - input_time[0])
            return r["critical_f"] + (local + load - r["initial_trigger_deficit_Wb"]) / r["trigger_flux_scale_Wb"]
        def rhs(now, state):
            x, velocity, xray_energy = state
            heat = energy * r["damping"] * velocity**2 / r["alfven_time_s"]
            return [velocity / r["alfven_time_s"],
                    (x - x**3 + forcing(now) - r["damping"] * velocity) / r["alfven_time_s"],
                    r["goes_band_fraction_of_dissipation"] * heat - xray_energy / r["xray_cooling_time_s"]]
        y0 = [r["common_initial_displacement"], 0.0, 0.0]
        sol = solve_ivp(rhs, (t[0], t[-1]), y0, t_eval=t,
                        max_step=5.0, rtol=1e-8, atol=1e-9)
        if not sol.success:
            raise RuntimeError(sol.message)
        raw = sol.y[2] / (r["xray_cooling_time_s"] * earth_area)
        integral = np.r_[0.0, np.cumsum(0.5 * (raw[1:] + raw[:-1]) * np.diff(t))]
        back = np.maximum(t - 60.0, t[0])
        one_minute = (integral - np.interp(back, t, integral)) / np.maximum(t - back, 1.0)
        j = np.flatnonzero(one_minute >= 1e-7)[0]
        return float(np.interp(1e-7, one_minute[j-1:j+1], t[j-1:j+1]))

    baseline = crossing(0.0)
    fraction = brentq(lambda a: baseline - crossing(a) - 60.0, 0.0, 0.2, xtol=1e-6)
    full_shift = baseline - crossing(1.0)
    return fraction, full_shift


def weighted_median(values, weights):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    return float(v[np.searchsorted(np.cumsum(w), 0.5 * w.sum())])


def main():
    if "--reuse-alpha" in sys.argv and OUT.exists():
        old = json.loads(OUT.read_text())
        fraction = old["alpha_for_60s_B1_advance"]
        full_shift = old["full_reference_B1_advance_s"]
    else:
        fraction, full_shift = one_minute_fraction()
    prior = json.loads((ROOT / "results/optimistic_smbhb_trigger_rate.json").read_text())
    rg = prior["response"]
    mass_grid = np.asarray(rg["source_mass_grid_Msun"])
    response_grid = np.asarray(rg["max_phase_and_arrival_first_order_response_s_at_100Mpc"])
    reference_s = prior["reference"]["first_order_timing_response_s"]
    result = {
        "interpretation": "Optimistic conditional rate for at least 60 s earlier B1 crossing in the reduced active-region model; not an observed or population-calibrated solar-flare probability.",
        "scaled_local_flux_assumption": "Phi_alpha(t)=Phi_control(t)+alpha*(Phi_GW(t)-Phi_control(t)); alpha is approximated by the ratio of maximum first-order waveform response to the selected source response.",
        "solar_assumption": "Every eligible wave meets the identical near-critical active region and favorable GW phase, arrival time, and spatial projection.",
        "alpha_for_60s_B1_advance": fraction,
        "full_reference_B1_advance_s": full_shift,
        "reference_first_order_response_s": reference_s,
        "models": {},
    }
    zbin = np.linspace(0, 1.0, 201)
    histograms = {}
    for label, filename in CATALOGS.items():
        z_keep, m_keep, rate_keep = [], [], []
        rate_eq = 0.0
        rate_q = 0.0
        count_eq = 0
        with bz2.open(DATA / filename, "rt") as f:
            for line in f:
                p = line.split()
                if len(p) < 23:
                    continue
                z = float(p[0])
                if z >= 1.0:
                    continue
                m1, m2 = float(p[1]), float(p[2])
                total_mass = m1 + m2
                mass_z = (1 + z) * total_mass
                resp = np.interp(np.log10(mass_z), np.log10(mass_grid), response_grid, left=0, right=0)
                if resp <= 0:
                    continue
                dc, dl = distances(z)
                ratio_eq = REF_D * resp / (reference_s * dl)
                if ratio_eq < fraction:
                    continue
                w = float(p[22])
                contribution = 4 * np.pi * C_MPC_YR * w * dc**2
                rate_eq += contribution
                count_eq += 1
                q = min(m1, m2) / max(m1, m2)
                if ratio_eq * 4 * q / (1 + q)**2 >= fraction:
                    rate_q += contribution
                z_keep.append(z)
                m_keep.append(total_mass)
                rate_keep.append(contribution)
        z_keep = np.asarray(z_keep)
        m_keep = np.asarray(m_keep)
        rate_keep = np.asarray(rate_keep)
        hist, _ = np.histogram(z_keep, bins=zbin, weights=rate_keep)
        histograms[label] = np.cumsum(hist)
        result["models"][label] = {
            "catalog_file": filename,
            "eligible_catalog_rows_equal_mass": count_eq,
            "optimistic_equal_mass_rate_per_year": float(rate_eq),
            "optimistic_actual_q_leading_amplitude_rate_per_year": float(rate_q),
            "equal_mass_wait_years": float(1/rate_eq) if rate_eq else None,
            "equal_mass_probability_1yr": float(-np.expm1(-rate_eq)),
            "equal_mass_probability_10yr": float(-np.expm1(-10*rate_eq)),
            "weighted_median_source_mass_Msun": weighted_median(m_keep, rate_keep) if count_eq else None,
            "weighted_median_redshift": weighted_median(z_keep, rate_keep) if count_eq else None,
            "rate_below_z0p1_per_year": float(rate_keep[z_keep < .1].sum()),
            "rate_below_z0p3_per_year": float(rate_keep[z_keep < .3].sum()),
            "rate_below_z0p5_per_year": float(rate_keep[z_keep < .5].sum()),
        }
        print(label, json.dumps(result["models"][label]), flush=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    plt.rcParams.update({"axes.labelsize":16,"xtick.labelsize":14,
                         "ytick.labelsize":14,"legend.fontsize":11.5})
    fig, ax = plt.subplots(figsize=(7,4))
    for label, color, dash in [("HS high accretion", "#1F6096", "-"),
                               ("Q3 no delay", "#B65D35", "--"),
                               ("Q3 delayed", "#20806D", "-.")]:
        curve = histograms[label]
        ax.plot(zbin[1:], np.where(curve > 0, curve, np.nan), color=color,
                ls=dash, lw=2.2, label=label)
    ax.set_yscale("log")
    ax.set_xlim(0, 0.55)
    ax.set_ylim(1e-7, 3e-3)
    ax.set_xlabel("Source redshift $z$")
    ax.set_ylabel(r"Cumulative rate (yr$^{-1}$)")
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(top=False,right=False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG, dpi=320, facecolor="white")
    plt.close(fig)
    print("saved", OUT, FIG, flush=True)


if __name__ == "__main__":
    main()
