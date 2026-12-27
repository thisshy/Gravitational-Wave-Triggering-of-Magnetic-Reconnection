"""Reference-strength SMBHB arrival opportunities from published Barausse et al. catalogs.

The optimistic solar conversion factor is set to unity only after the incident
wave reaches the selected GW/MHD positive-case response. This is an explicitly
conditional opportunity rate, not a measured flare frequency.
"""
from pathlib import Path
import bz2
import json
import sys
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/population_catalogs"
OUT = ROOT / "results/optimistic_smbhb_trigger_rate.json"
FIG = ROOT / "figures/optimistic_smbhb_trigger_rate.png"
CATALOGS = {
    "HS high accretion": "HS-nod-SN-high-accr.dat.bz2",
    "Q3 no delay": "Q3nod_K16.dat.bz2",
    "Q3 delayed": "Q3d_K16.dat.bz2",
}
C_KM_S = 299792.458
H0 = 70.0
OM = 0.3
SEC_YR = 31557600.0
MPC_KM = 3.085677581491367e19
C_MPC_YR = C_KM_S * SEC_YR / MPC_KM
MTSUN_S = 4.9254909476412675e-6
REF_M = 1e9
REF_D = 100.0
REF_PHASE = 0.3055870564711318
REF_ARRIVAL = 35709.80936881987

# Published catalogs are discrete merger trees. Their extreme local-z sampling
# is sparse, so infer a local rate density from a finite redshift shell.
SHELLS = [(0.02, 0.10), (0.02, 0.20), (0.10, 0.20)]


COSMO_Z = np.linspace(0.0, 20.0, 40001)
COSMO_DC = C_KM_S / H0 * cumulative_trapezoid(
    1.0 / np.sqrt(OM * (1 + COSMO_Z) ** 3 + 1 - OM), COSMO_Z, initial=0.0)

def distances(z):
    d = np.interp(z, COSMO_Z, COSMO_DC)
    return d, (1 + np.asarray(z)) * d


def volume(z):
    d, _ = distances(z)
    return 4 * np.pi / 3 * d ** 3


def response_curve():
    with np.load(ROOT / "results/oscillatory_rate_reference.npz") as z:
        wave_t = z["time_s"]
        wave_u = z["strain_rate"]
    with np.load(ROOT / "results/interior_waveform_kernel.npz") as z:
        lag = z["time_s"]
        kernel_prime = np.gradient(z["kernel_s2"], lag)

    def response(mass, arrival):
        scale = mass / 1e6
        query = (np.asarray(arrival)[..., None] + lag) / scale
        u = (np.interp(query, wave_t, wave_u.real, left=0, right=0)
             + 1j * np.interp(query, wave_t, wave_u.imag, left=0, right=0))
        return -np.trapz(kernel_prime * u, lag, axis=-1)

    selected = response(REF_M, REF_ARRIVAL)
    reference_s = abs(np.real(selected * np.exp(1j * REF_PHASE)))
    masses = np.logspace(7, 11, 57)
    maxima = []
    arrival_maxima = []
    for mass in masses:
        window = max(150 * mass * MTSUN_S, 2e5)
        arrivals = np.linspace(-window, window, 501)
        resp = np.concatenate([response(mass, part) for part in np.array_split(arrivals, 10)])
        candidates = np.argsort(abs(resp))[-3:]
        best = (-1.0, 0.0)
        for j in candidates:
            left = arrivals[max(0, j - 1)]
            right = arrivals[min(len(arrivals) - 1, j + 1)]
            fit = minimize_scalar(lambda x: -abs(response(mass, x)), bounds=(left, right), method="bounded")
            score = -fit.fun
            if score > best[0]:
                best = score, fit.x
        maxima.append(best[0])
        arrival_maxima.append(best[1])
    return masses, np.asarray(maxima), np.asarray(arrival_maxima), reference_s


def read_catalog(path):
    rows = []
    total = 0.0
    count = 0
    with bz2.open(path, "rt") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 23:
                continue
            z = float(parts[0])
            w = float(parts[22])
            dc, _ = distances(z)
            rate = 4 * np.pi * C_MPC_YR * w * dc ** 2
            total += float(rate)
            count += 1
            if z < SHELLS[-1][1]:
                m1, m2 = float(parts[1]), float(parts[2])
                rows.append((z, m1 + m2, min(m1, m2) / max(m1, m2), rate))
    return np.asarray(rows), total, count


def main():
    if "--reuse-response" in sys.argv and OUT.exists():
        old = json.loads(OUT.read_text())
        saved = old["response"]
        masses = np.asarray(saved["source_mass_grid_Msun"])
        response = np.asarray(saved["max_phase_and_arrival_first_order_response_s_at_100Mpc"])
        arrival_maxima = np.asarray(saved["best_arrival_s"])
        reference_s = old["reference"]["first_order_timing_response_s"]
    else:
        masses, response, arrival_maxima, reference_s = response_curve()
    # Same response amplitude as the selected 10^9 Msun, 100 Mpc example.
    dcrit_grid = REF_D * response / reference_s
    zgrid = np.linspace(0, 0.3, 30001)
    dcgrid, dlgrid = distances(zgrid)
    def effective_volume(dcrit):
        zcrit = np.interp(dcrit, dlgrid, zgrid, left=0, right=zgrid[-1])
        dcom = np.interp(zcrit, zgrid, dcgrid)
        return 4 * np.pi / 3 * dcom ** 3

    result = {
        "interpretation": "Optimistic reference-strength incident-source opportunity, conditional on selected plasma/active-region model; assumes every eligible wave causes a flare advance.",
        "population_source": "Barausse et al. 2023 public merger catalogs and readme, https://people.sissa.it/~barausse/catalogs/models_LISA_after_PTAs/",
        "cosmology": {"H0_km_s_Mpc": H0, "Omega_m": OM, "flat": True},
        "reference": {"detector_mass_Msun": REF_M, "distance_Mpc": REF_D,
                      "phase_rad": REF_PHASE, "arrival_s": REF_ARRIVAL,
                      "first_order_timing_response_s": reference_s,
                      "coupled_model_advance_min": 21.75},
        "response": {"source_mass_grid_Msun": masses.tolist(),
                     "max_phase_and_arrival_first_order_response_s_at_100Mpc": response.tolist(),
                     "best_arrival_s": arrival_maxima.tolist(),
                     "equal_mass_reference_horizon_Mpc": dcrit_grid.tolist()},
        "models": {},
    }
    histograms = {}
    bins = np.arange(7.0, 11.2001, 0.2)
    for label, filename in CATALOGS.items():
        rows, total_rate, count = read_catalog(DATA / filename)
        z, mass, q, row_rate = rows.T
        dcrit_eq = np.interp(np.log10(mass), np.log10(masses), dcrit_grid, left=0, right=0)
        dcrit_q = dcrit_eq * 4 * q / (1 + q) ** 2
        out = {"catalog_file": filename, "catalog_rows": count,
               "total_all_redshift_merger_rate_per_year": total_rate,
               "local_rows_below_z0p2": len(rows), "shells": {}}
        for zlo, zhi in SHELLS:
            mask = (z >= zlo) & (z < zhi)
            v_shell = float(volume(zhi) - volume(zlo))
            density_weight = row_rate[mask] / v_shell
            contribution_eq = density_weight * effective_volume(dcrit_eq[mask])
            contribution_q = density_weight * effective_volume(dcrit_q[mask])
            rate_eq = float(contribution_eq.sum())
            rate_q = float(contribution_q.sum())
            key = f"{zlo:.2f}-{zhi:.2f}"
            h, _ = np.histogram(np.log10(mass[mask]), bins=bins, weights=contribution_eq)
            out["shells"][key] = {
                "row_count": int(mask.sum()),
                "volume_Mpc3": v_shell,
                "raw_merger_rate_in_shell_per_year": float(row_rate[mask].sum()),
                "optimistic_equal_mass_rate_per_year": rate_eq,
                "optimistic_actual_q_leading_amplitude_rate_per_year": rate_q,
                "equal_mass_wait_years": 1 / rate_eq if rate_eq > 0 else None,
                "equal_mass_probability_1yr": float(-np.expm1(-rate_eq)),
                "equal_mass_probability_10yr": float(-np.expm1(-10 * rate_eq)),
                "dominant_mass_bin_Msun": [float(10 ** bins[h.argmax()]), float(10 ** bins[h.argmax() + 1])],
            }
            if key == "0.02-0.20":
                histograms[label] = h / np.diff(bins)
        result["models"][label] = out
        print(label, json.dumps(out["shells"]["0.02-0.20"]), flush=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    plt.rcParams.update({"axes.labelsize": 16, "xtick.labelsize": 14,
                         "ytick.labelsize": 14, "legend.fontsize": 11.5})
    fig, ax = plt.subplots(figsize=(7, 4))
    centers = 10 ** ((bins[:-1] + bins[1:]) / 2)
    for label, color, dash in [("HS high accretion", "#1F6096", "-"),
                               ("Q3 no delay", "#B65D35", "--"),
                               ("Q3 delayed", "#20806D", "-.")]:
        y = histograms[label]
        ax.plot(centers, np.where(y > 0, y, np.nan), color=color, ls=dash, lw=2.2, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e8, 1e10)
    ax.set_ylim(1e-11, 1e-6)
    ax.set_xlabel(r"Source-frame total mass $M$ ($M_\odot$)")
    ax.set_ylabel(r"Rate (yr$^{-1}$ dex$^{-1}$)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(top=False, right=False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG, dpi=320, facecolor="white")
    plt.close(fig)
    print("saved", OUT, FIG, flush=True)


if __name__ == "__main__":
    main()
