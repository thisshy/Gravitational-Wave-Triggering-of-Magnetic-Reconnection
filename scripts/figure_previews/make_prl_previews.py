"""Four independent research previews from the existing supported-sheet model.

The phase bins and response grid feed make_prl_paper_figures.py.
"""
from pathlib import Path
import argparse
import json
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp, cumulative_trapezoid, trapezoid
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures/prl_preview_20261001"
DATA = ROOT / "results/prl_preview_20261001"
BLUE, RED, INK = "#24699A", "#B65638", "#283745"
TF = 1e4
PHASE = 0.3055870564711318
REF_ARRIVAL = 35709.80936881987


def read_json(name):
    return json.loads((ROOT / "results" / name).read_text())


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "stix",
        "font.size": 11.5, "axes.labelsize": 16,
        "xtick.labelsize": 14, "ytick.labelsize": 14,
        "legend.fontsize": 11.5, "axes.linewidth": 1,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 4, "ytick.major.size": 4,
        "savefig.dpi": 320, "savefig.facecolor": "white",
    })


def finish(fig, name):
    fig.savefig(OUT / name, dpi=320, facecolor="white")
    plt.close(fig)
    print(json.dumps({"saved": name}, ensure_ascii=False), flush=True)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(top=False, right=False)


def figure1():
    """Signed first-order response of a finite, mass-rescaled IMR waveform."""
    kernel = np.load(ROOT / "results/interior_waveform_kernel.npz")
    wave = np.load(ROOT / "results/oscillatory_rate_reference.npz")
    lag = kernel["time_s"]
    kp = np.gradient(kernel["kernel_s2"], lag)
    wt, wu = wave["time_s"], wave["strain_rate"]
    # Same mass/time scaling and integration-by-parts prescription as the
    # existing public-catalog calculation; distance remains 100 Mpc.
    masses = np.logspace(8, 10.3, 81)
    peak_offset = np.linspace(-8., 8., 161)
    response = np.empty((len(peak_offset), len(masses)))
    for j, mass in enumerate(masses):
        for inds in np.array_split(np.arange(len(peak_offset)), 5):
            arrival = -peak_offset[inds] * TF
            query = (arrival[:, None] + lag) / (mass / 1e6)
            u = np.interp(query, wt, wu.real, left=0., right=0.) + 1j * np.interp(query, wt, wu.imag, left=0., right=0.)
            c = -trapezoid(kp * u, lag, axis=-1)
            response[inds, j] = np.real(c * np.exp(1j * PHASE))
    query = (REF_ARRIVAL + lag) / 1000.
    u = np.interp(query, wt, wu.real, left=0., right=0.) + 1j * np.interp(query, wt, wu.imag, left=0., right=0.)
    ref = float(np.real(-trapezoid(kp * u, lag) * np.exp(1j * PHASE)))
    values = response / 60.
    lim = float(np.max(abs(values)))
    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    fig.subplots_adjust(left=.12, right=.86, bottom=.18, top=.98)
    im = ax.pcolormesh(masses, peak_offset, values, shading="gouraud",
                       cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), rasterized=True)
    # Nonzero timing contours avoid drawing numerical sign changes in regions
    # where the response itself is negligible.
    for level in [-1.5, -1., -.5, .5, 1., 1.5]:
        if values.min() < level < values.max():
            ax.contour(masses, peak_offset, values, levels=[level], colors=[INK], linewidths=.65, alpha=.75)
    ax.scatter([1e9], [-REF_ARRIVAL/TF], marker="o", s=55,
               facecolors="white", edgecolors=INK, linewidths=1.2, zorder=8)
    ax.annotate("Reference", (1e9, -REF_ARRIVAL/TF), xytext=(10, -18),
                textcoords="offset points", color=INK, fontsize=11)
    ax.set_xscale("log")
    ax.set_xlabel(r"Detector-frame mass $M_z$ ($M_\odot$)")
    ax.set_ylabel(r"Wave-peak offset $t_{\rm peak}/T_f$")
    ax.set_xlim(masses[0], masses[-1]); ax.set_ylim(-8., 8.)
    cb = fig.colorbar(im, ax=ax, fraction=.055, pad=.035)
    cb.set_label(r"First-order $\langle\Delta t\rangle$ (min)", fontsize=14)
    cb.ax.tick_params(labelsize=12)
    clean(ax)
    np.savez_compressed(DATA / "figure01_response_window.npz", masses_Msun=masses,
                        peak_offset_over_Tf=peak_offset, first_order_advance_s=response)
    finish(fig, "Figure01_response_window.png")
    return {"waveform": "Existing equal-mass IMRPhenomT strain-rate archive; time rescaled by M_z/1e6",
            "distance_Mpc": 100., "phase_rad": PHASE, "formation_time_s": TF,
            "definition": "h_M(t)=mass-scaled archived waveform evaluated at (t-t_peak)/(M_z/1e6)",
            "timing": "Signed linear-space ensemble first-order response, not nonlinear finite-amplitude means",
            "reference_first_order_s": ref,
            "range_s": [float(response.min()), float(response.max())],
            "integration": "Saved 2001-point time kernel; -integral K'(t) h'(t) dt, same as existing opportunity calculation"}


def figure2():
    """Co-temporal MHD flux surfaces and current perturbations on one island."""
    case = read_json("nonlinear_interior_reversed/sample_00.json")
    z = np.load(ROOT / "results/nonlinear_interior_reversed/sample_00_final.npz")
    q, x = z["q"], z["x"]
    a, H = 1e4, 1e8
    delta = case["metadata"]["reference_inner_width_m"]
    j = np.arange(q.shape[1])
    k = j * np.pi * a / (2*H)
    # Last co-temporal snapshot is saved for both branches, and is used directly.
    last = case["rows"][-1]
    centers = [last[b]["O_point_y_over_H"] for b in ("control", "GW")]
    ycenter = np.mean(centers)
    ymin, ymax = max(-1., ycenter-.10), 1.
    yH = np.linspace(ymin, ymax, 1001)
    basis = np.cos(np.pi*(yH[:, None]+1)/2*j)
    # Locate stationary points on the full physical interval. A crop edge is
    # never used as a surrogate X point.
    full_yH = np.linspace(-1.,1.,8193)
    full_basis = np.cos(np.pi*(full_yH[:,None]+1)/2*j)
    mask = np.abs(x[1:-1]*a) <= 2.5*delta
    xc = x[1:-1][mask]
    hm, hp = x[1:-1]-x[:-2], x[2:]-x[1:-1]
    maps, fluxes, saddle_levels, stationary = [], [], [], []
    for branch in range(2):
        psi = q[branch, :, 0, :]
        dxx = 2*psi[:, :-2]/(hm*(hm+hp)) - 2*psi[:, 1:-1]/(hm*hp) + 2*psi[:, 2:]/(hp*(hm+hp))
        perturbation_current = basis @ (-dxx[:, mask] + k[:, None]**2 * psi[:, 1:-1][:, mask])
        total_flux = basis @ psi[:, 1:-1][:, mask] + (-np.logaddexp(xc, -xc)+np.log(2))[None, :]
        mid = int(np.argmin(abs(x)))
        central = full_basis @ psi[:, mid]
        peaks, _ = find_peaks(central)
        lows, _ = find_peaks(-central)
        if central[0]<central[1]: lows=np.r_[0,lows]
        if central[-1]<central[-2]: lows=np.r_[lows,len(central)-1]
        O = int(peaks[np.argmin(abs(full_yH[peaks]-centers[branch]))])
        left, right = lows[lows<O], lows[lows>O]
        if not len(left) or not len(right): raise RuntimeError("Controlling island lacks two physical neighboring minima")
        neighbors = [int(left[-1]),int(right[0])]
        X = max(neighbors, key=lambda i: central[i])
        saddle = float(central[X])
        maps.append(perturbation_current)
        fluxes.append((total_flux-saddle)/(.5*(delta/a)**2))
        saddle_levels.append(saddle)
        stationary.append((float(full_yH[O]),float(full_yH[X])))
    vmax = max(float(np.max(abs(m))) for m in maps)
    # Set the physical width to one PRL column so text stays readable at placement.
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 4.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.18, right=.76, bottom=.14, top=.905, hspace=.22)
    for idx, (ax, cur, flux, label) in enumerate(zip(axes, maps, fluxes, ["(a) No GW", r"(b) GW, $\epsilon=-1$"])):
        im = ax.pcolormesh(yH*H/1e6, xc*a/delta, cur.T,
                           shading="auto", cmap="PuOr_r", vmin=-vmax, vmax=vmax, rasterized=True)
        ax.contour(yH*H/1e6, xc*a/delta, flux.T,
                   levels=[-4., -2., -1., -.4, .4, .8, 1.2], colors=INK, linewidths=.45, alpha=.8)
        ax.contour(yH*H/1e6, xc*a/delta, flux.T, levels=[0.], colors="black", linewidths=.95)
        O, X = stationary[idx]
        ax.scatter(O*H/1e6, 0, marker="o", s=15, facecolor="white", edgecolor=INK, linewidths=.8, zorder=8)
        ax.scatter(X*H/1e6, 0, marker="x", s=17, color=INK, linewidths=.9, zorder=8, clip_on=False)
        ax.text(.015, 1.025, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color=INK)
        ax.set_xlim(ymin*H/1e6, ymax*H/1e6+.25)
        ax.set_ylim(-2.5, 2.5)
        ax.tick_params(labelsize=8, length=3, width=.75)
        clean(ax)
    axes[1].set_xlabel("Along sheet $y$ (Mm)", fontsize=9, labelpad=3)
    fig.text(.027, .5225, r"Across sheet $x/\delta_{10}$",
             rotation=90, ha="center", va="center", fontsize=9)
    cax = fig.add_axes([.795, .14, .022, .765])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-.10, -.05, 0., .05, .10], labels=["−0.10", "−0.05", "0.00", "0.05", "0.10"])
    cb.set_label(r"$\delta J_z/J_{0z}(0)$", fontsize=9, labelpad=4)
    cb.ax.tick_params(labelsize=7.5, length=2.5, width=.7, pad=2)
    fig.legend(handles=[Line2D([0],[0],color="black",lw=.95,label="Separatrix"),
                        Line2D([0],[0],marker="o",color="none",markeredgecolor=INK,markerfacecolor="white",markersize=3.5,label="O point"),
                        Line2D([0],[0],marker="x",color=INK,lw=0,markersize=3.8,label="X point")],
               loc="upper center", bbox_to_anchor=(.49,.995), frameon=False, ncol=3,
               fontsize=7, handlelength=1.4, handletextpad=.45, columnspacing=.85, borderaxespad=.15)
    finish(fig, "Figure02_magnetic_structure.png")
    return {"source": "nonlinear_interior_reversed/sample_00_final.npz", "realization": 0,
            "time_after_nonlinear_matching_s": float(z["time_s"]),
            "co_temporal": True, "current_definition": "Perturbed Jz=(minus Laplacian of perturbation psi), normalized by background central Jz",
            "flux_contours": "Total in-plane magnetic flux, with its branch-specific neighboring-X gauge removed; thick zero contour is the separatrix",
            "snapshot_scope": "Both branches have already crossed the local threshold; no interpolation of unrecorded field snapshots",
            "widths_at_snapshot": {b:last[b]["flux_halfwidth_over_delta10"] for b in ["control", "GW"]},
            "maximum_absolute_current_perturbation": vmax, "delta_10_m": delta,
            "O_and_controlling_X_y_over_H":stationary,
            "view_y_over_H": [ymin, ymax]}


def figure3():
    """Phase-resolved linear event distribution and the two nonlinear cohorts."""
    phase_data = np.load(ROOT / "results/interior_phase_average.npz")
    baseline = np.load(ROOT / "results/spatial_interior_timing.npz")["time_s"][0]
    phase = phase_data["phase_rad"]
    shifts = baseline[None, :] - phase_data["time_s"]
    angles = np.r_[phase, (phase+np.pi)%(2*np.pi)]
    advance = shifts.reshape(-1)/60
    # No unit is counted twice in one narrow bin; the two antipodes remain
    # paired for the uniform-phase aggregate and its standard error.
    edges = np.linspace(0, 2*np.pi, 25)
    centers = .5*(edges[:-1]+edges[1:])
    means, se, n = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        v = advance[(angles>=lo)&(angles<hi)]
        means.append(v.mean()); se.append(v.std(ddof=1)/np.sqrt(len(v))); n.append(len(v))
    means, se = np.array(means), np.array(se)
    # Analytic first-order phase response from the actual complex seeds.
    history = read_json("hot_smooth_formation.json")
    birth = next(r for r in history["rows"] if r["formation_time_s"]==TF)["birth_time_relative_peak_s"]
    source = np.load(ROOT / "results/hot_smooth_formation_T10000.npz")
    grid = source["birth_time_s"]
    j = np.searchsorted(grid, birth)-1
    fraction = (birth-grid[j])/(grid[j+1]-grid[j])
    c = (1-fraction)*source["complex_rescaled_seed"][:,j]+fraction*source["complex_rescaled_seed"][:,j+1]
    Q = np.load(ROOT / "results/interior_waveform_kernel.npz")["mean_timing_weight"]
    first_order_complex = Q@c
    xx = np.linspace(0, 2*np.pi, 401)
    first_order = np.real(first_order_complex*np.exp(1j*xx))/60
    nonlinear = [read_json("nonlinear_interior_analysis.json"), read_json("nonlinear_interior_reversed_analysis.json")]
    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    fig.subplots_adjust(left=.12, right=.86, bottom=.18, top=.79)
    # The density is a view of already computed event shifts, not smoothed
    # density inferred from sixteen nonlinear samples.
    yedges = np.linspace(-28, 28, 141)
    counts, _, _ = np.histogram2d(angles, advance, bins=[np.linspace(0,2*np.pi,97), yedges])
    density = ax.pcolormesh(np.linspace(0,2*np.pi,97)/np.pi, yedges, np.ma.masked_less(counts.T, 1),
                  cmap="Greys", norm=LogNorm(vmin=1, vmax=max(2,counts.max())), alpha=.40, shading="auto", rasterized=True)
    ax.plot(xx/np.pi, first_order, ls=(0,(4,2)), color=INK, lw=1.5, label="First-order response")
    ax.errorbar(centers/np.pi, means, yerr=se, color=BLUE, lw=1.45, marker="o", ms=3.3,
                capsize=2, label="Linear phase-bin mean")
    ps = read_json("interior_phase_average.json")["phase_averaged_advance_s"]
    ax.axhline(ps["mean"]/60, color="#268878", lw=1.4, ls=(0,(2,2)), label="Uniform-phase linear mean")
    for idx, data in enumerate(nonlinear):
        angle = (PHASE+idx*np.pi)%(2*np.pi)/np.pi
        raw = np.array([r["nonlinear_advance_s"] for r in data["cases"]])/60
        ax.scatter(np.full(len(raw),angle), raw, s=23, facecolor="none", edgecolor=RED, lw=.9, alpha=.9,
                   label="MHD samples (16 per phase)" if idx==0 else None, zorder=7)
        est = data["estimator"]
        ax.errorbar(angle, est["estimated_nonlinear_mean_advance_s"]/60,
                    yerr=est["sampling_standard_error_s"]/60, marker="D", ms=6,
                    color=RED, markeredgecolor="white", capsize=4, lw=1.4, zorder=9,
                    label="MHD mean (control variate)" if idx==0 else None)
    ax.axhline(0, color=INK, lw=.6, alpha=.5)
    ax.set_xlabel(r"Projected-waveform phase $\varphi/\pi$")
    ax.set_ylabel(r"Local timing advance $\Delta t$ (min)")
    ax.set_xlim(0,2); ax.set_ylim(-28,28)
    ax.set_xticks([0,.5,1,1.5,2])
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.53,1.34),
              ncol=2,fontsize=9.4,handlelength=2.2,columnspacing=1.4,
              labelspacing=.42,borderaxespad=0)
    cb=fig.colorbar(density,ax=ax,fraction=.055,pad=.035)
    cb.set_label("Linear samples per bin",fontsize=14)
    cb.ax.tick_params(labelsize=12)
    clean(ax)
    finish(fig, "Figure03_phase_statistics.png")
    np.savez_compressed(DATA/"figure03_phase_bins.npz", phase_centers_rad=centers,
                        linear_mean_min=means, standard_error_min=se, counts=np.array(n),
                        theoretical_phase_rad=xx, first_order_advance_min=first_order)
    return {"input_linear_noise_units": len(phase), "input_linear_trajectories":len(angles),
            "antipodal_pairing": "Two phases per noise realization; phase-averaged means/errors use 20000 independent units",
            "density": "Binned linear samples; nonlinear individual samples are open circles at only two fixed phases",
            "density_outside_display": int(np.count_nonzero(abs(advance)>28)),
            "linear_phase_average_s":ps, "nonlinear_mean_estimator":"Existing control-variate estimator; not the raw mean of the 16 plotted circles",
            "first_order_reference_s": float(np.real(first_order_complex*np.exp(1j*PHASE))),
            "bin_standard_error": "Within bins <pi, at most one antipode per independent noise unit; covariance between bins is not used as independent evidence"}


def figure4():
    """Small reduced-model family: timing shift versus fractional energy shift."""
    stored = np.load(ROOT / "results/coupled_flare_positive_case/lightcurves.npz")
    summary = read_json("coupled_flare_positive_case/summary.json")
    tm = stored["local_time_s"]
    fluxes = np.array([stored["local_flux_control_Wb"],stored["local_flux_GW_Wb"]])
    settings = summary["reduced_model"]
    E = summary["active_region"]["magnetic_free_energy_J"]
    fold = settings["critical_f"]
    tau, damping = settings["alfven_time_s"], settings["damping"]
    cooling, fraction = settings["xray_cooling_time_s"],settings["goes_band_fraction_of_dissipation"]
    loading = settings["background_loading_Wb_s"]
    area = 4*np.pi*(149597870700.)**2
    times = stored["time_s"]
    points = []

    def crossing(values, level):
        hits=np.flatnonzero(values>=level)
        if not len(hits): return None
        j=int(hits[0])
        return float(times[0]) if j==0 else float(np.interp(level,values[j-1:j+1],times[j-1:j+1]))

    def run_pair(deficit, scale):
        f0 = fold+(fluxes[0,0]-deficit)/scale
        roots=np.roots([1.,0.,-1.,-f0])
        initial=min(r.real for r in roots if abs(r.imag)<1e-9)
        output=[]
        for branch in range(2):
            def f(t):
                return fold+(np.interp(t,tm,fluxes[branch])+loading*(t-tm[0])-deficit)/scale
            def rhs(t,state):
                x,v,ex,d=state
                heat=damping*v*v/tau
                return [v/tau,(x-x*x*x+f(t)-damping*v)/tau,fraction*heat-ex/cooling,heat]
            sol=solve_ivp(rhs,(times[0],times[-1]),[initial,0.,0.,0.],t_eval=times,
                          max_step=5.,rtol=1e-8,atol=1e-10)
            if not sol.success: raise RuntimeError(sol.message)
            x,v,ex,d=sol.y
            raw=E*ex/(cooling*area)
            integ=cumulative_trapezoid(raw,times,initial=0)
            lookback=np.maximum(times-60,times[0])
            averaged=(integ-np.interp(lookback,times,integ))/np.maximum(times-lookback,1.)
            B=crossing(averaged,1e-7)
            heat=damping*v*v/tau
            ff=np.array([f(t) for t in times])
            external_work=-np.sum(.5*(x[1:]+x[:-1])*np.diff(ff))
            potential=lambda xx,fv: xx**4/4-xx**2/2-fv*xx
            Ei=potential(initial,ff[0])
            Ef=.5*v[-1]**2+potential(x[-1],ff[-1])
            closure=d[-1]-(Ei-Ef+external_work)
            output.append({"B_s":B,"energy_J":float(E*d[-1]),"peak_flux_W_m2":float(averaged.max()),
                           "final_dissipation_over_peak":float(heat[-1]/max(heat.max(),1e-100)),
                           "energy_budget_residual_over_Estar":float(closure),"peak_time_s":float(times[np.argmax(averaged)])})
        c,g=output
        accepted=all(b["B_s"] is not None and b["final_dissipation_over_peak"]<1e-3 for b in output)
        return {"deficit_Wb":float(deficit),"flux_scale_Wb":float(scale),"branches":output,
                "accepted":accepted,
                "B_advance_min":None if c["B_s"] is None or g["B_s"] is None else (c["B_s"]-g["B_s"])/60.,
                "relative_dissipation_change_percent":100*(g["energy_J"]/c["energy_J"]-1)}

    cache=DATA/"figure04_clock_energy.json"
    if cache.exists():
        points=json.loads(cache.read_text())["points"]
    else:
        for scale in [7e4,1e5,1.5e5]:
            for deficit in [1800.,2000.,2200.,2400.,2600.,2800.]:
                p=run_pair(deficit,scale);points.append(p)
                print(json.dumps({"reduced_pair":len(points),"deficit_Wb":deficit,"scale_Wb":scale,"accepted":p["accepted"]}),flush=True)
        points.append(run_pair(3000.,1e5))
        cache.write_text(json.dumps({"points":points},indent=2))
    selected=[p for p in points if p["accepted"]]
    if not selected: raise RuntimeError("No fully released paired points in existing MHD time window")
    fig,ax=plt.subplots(figsize=(7.4,4.7))
    fig.subplots_adjust(left=.135,right=.86,bottom=.18,top=.98)
    markers={7e4:"o",1e5:"s",1.5e5:"^"}
    norm=plt.Normalize(1800,3000)
    for scale,marker in markers.items():
        ps=sorted([p for p in selected if p["flux_scale_Wb"]==scale],key=lambda p:p["deficit_Wb"])
        if not ps:continue
        ax.plot([p["B_advance_min"] for p in ps],[p["relative_dissipation_change_percent"] for p in ps],
                color="#9BA9B3",lw=.9,zorder=1)
        im=ax.scatter([p["B_advance_min"] for p in ps],[p["relative_dissipation_change_percent"] for p in ps],
                      c=[p["deficit_Wb"] for p in ps],cmap="viridis",norm=norm,
                      marker=marker,s=61,edgecolor="white",linewidth=.65,zorder=3,
                      label=rf"$\Phi_c={scale/1e5:g}\times10^5$ Wb")
    ref=next(p for p in points if p["deficit_Wb"]==3000. and p["flux_scale_Wb"]==1e5)
    ax.scatter(ref["B_advance_min"],ref["relative_dissipation_change_percent"],s=150,
               facecolors="none",edgecolors=INK,linewidth=1.15,zorder=5)
    ax.annotate("Reference",(ref["B_advance_min"],ref["relative_dissipation_change_percent"]),
                xytext=(-12,11),textcoords="offset points",fontsize=11,color=INK,ha="right")
    ax.axhline(0,color=INK,lw=.75,alpha=.65)
    ax.set_xlabel(r"B1 timing advance $\Delta t_X$ (min)")
    ax.set_ylabel(r"Dissipation change $\Delta E_{\rm diss}/E_0$ (%)")
    vals=np.array([p["relative_dissipation_change_percent"] for p in selected])
    ax.set_ylim(min(0.,vals.min())-.08*max(.01,np.ptp(vals)),max(.01,vals.max())*1.13)
    ax.legend(frameon=False,loc="upper left",fontsize=10.5,handletextpad=.5)
    cb=fig.colorbar(im,ax=ax,fraction=.055,pad=.035)
    cb.set_label(r"Initial flux deficit $\Phi_d$ (Wb)",fontsize=14)
    cb.ax.tick_params(labelsize=12)
    clean(ax)
    finish(fig,"Figure04_clock_energy.png")
    return {"scope":"Conditional reduced active-region model, identical measured MHD flux input for each pair",
            "new_pairs":len(points),"displayed_complete_pairs":len(selected),
            "common_parameters":"Original E*, loading, tau_A, damping, band conversion and cooling",
            "completion_criterion":"Both B1 crossings exist and final dissipation rate <1e-3 times branch peak within saved MHD flux-history support",
            "energy_definition":"Integral of dissipative power over the same saved time window for both branches; no extrapolated MHD histories",
            "reference_point":ref,
            "original_reference_B_advance_min":summary["B_class_advance_s"]/60,
            "maximum_budget_residual_over_Estar":max(abs(b["energy_budget_residual_over_Estar"]) for p in selected for b in p["branches"])}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--figures",default="1,2,3,4")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    style()
    provenance_path=DATA/"provenance.json"
    provenance=json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
    funcs={1:figure1,2:figure2,3:figure3,4:figure4}
    for i in map(int,args.figures.split(",")):
        started=time.time()
        provenance[f"figure{i}"]=funcs[i]()
        provenance[f"figure{i}"]["wall_seconds"]=time.time()-started
        provenance_path.write_text(json.dumps(provenance,indent=2))
        print(json.dumps({"finished_figure":i,"seconds":time.time()-started}),flush=True)


if __name__=="__main__":
    main()
