"""Common-realization timing shifts for the selected smooth-formation case.

These are first individual tearing-mode inner-layer crossings, not nonlinear
reconnection or flare times. No resampling between GW and control trajectories.
"""
from pathlib import Path
import json,numpy as np
from scipy.special import ndtr
ROOT=Path(__file__).resolve().parents[1]
def crossing_time(seed,threshold,gamma,T):
    z=np.maximum(np.log(threshold/np.maximum(np.abs(seed),1e-300))/(gamma*T),0.)
    # acosh(exp(z)), without overflow.
    return T*(z+np.log1p(np.sqrt(-np.expm1(-2*z))))
def main():
    rr=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())
    history=json.loads((ROOT/"results/hot_smooth_formation.json").read_text())
    case=next(r for r in history["rows"] if r["formation_time_s"]==10000.)
    dat=np.load(ROOT/"results/hot_smooth_formation_T10000.npz")
    tb=case["birth_time_relative_peak_s"];phase=case["polarization_phase_rad"]
    grid=dat["birth_time_s"];j=np.searchsorted(grid,tb)-1
    w=(tb-grid[j])/(grid[j+1]-grid[j])
    mean=(((1-w)*dat["complex_rescaled_seed"][:,j]+w*dat["complex_rescaled_seed"][:,j+1])*np.exp(1j*phase)).real
    sig=dat["rescaled_seed_std"]
    gam=np.array([r["gamma_per_s"] for r in rr]);th=np.array([r["flux_threshold"] for r in rr])
    samples=200000;rng=np.random.default_rng(240924)
    t0s=[];t1s=[];n0s=[];n1s=[];single=[]
    for start in range(0,samples,10000):
        initial=rng.standard_normal((min(10000,samples-start),len(rr)))*sig
        t0=crossing_time(initial,th,gam,10000.)
        t1=crossing_time(initial+mean,th,gam,10000.)
        n0=np.argmin(t0,axis=1);n1=np.argmin(t1,axis=1)
        t0s.append(t0[np.arange(len(t0)),n0]);t1s.append(t1[np.arange(len(t1)),n1])
        n0s.append(n0+1);n1s.append(n1+1)
        single.append(t0[:,9]-t1[:,9])
    t0=np.concatenate(t0s);t1=np.concatenate(t1s);n0=np.concatenate(n0s);n1=np.concatenate(n1s)
    advance=t0-t1;ts=case["observation_time_after_crossing_s"]
    f0=t0<=ts;f1=t1<=ts;difference=f1.astype(float)-f0
    quantiles=[.01,.05,.16,.5,.84,.95,.99]
    probs={str(sec):float(np.mean(advance>sec)) for sec in [0,60,300,600,1800,3600]}
    out=dict(samples=samples,random_seed=240924,formation_time_s=10000.,
        M_Msun=history["M_Msun"],distance_Mpc=history["distance_Mpc"],
        selected_birth_s=tb,selected_phase_rad=phase,
        selection="Previously optimized common birth and polarization for the first-mode CDF; not optimized per realization.",
        event="First individual mode with island half-width equal to estimated inner-layer width.",
        positive_shift_definition="control crossing time minus GW crossing time",
        probability_advance_more_than_seconds=probs,
        probability_delay=float(np.mean(advance<0)),
        mean_advance_s=float(np.mean(advance)),mean_advance_standard_error_s=float(np.std(advance,ddof=1)/np.sqrt(samples)),
        quantile_probabilities=quantiles,advance_quantiles_s=np.quantile(advance,quantiles).tolist(),
        baseline_median_s=float(np.median(t0)),GW_median_s=float(np.median(t1)),
        probability_first_mode_changed=float(np.mean(n0!=n1)),
        comparison_time_s=ts,paired_cdf_difference=float(difference.mean()),
        paired_cdf_standard_error=float(difference.std(ddof=1)/np.sqrt(samples)),
        analytic_cdf_difference=case["attained_late_cdf_change"],
        fraction_GW_only_crossed=float(np.mean(f1&~f0)),fraction_control_only_crossed=float(np.mean(f0&~f1)),
        mode10_seed_to_noise=float(mean[9]/sig[9]),mode10_gamma_per_s=float(gam[9]),
        mode10_probability_advance_exact=float(ndtr(abs(mean[9]/sig[9])/2)),
        mode10_probability_advance_sample=float(np.mean(np.concatenate(single)>0)))
    (ROOT/"results/paired_timing.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(ROOT/"results/paired_timing.npz",control_time_s=t0,GW_time_s=t1,control_mode=n0,GW_mode=n1,mean_seed=mean,seed_std=sig)
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
