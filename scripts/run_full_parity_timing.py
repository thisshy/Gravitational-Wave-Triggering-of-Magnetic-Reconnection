"""Add the independently fluctuating complementary parity to the paired test."""
from pathlib import Path
import json,numpy as np
from scipy.special import beta,ndtr
from scipy.optimize import brentq,minimize_scalar
from run_paired_timing import crossing_time
ROOT=Path(__file__).resolve().parents[1]
def main():
    odd=json.loads((ROOT/"results/hot_complementary_parity.json").read_text())
    even=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())
    pair=np.load(ROOT/"results/paired_timing.npz");Tf=10000.
    go=np.array([r["gamma_per_s"] for r in odd]);to=np.array([r["flux_threshold"] for r in odd])
    so=np.array([r["effective_seed_std"] for r in odd])*np.sqrt(2*go*Tf*beta(go*Tf,.5))
    ge=np.array([r["gamma_per_s"] for r in even]);te=np.array([r["flux_threshold"] for r in even])
    se=pair["seed_std"];re=pair["mean_seed"]/se
    def survival(t,g,th,s,r):
        lc=np.logaddexp(t/Tf,-t/Tf)-np.log(2)
        x=th/s*np.exp(-g*Tf*lc);p=ndtr(r-x)+ndtr(-r-x)
        return float(np.exp(np.sum(np.log1p(-np.minimum(p,1-1e-16)))))
    def cdfs(t):
        po=survival(t,go,to,so,0)
        return 1-po*survival(t,ge,te,se,0),1-po*survival(t,ge,te,se,re)
    med=brentq(lambda t:cdfs(t)[0]-.5,1,2e6)
    opt=minimize_scalar(lambda t:-(cdfs(t)[1]-cdfs(t)[0]),bounds=(.85*med,1.15*med),method="bounded")
    rng=np.random.default_rng(240925);times=[];modes=[]
    samples=len(pair["control_time_s"])
    for start in range(0,samples,10000):
        initial=rng.standard_normal((min(10000,samples-start),200))*so
        t=crossing_time(initial,to,go,Tf);n=np.argmin(t,axis=1)
        times.append(t[np.arange(len(t)),n]);modes.append(n+.5)
    u=np.concatenate(times);nu=np.concatenate(modes)
    t0=np.minimum(pair["control_time_s"],u);t1=np.minimum(pair["GW_time_s"],u)
    n0=np.where(pair["control_time_s"]<u,pair["control_mode"],nu)
    n1=np.where(pair["GW_time_s"]<u,pair["GW_mode"],nu)
    advance=t0-t1;tstar=float(opt.x);d=(t1<=tstar).astype(float)-(t0<=tstar)
    quant=[.01,.05,.16,.5,.84,.95,.99]
    out=dict(mode_count=400,forced_even_modes=200,unforced_odd_modes=200,
        samples=samples,even_random_seed=240924,odd_random_seed=240925,
        source_timing="Unchanged from the even-sector optimization; only comparison time optimized.",
        source_mass_Msun=1e9,distance_Mpc=100,formation_time_s=Tf,
        probability_advance=float(np.mean(advance>0)),probability_delay=float(np.mean(advance<0)),
        probability_unchanged=float(np.mean(advance==0)),
        mean_advance_s=float(np.mean(advance)),mean_standard_error_s=float(np.std(advance,ddof=1)/np.sqrt(samples)),
        quantile_probabilities=quant,advance_quantiles_s=np.quantile(advance,quant).tolist(),
        probability_advance_over_600_s=float(np.mean(advance>600)),
        probability_advance_over_1800_s=float(np.mean(advance>1800)),
        first_mode_changed_probability=float(np.mean(n0!=n1)),
        baseline_median_s=med,comparison_time_s=tstar,
        analytic_cdf_difference=float(-opt.fun),paired_cdf_difference=float(d.mean()),
        paired_cdf_standard_error=float(d.std(ddof=1)/np.sqrt(samples)),
        odd_first_probability_control=float(np.mean(pair["control_time_s"]>=u)),
        odd_first_probability_GW=float(np.mean(pair["GW_time_s"]>=u)),
        maximum_odd_direct_C=float(max(abs(complex(*r["C"])) for r in odd)),
        interpretation="Full reflecting parity spectrum in the stated band, selected affine forcing channel, individual-mode crossing event.",
        nonlinear_scope="The separate current 64-mode MHD run retains only the even scalar parity.")
    (ROOT/"results/full_parity_timing.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(ROOT/"results/full_parity_timing.npz",control_time_s=t0,GW_time_s=t1,control_mode=n0,GW_mode=n1,odd_time_s=u)
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
