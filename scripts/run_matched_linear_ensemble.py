"""The linear reference matched exactly to the fixed nonlinear initial states."""
from pathlib import Path
import json,time,numpy as np
from scipy.special import beta
from run_spatial_paired_timing import crossing,TF,BATCH
from run_paired_timing import crossing_time
ROOT=Path(__file__).resolve().parents[1]
def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--interior-only",action="store_true")
    parser.add_argument("--source-scale",type=float,choices=[1.,-1.],default=1.)
    args=parser.parse_args()
    stem="matched_linear_interior_reversed" if args.source_scale==-1 else ("matched_linear_interior" if args.interior_only else "matched_linear_ensemble")
    start_time=time.time();samples=20000
    initial=np.load(ROOT/"results/full_parity_nonlinear_initial.npz")
    coarse=initial["eigenvalues"]/.01
    even=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())[:64]
    odd=json.loads((ROOT/"results/hot_complementary_parity.json").read_text())[:64]
    modes=[r for duo in zip(odd,even) for r in duo]
    gamma=np.array([r["gamma_per_s"] for r in modes]);th=np.array([r["flux_threshold"] for r in modes])
    sigma=np.array([r["effective_seed_std"] for r in modes])*np.sqrt(2*gamma*TF*beta(gamma*TF,.5))
    mean=initial["mean"];phase=np.repeat((-1.)**np.arange(1,65),2)
    threshold=json.loads((ROOT/"results/spatial_paired_timing.json").read_text())["threshold"]
    erng=np.random.default_rng(240924);orng=np.random.default_rng(240925);times=[];sites=[];matches=[]
    for start in range(0,samples,BATCH):
        n=min(BATCH,samples-start);z=np.empty((n,128))
        z[:,1::2]=erng.standard_normal((n,200))[:,:64];z[:,0::2]=orng.standard_normal((n,200))[:,:64]
        reference_seed=np.stack([sigma*z,sigma*z+mean])
        seed=np.stack([sigma*z,sigma*z+args.source_scale*mean])
        match=np.min(crossing_time(reference_seed,.04*th,gamma,TF),axis=(0,2))
        lc=np.logaddexp(match[:,None]/TF,-match[:,None]/TF)-np.log(2)
        effective_seed=seed*phase*np.exp(gamma*TF*lc-coarse*match[:,None])
        t,y=crossing(effective_seed.reshape(-1,128),coarse,threshold,exponential=True,interior_only=args.interior_only)
        times.append(t.reshape(2,n));sites.append(y.reshape(2,n));matches.append(match)
        if start%(BATCH*20)==0:print(json.dumps(dict(samples_done=start+n,wall_s=time.time()-start_time)),flush=True)
    t=np.concatenate(times,axis=1);y=np.concatenate(sites,axis=1);match=np.concatenate(matches)
    advance=t[0]-t[1];out=dict(samples=samples,mode_count=128,source_scale=args.source_scale,endpoint_half_islands_included=not args.interior_only,
        mean_advance_s=float(advance.mean()),mean_standard_error_s=float(advance.std(ddof=1)/np.sqrt(samples)),
        minimum_time_after_matching_s=float(np.min(t-match)),
        first_realization=dict(advance_s=float(advance[0]),control_time_s=float(t[0,0]-match[0]),GW_time_s=float(t[1,0]-match[0])),
        scope="Same finite-band initial matching and discrete growth rates as MHD; no nonlinear evolution.")
    (ROOT/f"results/{stem}.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(ROOT/f"results/{stem}.npz",time_s=t,site=y,matching_time_s=match,advance_s=advance)
    print(json.dumps(out,indent=2),flush=True)
if __name__=="__main__":main()
