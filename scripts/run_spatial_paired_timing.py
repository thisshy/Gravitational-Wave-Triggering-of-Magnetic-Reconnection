"""Paired local-island threshold statistics for a coherent 400-mode linear field."""
from pathlib import Path
import json,time,numpy as np
from scipy.special import beta
ROOT=Path(__file__).resolve().parents[1]
SIZE=4096;TF=10000.;SAMPLES=20000;BATCH=128

def local_flux(amplitudes,interior_only=False):
    count=len(amplitudes)
    spec=np.zeros((count,SIZE//2+1),complex)
    spec[:,1:amplitudes.shape[1]+1]=amplitudes*SIZE/2
    f=np.fft.irfft(spec,n=SIZE,axis=1);flat=f.ravel()
    hi=np.flatnonzero(((f>np.roll(f,1,axis=1))&(f>=np.roll(f,-1,axis=1))).ravel())
    lo=np.flatnonzero(((f<np.roll(f,1,axis=1))&(f<=np.roll(f,-1,axis=1))).ravel())
    rows=hi//SIZE;which=np.searchsorted(lo,hi)
    first=lo[np.searchsorted(lo,np.arange(count)*SIZE)]
    last=lo[np.searchsorted(lo,(np.arange(count)+1)*SIZE)-1]
    left=lo[np.maximum(which-1,0)];right=lo[np.minimum(which,len(lo)-1)]
    left=np.where(left//SIZE==rows,left,last[rows])
    right=np.where(right//SIZE==rows,right,first[rows])
    rec=flat[hi]-np.maximum(flat[left],flat[right])
    physical=(hi%SIZE)<=SIZE//2
    if interior_only:physical&=((hi%SIZE)>0)&((hi%SIZE)<SIZE//2)
    rows=rows[physical];hi=hi[physical];rec=rec[physical]
    peak=np.full(count,-np.inf);np.maximum.at(peak,rows,rec)
    site=np.full(count,SIZE,dtype=int)
    winners=rec==peak[rows];np.minimum.at(site,rows[winners],hi[winners]%SIZE)
    return peak,4*site/SIZE-1

def crossing(seed,gamma,threshold,exponential=False,interior_only=False):
    def amplitudes(t):
        lc=t[:,None]/TF if exponential else np.logaddexp(t[:,None]/TF,-t[:,None]/TF)-np.log(2.)
        return seed*np.exp(gamma[None,:]*TF*lc)
    # Absolute Fourier sum bounds every local O/X barrier from above.
    # This gives a safe lower starting time, without assuming a local barrier is monotone.
    lo=np.zeros(len(seed));hi=np.full(len(seed),300000.)
    for _ in range(32):
        mid=(lo+hi)/2;upper=2*np.sum(abs(amplitudes(mid)),axis=1)
        hi=np.where(upper>=threshold,mid,hi);lo=np.where(upper<threshold,mid,lo)
    lower=lo.copy();upper=lo.copy();done=np.zeros(len(seed),bool)
    for _ in range(400):
        active=~done
        if not active.any():break
        candidate=upper[active]+100.
        fulltime=upper.copy();fulltime[active]=candidate
        flux,_=local_flux(amplitudes(fulltime)[active],interior_only)
        ids=np.flatnonzero(active);crossed=flux>=threshold
        lower[ids]=upper[ids];upper[ids]=candidate;done[ids[crossed]]=True
    if not done.all():raise RuntimeError("Local threshold not reached in the search interval")
    for _ in range(18):
        mid=(lower+upper)/2;flux,_=local_flux(amplitudes(mid),interior_only)
        hit=flux>=threshold;upper=np.where(hit,mid,upper);lower=np.where(hit,lower,mid)
    value,site=local_flux(amplitudes(upper),interior_only)
    return upper,site

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--interior-only",action="store_true")
    args=parser.parse_args()
    stem="spatial_interior_timing" if args.interior_only else "spatial_paired_timing"
    started=time.time()
    even=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())
    odd=json.loads((ROOT/"results/hot_complementary_parity.json").read_text())
    modes=[r for pair in zip(odd,even) for r in pair]
    gamma=np.array([r["gamma_per_s"] for r in modes])
    sigma=np.array([r["effective_seed_std"] for r in modes])*np.sqrt(2*gamma*TF*beta(gamma*TF,.5))
    pair=np.load(ROOT/"results/paired_timing.npz")
    mean=np.zeros(400);mean[1::2]=pair["mean_seed"]
    phase=np.repeat((-1.)**np.arange(1,201),2)
    # Use the same fixed delta_10 as the nonlinear diagnostic, in units of a.
    meta_path=ROOT/"results/full_parity_nonlinear_initial.json"
    if not meta_path.exists():meta_path=ROOT/"results/full_parity_nonlinear.json"
    metadata=json.loads(meta_path.read_text())["metadata"]
    threshold=.5*(metadata["reference_inner_width_m"]/10000.)**2
    even_rng=np.random.default_rng(240924);odd_rng=np.random.default_rng(240925)
    times=[];sites=[]
    for start in range(0,SAMPLES,BATCH):
        n=min(BATCH,SAMPLES-start);z=np.empty((n,400))
        z[:,1::2]=even_rng.standard_normal((n,200));z[:,0::2]=odd_rng.standard_normal((n,200))
        seed=sigma*z;paired=np.concatenate([seed,seed+mean])*phase
        t,y=crossing(paired,gamma,threshold,interior_only=args.interior_only)
        times.append(t.reshape(2,n));sites.append(y.reshape(2,n))
        if start%(BATCH*10)==0:print(json.dumps(dict(samples_done=start+n,wall_s=time.time()-started)),flush=True)
    t=np.concatenate(times,axis=1);y=np.concatenate(sites,axis=1);advance=t[0]-t[1]
    tstar=float(np.median(t[0]));d=(t[1]<=tstar).astype(float)-(t[0]<=tstar)
    out=dict(samples=SAMPLES,Fourier_modes=400,spatial_grid=SIZE,even_random_seed=240924,odd_random_seed=240925,
        event="Largest local O-to-neighbor-X flux reaches delta_10^2/2.",
        endpoint_half_islands_included=not args.interior_only,
        formation_time_s=TF,source_mass_Msun=1e9,distance_Mpc=100.,threshold=threshold,
        first_crossing_search="100 s steps from a rigorous absolute-sum lower bound, then 18 bisections.",
        baseline_median_s=tstar,mean_advance_s=float(advance.mean()),mean_standard_error_s=float(advance.std(ddof=1)/np.sqrt(SAMPLES)),
        probability_advance=float(np.mean(advance>0)),probability_delay=float(np.mean(advance<0)),
        probability_absolute_shift_below_1s=float(np.mean(abs(advance)<1)),
        quantile_probabilities=[.01,.05,.16,.5,.84,.95,.99],
        advance_quantiles_s=np.quantile(advance,[.01,.05,.16,.5,.84,.95,.99]).tolist(),
        probability_site_shift_over_0p05H=float(np.mean(abs(y[1]-y[0])>.05)),
        probability_control_site_abs_over_0p9H=float(np.mean(abs(y[0])>.9)),
        probability_GW_site_abs_over_0p9H=float(np.mean(abs(y[1])>.9)),
        cdf_difference_at_control_median=float(d.mean()),paired_cdf_standard_error=float(d.std(ddof=1)/np.sqrt(SAMPLES)),
        first_realization=dict(control_time_s=float(t[0,0]),GW_time_s=float(t[1,0]),advance_s=float(advance[0]),
            control_site=float(y[0,0]),GW_site=float(y[1,0])),
        scope="Linear spatial-field ensemble; not an ensemble of nonlinear MHD runs.")
    (ROOT/f"results/{stem}.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(ROOT/f"results/{stem}.npz",time_s=t,site=y,advance_s=advance)
    print(json.dumps(out,indent=2),flush=True)
if __name__=="__main__":main()
