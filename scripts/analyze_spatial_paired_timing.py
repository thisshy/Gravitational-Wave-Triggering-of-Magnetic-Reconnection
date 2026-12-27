"""Local spatial timing response and single-figure summaries."""
from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import beta
from run_spatial_paired_timing import SIZE,TF
ROOT=Path(__file__).resolve().parents[1]
def geometry(amplitudes,interior_only=False):
    spec=np.zeros((len(amplitudes),SIZE//2+1),complex);spec[:,1:401]=amplitudes*SIZE/2
    f=np.fft.irfft(spec,n=SIZE,axis=1);out=[]
    for row in f:
        hi=np.flatnonzero((row>np.roll(row,1))&(row>=np.roll(row,-1)))
        hi=hi[hi<=SIZE//2]
        if interior_only:hi=hi[(hi>0)&(hi<SIZE//2)]
        lo=np.flatnonzero((row<np.roll(row,1))&(row<=np.roll(row,-1)))
        j=np.searchsorted(lo,hi);left=lo[(j-1)%len(lo)];right=lo[j%len(lo)]
        x=np.where(row[left]>row[right],left,right);rec=row[hi]-row[x]
        best=np.argmax(rec);out.append((hi[best],x[best]))
    return np.array(out)
def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--interior-only",action="store_true");args=parser.parse_args()
    input_stem="spatial_interior_timing" if args.interior_only else "spatial_paired_timing"
    output_stem="spatial_interior_response" if args.interior_only else "spatial_timing_response"
    data=np.load(ROOT/f"results/{input_stem}.npz");t=data["time_s"];y=data["site"];advance=data["advance_s"]
    even=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())
    odd=json.loads((ROOT/"results/hot_complementary_parity.json").read_text())
    modes=[r for duo in zip(odd,even) for r in duo];gamma=np.array([r["gamma_per_s"] for r in modes])
    sigma=np.array([r["effective_seed_std"] for r in modes])*np.sqrt(2*gamma*TF*beta(gamma*TF,.5))
    mean=np.zeros(400);mean[1::2]=np.load(ROOT/"results/paired_timing.npz")["mean_seed"]
    phase=np.repeat((-1.)**np.arange(1,201),2);j=np.arange(1,401)
    erng=np.random.default_rng(240924);orng=np.random.default_rng(240925);derivatives=[];rates=[]
    for start in range(0,t.shape[1],128):
        tt=t[0,start:start+128];n=len(tt);z=np.empty((n,400))
        z[:,1::2]=erng.standard_normal((n,200));z[:,0::2]=orng.standard_normal((n,200))
        G=np.exp(gamma*TF*(np.logaddexp(tt[:,None]/TF,-tt[:,None]/TF)-np.log(2)))
        a=sigma*z*phase*G;ox=geometry(a,args.interior_only)
        c=np.cos(2*np.pi/SIZE*ox[:,0,None]*j)-np.cos(2*np.pi/SIZE*ox[:,1,None]*j)
        rate=np.sum(a*c*gamma*np.tanh(tt[:,None]/TF),axis=1)
        derivatives.append(np.sum(mean*phase*G*c,axis=1)/rate);rates.append(rate)
    derivative=np.concatenate(derivatives);rates=np.concatenate(rates)
    moved=abs(y[1]-y[0])>.05
    out=dict(derivative_definition="d(control_time - GW_time)/d(epsilon) at zero GW mean, holding each microscopic seed fixed.",
        mean_timing_derivative_s=float(derivative.mean()),
        mean_timing_derivative_standard_error_s=float(derivative.std(ddof=1)/np.sqrt(len(derivative))),
        derivative_quantiles_s=np.quantile(derivative,[.01,.05,.16,.5,.84,.95,.99]).tolist(),
        minimum_local_flux_time_derivative=float(rates.min()),
        mean_finite_shift_s=float(advance.mean()),
        mean_difference_from_first_order_s=float(np.mean(advance-derivative)),
        mean_shift_when_site_changes_s=float(np.mean(advance[moved])),
        mean_shift_when_site_retained_s=float(np.mean(advance[~moved])),
        site_change_criterion="Absolute O-point displacement > 0.05 H, evaluated at each branch's threshold crossing.",
        interpretation="The derivative assumes a unique controlling O/X pair locally; finite forcing may change that pair.")
    (ROOT/f"results/{output_stem}.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(ROOT/f"results/{output_stem}.npz",timing_derivative_s=derivative)
    print(json.dumps(out,indent=2))
    plt.rcParams.update({"axes.labelsize":16,"xtick.labelsize":14,"ytick.labelsize":14,"legend.fontsize":11.5})
    def save(fig,ax,name):
        if args.interior_only:name=name.replace("spatial_paired","spatial_interior")
        ax.spines[["top","right"]].set_visible(False);ax.tick_params(top=False,right=False)
        ax.legend(frameon=False);fig.tight_layout();fig.savefig(ROOT/"figures"/name,dpi=320,facecolor="white");plt.close(fig)
    colors=["#2867a6","#c35a28"];labels=["Control","GW-seeded"]
    fig,ax=plt.subplots(figsize=(7,4));p=(np.arange(t.shape[1])+1)/t.shape[1]
    for i in range(2):ax.plot(np.sort(t[i])/3600,p,color=colors[i],ls="-" if i==0 else "--",label=labels[i])
    ax.set_xlim(np.quantile(t[0],[.001,.999])/3600);ax.set_xlabel("Time from formation crossing (h)");ax.set_ylabel("Local crossing probability")
    save(fig,ax,"spatial_paired_crossing_cdf.png")
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(np.sort(advance),p,color=colors[0],label="20,000 paired spatial fields")
    ax.axvline(0,color="#aaaaaa",lw=.7);ax.set_xlim(-1000,1000)
    ax.set_xlabel(r"Advance, $t_0-t_{\rm GW}$ (s)");ax.set_ylabel("Cumulative probability")
    save(fig,ax,"spatial_paired_timing_shift.png")
    fig,ax=plt.subplots(figsize=(7,4));bins=np.linspace(-1,1,41)
    for i in range(2):ax.hist(y[i],bins=bins,weights=np.ones(t.shape[1])/t.shape[1],histtype="step",color=colors[i],lw=1.8,label=labels[i])
    ax.set_xticks([-1,-.5,0,.5,1]);ax.set_xlabel(r"First island position, $y_O/H$");ax.set_ylabel("Probability per bin")
    save(fig,ax,"spatial_paired_first_site.png")
if __name__=="__main__":main()
