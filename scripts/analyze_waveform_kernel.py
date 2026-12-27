"""Population weak-drive timing kernel for arbitrary incident waveforms."""
from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import beta,loggamma,gammaln
from analyze_spatial_paired_timing import geometry
from run_spatial_paired_timing import SIZE,TF
ROOT=Path(__file__).resolve().parents[1]
def main():
    data=np.load(ROOT/"results/spatial_interior_timing.npz");times=data["time_s"][0]
    even=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())
    odd=json.loads((ROOT/"results/hot_complementary_parity.json").read_text())
    modes=[r for duo in zip(odd,even) for r in duo]
    gamma=np.array([r["gamma_per_s"] for r in modes])
    sigma=np.array([r["effective_seed_std"] for r in modes])*np.sqrt(2*gamma*TF*beta(gamma*TF,.5))
    phase=np.repeat((-1.)**np.arange(1,201),2);j=np.arange(1,401)
    erng=np.random.default_rng(240924);orng=np.random.default_rng(240925);weights=[]
    for start in range(0,len(times),128):
        tt=times[start:start+128];n=len(tt);z=np.empty((n,400))
        z[:,1::2]=erng.standard_normal((n,200));z[:,0::2]=orng.standard_normal((n,200))
        G=np.exp(gamma*TF*(np.logaddexp(tt[:,None]/TF,-tt[:,None]/TF)-np.log(2)))
        a=sigma*z*phase*G;ox=geometry(a,interior_only=True)
        c=np.cos(2*np.pi/SIZE*ox[:,0,None]*j)-np.cos(2*np.pi/SIZE*ox[:,1,None]*j)
        rate=np.sum(a*c*gamma*np.tanh(tt[:,None]/TF),axis=1)
        weights.append((G*c*phase/rate[:,None])[:,1::2])
    W=np.concatenate(weights);Q=W.mean(axis=0)
    covariance_of_mean=np.cov(W,rowvar=False,ddof=1)/len(W)
    g=gamma[1::2];b=np.array([r["C"][0] for r in even])*.01;p=g*TF
    frequency=np.logspace(-7,-3,401);omega=2*np.pi*frequency
    # Fourier transform of cosh(t/Tf)^(-p), obtained by a beta integral.
    logI=np.log(TF)+(p[:,None]-1)*np.log(2)+2*np.real(loggamma((p[:,None]+1j*omega*TF)/2))-gammaln(p)[:,None]
    modal_transfer=-omega**2*np.exp(logI)*b[:,None]
    response=Q@modal_transfer
    standard_error=np.sqrt(np.maximum(np.einsum("if,ij,jf->f",modal_transfer,covariance_of_mean,modal_transfer),0))
    t=np.linspace(-1e5,1e5,2001)
    inverse_G=np.exp(-p[:,None]*(np.logaddexp(t/TF,-t/TF)-np.log(2)))
    K=(Q*b)@inverse_G
    K2=(Q*b)@(inverse_G*(g[:,None]**2-g[:,None]*(g[:,None]+1/TF)/np.cosh(t/TF)**2))
    selected_mean=np.load(ROOT/"results/paired_timing.npz")["mean_seed"]
    individual=W@selected_mean
    peak=int(np.argmax(abs(response)))
    out=dict(samples=len(W),event="Interior O-point flux threshold",
        kernel_definition="d<advance>/d(epsilon)|0 = integral K(t) hdd(t) dt = integral K''(t) h(t) dt. K=sum Q_n b_n/G_n; Q_n is the unforced local O/X timing sensitivity.",
        selected_waveform_weak_response_s=float(individual.mean()),
        selected_waveform_response_standard_error_s=float(individual.std(ddof=1)/np.sqrt(len(W))),
        maximum_sampled_absolute_harmonic_response_s_per_unit_strain=float(abs(response[peak])),
        frequency_at_sampled_maximum_Hz=float(frequency[peak]),
        standard_error_at_sampled_maximum=float(standard_error[peak]),
        assumptions="Weak forcing, fixed unique controlling O/X pair at zero drive, fixed background and scalar history. Harmonic transfer is a Fourier susceptibility, not a finite astrophysical burst prediction. Boundary terms vanish for bounded waveforms and derivatives.",
        symmetry="K(t) is even for the symmetric tanh formation history. The zero-frequency timing response vanishes through the tidal second derivative.")
    (ROOT/"results/interior_waveform_kernel.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(ROOT/"results/interior_waveform_kernel.npz",mode_number=np.arange(1,201),gamma_per_s=g,b_s=b,mean_timing_weight=Q,
        timing_weight_covariance_of_mean=covariance_of_mean,time_s=t,kernel_s2=K,kernel_second_derivative=K2,
        frequency_Hz=frequency,response_s_per_strain=response,response_standard_error=standard_error)
    plt.rcParams.update({"axes.labelsize":16,"xtick.labelsize":14,"ytick.labelsize":14,"legend.fontsize":11.5})
    fig,ax=plt.subplots(figsize=(7,4))
    # A fixed 1e-15 strain only sets readable vertical units for the linear susceptibility.
    unit=1e-15;ax.semilogx(frequency,unit*response,color="#2867a6",lw=1.8,label=r"Linear response, $h_0=10^{-15}$")
    ax.fill_between(frequency,unit*(response-standard_error),unit*(response+standard_error),color="#2867a6",alpha=.18,label="Monte Carlo standard error")
    ax.axhline(0,color="#999999",lw=.8);ax.set_xlabel("Fourier frequency (Hz)");ax.set_ylabel("Mean timing response (s)")
    ax.spines[["top","right"]].set_visible(False);ax.tick_params(top=False,right=False);ax.legend(frameon=False,loc="lower left")
    fig.tight_layout();fig.savefig(ROOT/"figures/interior_waveform_response.png",dpi=320,facecolor="white");plt.close(fig)
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
