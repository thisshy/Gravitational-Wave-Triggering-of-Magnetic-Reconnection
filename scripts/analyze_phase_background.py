"""Noise ceiling after mixing a uniformly unknown projected waveform phase.

Convexity of total variation, applied after grouping antipodal phases, gives
a quadratic weak-signal ceiling. No observed solar force PSD is assumed.
"""
from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import beta,erf,ndtr,loggamma,gammaln
from scipy.integrate import quad
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
ROOT=Path(__file__).resolve().parents[1]

def symmetric_shift_tv(rho):
    rho=np.asarray(rho)
    result=np.empty_like(rho)
    small=rho<1e-3
    result[small]=np.exp(-.5)/np.sqrt(2*np.pi)*(rho[small]**2-rho[small]**4/6)
    r=rho[~small];x=r*r/2
    threshold=(x+np.log1p(np.sqrt(-np.expm1(-2*x))))/r
    result[~small]=ndtr(r-threshold)+ndtr(-r-threshold)-2*ndtr(-threshold)
    return result

def mechanical_frequency_window(gamma):
    p=gamma*1e4
    def density(x):
        log_transform=(p-1)*np.log(2)+2*np.real(loggamma((p+1j*x)/2))-gammaln(p)
        return np.exp(2*log_transform)/(np.pi*beta(p,.5))
    quantiles={str(q):brentq(lambda xx:quad(density,0,xx,epsabs=1e-11)[0]-q,0,40)/(2*np.pi*1e4)
               for q in [.5,.9,.99]}
    low=2*np.pi*1e4*2e-4
    fraction=quad(density,low,low+40,epsabs=1e-30,epsrel=1e-9)[0]
    return dict(mode_number=10,formation_time_s=1e4,p=p,
        white_acceleration_variance_frequency_quantiles_Hz=quantiles,
        fraction_of_white_acceleration_seed_variance_above_0p2mHz=fraction,
        scope="Representative n=10 mechanical-force filter, not the total multimode signal kernel or a measurement of coronal power.")

def main():
    modes=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())
    gamma=np.array([r["gamma_per_s"] for r in modes]);Tf=1e4;H=1e8
    sigma=np.array([r["effective_seed_std"] for r in modes])*np.sqrt(2*gamma*Tf*beta(gamma*Tf,.5))
    coupling=-2*np.array([r["C"][0] for r in modes])*.01/H
    kernel=.5*coupling[:,None]*coupling[None,:]*Tf*beta((gamma[:,None]+gamma[None,:])*Tf/2,.5)
    white=kernel/sigma[:,None]/sigma[None,:];reference=1/np.max(np.diag(white))
    values,basis=np.linalg.eigh(white*reference);values=np.maximum(values,0.)
    history=json.loads((ROOT/"results/hot_smooth_formation.json").read_text())
    case=next(r for r in history["rows"] if r["formation_time_s"]==Tf)
    data=np.load(ROOT/"results/hot_smooth_formation_T10000.npz")
    grid=data["birth_time_s"];birth=case["birth_time_relative_peak_s"]
    j=np.searchsorted(grid,birth)-1;w=(birth-grid[j])/(grid[j+1]-grid[j])
    c=(1-w)*data["complex_rescaled_seed"][:,j]+w*data["complex_rescaled_seed"][:,j+1]
    U=basis.T@(np.column_stack([c.real,-c.imag])/sigma[:,None])
    selected=np.array([np.cos(case["polarization_phase_rad"]),np.sin(case["polarization_phase_rad"])])
    points,weights=leggauss(256);theta=(points+1)*np.pi/4;weights=weights/2
    def evaluate(psd):
        gram=U.T@(U/(1+psd/reference*values)[:,None])
        lam=np.maximum(np.linalg.eigvalsh(gram),0.)
        r=np.sqrt(lam[0]*np.cos(theta)**2+lam[1]*np.sin(theta)**2)
        bound=float(weights@symmetric_shift_tv(r))
        r_selected=np.sqrt(selected@gram@selected)
        return bound,float(erf(r_selected/(2*np.sqrt(2)))),lam.tolist()
    rows=[]
    for target in [.1,.05,.01]:
        logroot=brentq(lambda power:evaluate(reference*10**power)[0]-target,-2,8)
        psd=reference*10**logroot
        rows.append(dict(target_probability_difference=target,
            necessary_maximum_white_acceleration_ASD=float(np.sqrt(psd)),
            gram_eigenvalues=evaluate(psd)[2]))
    asd=np.logspace(-14,-9,301);evaluations=[evaluate(a*a) for a in asd]
    out=dict(formation_time_s=Tf,fixed_birth_s=float(birth),
        phase_distribution="Uniform projected complex-waveform phase [0,2pi), fixed arrival time and spatial channel.",
        background="Shared Gaussian white acceleration a_y=a_end*y/H; one-sided PSD S_a.",
        bound="TV(phase mixture, control) <= phase average TV(equal +/- Gaussian shift, control). Applies to phase-blind events under common subsequent dynamics.",
        necessary_conditions=rows,
        benchmarks=[dict(acceleration_ASD=a,phase_averaged_probability_ceiling=evaluate(a*a)[0],
            fixed_selected_waveform_ceiling=evaluate(a*a)[1]) for a in [1e-12,1e-11,1e-10]],
        scope="Necessary conditions only; neither a measured coronal noise spectrum nor an actual-event probability estimate.",
        microscopic_only_phase_ceiling=evaluate(0)[0])
    (ROOT/"results/phase_background_ceiling.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(ROOT/"results/phase_background_ceiling.npz",acceleration_ASD=asd,
        phase_ceiling=np.array([r[0] for r in evaluations]),
        selected_fixed_phase_ceiling=np.array([r[1] for r in evaluations]))
    plt.rcParams.update({"axes.labelsize":16,"xtick.labelsize":14,"ytick.labelsize":14,"legend.fontsize":11.5})
    fig,ax=plt.subplots(figsize=(7,4))
    ax.loglog(asd,[r[1] for r in evaluations],color="#999999",ls="--",lw=1.5,label="Selected fixed waveform")
    ax.loglog(asd,[r[0] for r in evaluations],color="#2867a6",lw=1.8,label="Uniform phase: upper bound")
    ax.axhline(.01,color="#bc543d",ls=":",lw=1.2,label="One percentage point")
    ax.set_xlabel(r"Acceleration ASD (m s$^{-2}$ Hz$^{-1/2}$)")
    ax.set_ylabel(r"Upper bound on $|\Delta P|$")
    ax.spines[["top","right"]].set_visible(False);ax.tick_params(top=False,right=False)
    ax.legend(frameon=False,loc="lower left");fig.tight_layout()
    fig.savefig(ROOT/"figures/phase_background_ceiling.png",dpi=320,facecolor="white");plt.close(fig)
    (ROOT/"results/mechanical_frequency_window.json").write_text(json.dumps(mechanical_frequency_window(gamma[9]),indent=2))
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
