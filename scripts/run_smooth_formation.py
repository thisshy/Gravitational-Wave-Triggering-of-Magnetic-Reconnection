"""Smooth scalar formation history, using a tanh crossing of the growth rate.

No assertion that this is a derived time-dependent MHD equilibrium.
The same physical formation time is used for all 200 modes.
"""
from pathlib import Path
import sys,json,numpy as np
from scipy.signal import fftconvolve
from scipy.special import beta,ndtr,betainc
from scipy.optimize import differential_evolution,brentq
ROOT=Path(__file__).resolve().parents[1]
def logcosh(x):
    return np.logaddexp(x,-x)-np.log(2.)
def main():
    M=1e9;masssec=4.9254909476412675e-6*M
    wave=np.load(ROOT/"results/oscillatory_rate_reference.npz")
    t=wave["time_s"]*M/1e6;u=wave["strain_rate"];dt=float(t[1]-t[0])
    hdd=(u[:-4]-8*u[1:-3]+8*u[3:-1]-u[4:])/(12*dt);tw=t[2:-2]
    rr=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())
    gam=np.array([r["gamma_per_s"] for r in rr])
    b=np.array([r["C"][0]*r["a_m"]/r["vA_m_s"] for r in rr])
    sig0=np.array([r["effective_seed_std"] for r in rr])
    th=np.array([r["flux_threshold"] for r in rr])
    birth=np.arange(-150.,150.001,.25)*masssec
    rows=[]
    for Tf in [1000.,10000.,100000.]:
        pad=40/gam.min()+10*Tf
        mask=(tw>=birth.min()-pad)&(tw<=birth.max()+pad)
        tx=tw[mask];dd=hdd[mask]
        n=int(np.ceil(pad/dt));ss=np.arange(-n,n+1)*dt
        seed=[]
        for g,bb in zip(gam,b):
            kernel=np.exp(-g*Tf*logcosh(ss/Tf))
            response=bb*fftconvolve(dd,kernel,mode="same")*dt
            seed.append(np.interp(birth,tx,response.real)+1j*np.interp(birth,tx,response.imag))
        seed=np.array(seed)
        sig=sig0*np.sqrt(2*gam*Tf*beta(gam*Tf,.5))
        def cdf_at(tobs,r):
            x=th/sig*np.exp(-gam*Tf*logcosh(tobs/Tf))
            p=ndtr(r-x)+ndtr(-r-x)
            return -np.expm1(np.sum(np.log1p(-np.minimum(p,1-1e-16))))
        med=brentq(lambda t:cdf_at(t,0)-.5,1.,2e6)
        def objective(par):
            born,phase,tobs=par
            j=np.clip(np.searchsorted(birth,born)-1,0,len(birth)-2)
            w=(born-birth[j])/(birth[j+1]-birth[j])
            mean=((1-w)*seed[:,j]+w*seed[:,j+1])*np.exp(1j*phase)
            return -(cdf_at(tobs,mean.real/sig)-cdf_at(tobs,0))
        opt=differential_evolution(objective,[(birth[0],birth[-1]),(0,np.pi),(.85*med,1.15*med)],
              seed=702,popsize=12,maxiter=120,tol=1e-8,polish=True)
        # Fraction of the rescaled diffusion remaining after the comparison time.
        tt=float(opt.x[2])
        max_remaining=float(np.max(.5*betainc(gam*Tf,.5,np.exp(-2*logcosh(tt/Tf)))))
        born=float(opt.x[0]);future=tx>born+tt
        tail=max(abs(bb)*np.sum(np.exp(-g*Tf*logcosh((tx[future]-born)/Tf))*abs(dd[future]))*dt/sn
                 for g,bb,sn in zip(gam,b,sig))
        out=dict(formation_time_s=Tf,baseline_median_s=med,
           attained_late_cdf_change=float(-opt.fun),birth_time_relative_peak_s=float(opt.x[0]),
           polarization_phase_rad=float(opt.x[1]),observation_time_after_crossing_s=tt,
           optimization_success=bool(opt.success),maximum_unaccumulated_noise_fraction=float(max_remaining),
           maximum_future_force_bound_over_noise=float(tail),
           n10_modewise_max_seed_over_noise=float(max(abs(seed[9]))/sig[9]))
        rows.append(out);print(json.dumps(out),flush=True)
        np.savez_compressed(ROOT/"results"/f"hot_smooth_formation_T{Tf:g}.npz",
            birth_time_s=birth,complex_rescaled_seed=seed,rescaled_seed_std=sig)
    result=dict(M_Msun=M,distance_Mpc=100.,gamma_history="gamma(t)=gamma_infinity*tanh(t/Tf)",
                forcing_and_diffusion="fixed b,D; scalar normal form, not a forming MHD equilibrium",
                rows=rows)
    (ROOT/"results/hot_smooth_formation.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
