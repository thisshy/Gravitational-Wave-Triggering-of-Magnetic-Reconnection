"""Uniform projected-waveform phase average for the fixed interior event.

Each original microscopic realization is paired with one independent uniform
phase and its antipode. The two antipodal outcomes form one statistical unit.
This averages projected complex-waveform phase at fixed arrival time and
spatial channel, not source direction or self-consistent sheet formation.
"""
from pathlib import Path
import json,time,numpy as np
from scipy.special import beta
from run_spatial_paired_timing import crossing,TF,BATCH
ROOT=Path(__file__).resolve().parents[1]
def main():
    started=time.time()
    baseline=json.loads((ROOT/"results/spatial_interior_timing.json").read_text())
    control=np.load(ROOT/"results/spatial_interior_timing.npz")
    t0=control["time_s"][0];y0=control["site"][0];samples=len(t0)
    even=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())
    odd=json.loads((ROOT/"results/hot_complementary_parity.json").read_text())
    rows=[r for duo in zip(odd,even) for r in duo]
    gamma=np.array([r["gamma_per_s"] for r in rows])
    sigma=np.array([r["effective_seed_std"] for r in rows])*np.sqrt(2*gamma*TF*beta(gamma*TF,.5))
    history=json.loads((ROOT/"results/hot_smooth_formation.json").read_text())
    case=next(r for r in history["rows"] if r["formation_time_s"]==TF)
    source=np.load(ROOT/"results/hot_smooth_formation_T10000.npz")
    birth=case["birth_time_relative_peak_s"];grid=source["birth_time_s"]
    j=np.searchsorted(grid,birth)-1;weight=(birth-grid[j])/(grid[j+1]-grid[j])
    complex_seed=(1-weight)*source["complex_rescaled_seed"][:,j]+weight*source["complex_rescaled_seed"][:,j+1]
    erng=np.random.default_rng(240924);orng=np.random.default_rng(240925)
    angle=np.random.default_rng(240926).uniform(0,2*np.pi,samples)
    spatial_phase=np.repeat((-1.)**np.arange(1,201),2)
    times=[];sites=[]
    for start in range(0,samples,BATCH):
        n=min(BATCH,samples-start);z=np.empty((n,400))
        z[:,1::2]=erng.standard_normal((n,200));z[:,0::2]=orng.standard_normal((n,200))
        mean=np.zeros((n,400));mean[:,1::2]=np.real(np.exp(1j*angle[start:start+n,None])*complex_seed)
        seeds=(sigma*z)[None,:,:]+np.array([1.,-1.])[:,None,None]*mean
        tt,yy=crossing(seeds.reshape(-1,400)*spatial_phase,gamma,baseline["threshold"],interior_only=True)
        times.append(tt.reshape(2,n));sites.append(yy.reshape(2,n))
        if start%(10*BATCH)==0:print(json.dumps(dict(samples_done=start+n,wall_s=time.time()-started)),flush=True)
    t=np.concatenate(times,axis=1);y=np.concatenate(sites,axis=1)
    advance=t0[None,:]-t;paired_advance=advance.mean(axis=0)
    clock=baseline["baseline_median_s"]
    delta=(t<=clock).mean(axis=0)-(t0<=clock)
    advance_probability=(advance>0).mean(axis=0)
    def mean_se(x):
        return dict(mean=float(x.mean()),standard_error=float(x.std(ddof=1)/np.sqrt(samples)))
    out=dict(noise_realizations=samples,phase_draws=samples,forced_trajectories=2*samples,
        phase_random_seed=240926,phase_distribution="Uniform [0,2pi), with paired antipodal phases.",
        phase_averaged_advance_s=mean_se(paired_advance),
        phase_averaged_cdf_difference=mean_se(delta),
        phase_averaged_probability_of_advance=mean_se(advance_probability),
        probability_site_shift_over_0p05H=mean_se((abs(y-y0)>.05).mean(axis=0)),
        fixed_birth_relative_peak_s=float(birth),fixed_control_median_s=float(clock),
        source_detector_mass_Msun=1e9,source_distance_Mpc=100.,
        scope="Linear interior spatial event. Uniform projected-waveform phase at the previously selected arrival time, within one fixed spatial channel. Neither arrival-time nor sky-direction average; no new nonlinear ensemble.",
        uncertainty="Standard errors across independent noise/phase units, after averaging each antipodal pair.",
        wall_s=time.time()-started)
    np.savez_compressed(ROOT/"results/interior_phase_average.npz",phase_rad=angle,time_s=t,site=y,
        paired_phase_averaged_advance_s=paired_advance,paired_cdf_difference=delta)
    (ROOT/"results/interior_phase_average.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2),flush=True)
if __name__=="__main__":main()
