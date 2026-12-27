"""Nonlinear MHD with both reflecting-wall parity sectors and common seeds.

Coordinate theta=pi*(y+H)/(2H). Cos(j*theta) spans both physical parity
sectors on [-H,H]. Odd j are unforced by the selected affine GW channel.
"""
from pathlib import Path
import sys,json,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.sparse.linalg import eigs
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from nonlinear_sheet import NonlinearSheet
from run_paired_timing import crossing_time

def islands(m,q,delta,interior_only=False):
    size=4096;mid=m.nx//2
    coeff=np.zeros(size//2+1,complex)
    coeff[:m.harmonics+1]=q[:,0,mid]*size/2;coeff[0]*=2
    flux=np.fft.irfft(coeff,n=size)
    high=np.flatnonzero((flux>np.roll(flux,1))&(flux>=np.roll(flux,-1)))
    low=np.flatnonzero((flux<np.roll(flux,1))&(flux<=np.roll(flux,-1)))
    high=high[high<=size//2] # Physical sheet: theta in [0,pi].
    if interior_only:high=high[(high>0)&(high<size//2)]
    best=None
    for o in high:
        j=np.searchsorted(low,o);left=low[(j-1)%len(low)];right=low[j%len(low)]
        xlevel=max(flux[left],flux[right]);rec=float(flux[o]-xlevel)
        if best is None or rec>best[0]:best=(rec,int(o),float(xlevel))
    rec,o,xlevel=best;angle=2*np.pi*o/size
    profile=np.cos(np.arange(m.harmonics+1)*angle)@q[:,0,:]
    xp=m.x[mid:];equilibrium=-np.logaddexp(xp,-xp)+np.log(2.)
    level=equilibrium+profile[mid:]-xlevel
    j=int(np.flatnonzero(level<=0)[0])
    halfwidth=float(np.interp(0.,level[j-1:j+1][::-1],xp[j-1:j+1][::-1]))
    return dict(max_local_reconnected_flux=rec,flux_halfwidth_over_delta10=float(np.sqrt(2*rec)/delta),
        separatrix_halfwidth_over_delta10=halfwidth/delta,O_point_y_over_H=4*o/size-1,
        island_count=len(high),largest_individual_mode=(int(np.argmax(abs(q[1:,0,mid])))+1)/2,
        highest_band_flux_ratio=float(np.max(abs(q[-16:,0,mid]))/np.max(abs(q[1:,0,mid]))))
def step_pair(m,q,old,n,oldn):
    r=m.step_ratio;rhs=(1+r)*q-r*r/(1+r)*old+m.dt*((1+r)*n-r*oldn)
    new=np.empty_like(q)
    for j,lu in enumerate(m.lu):
        new[:,j]=lu.solve(rhs[:,j].reshape(2,-1).T).T.reshape(2,7,m.nx)
    return new
def main():
    start=time.time();m=NonlinearSheet(N=1201,harmonics=128,n_y=.5)
    even=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())[:64]
    odd=json.loads((ROOT/"results/hot_complementary_parity.json").read_text())[:64]
    linear=[item for duo in zip(odd,even) for item in duo]
    pair=np.load(ROOT/"results/paired_timing.npz")
    full=np.load(ROOT/"results/full_parity_timing.npz")
    ze=np.random.default_rng(240924).standard_normal(200)[:64]
    zo=np.random.default_rng(240925).standard_normal(200)[:64]
    from scipy.special import beta
    gam=np.array([r["gamma_per_s"] for r in linear])
    sig=np.array([r["effective_seed_std"] for r in linear])*np.sqrt(2*gam*10000*beta(gam*10000,.5))
    mean=np.zeros(128);noise=np.empty(128);phase=np.empty(128)
    for i in range(64):
        noise[2*i]=zo[i];noise[2*i+1]=ze[i]
        mean[2*i+1]=pair["mean_seed"][i]
        phase[2*i]=(-1)**(i+1);phase[2*i+1]=(-1)**(i+1)
    seed=np.array([sig*noise,sig*noise+mean])*phase
    th=np.array([r["flux_threshold"] for r in linear])
    tmatch=float(np.min(crossing_time(seed,.04*th,gam,10000.)))
    lc=np.logaddexp(tmatch/10000,-tmatch/10000)-np.log(2.)
    amp=seed*np.exp(gam*10000*lc)
    q=np.zeros((2,129,7,m.nx));lams=[]
    for j in range(1,129):
        val,vec=eigs(m.L[j],k=1,sigma=gam[j-1]*m.ta,tol=1e-9,maxiter=500)
        field=vec[:,0]/vec[m.nx//2,0]
        lams.append(float(val[0].real));q[:,j]=amp[:,j-1,None,None]*field.real.reshape(7,m.nx)
    q=.5*(q+np.array([1,-1,1,-1,1,1,1])[:,None]*q[...,::-1])
    lams=np.array(lams);lref=lams[19]
    delta=(2*lref*m.eta[m.nx//2]/(20*m.k)**2)**.25
    dt=.003/lref;m.prepare_step(dt)
    old=q.copy();old[:,1:]*=np.exp(-lams*dt)[None,:,None,None]
    meta=dict(N=1201,maximum_physical_mode=64,Fourier_harmonics=128,
        even_random_seed=240924,odd_random_seed=240925,realization_index=0,
        matching_time_after_formation_s=tmatch,matching_max_individual_width_over_delta=.2,
        reference_inner_width_m=delta*m.result["a_m"],
        scalar_individual_mode_predicted_advance_s=float(full["control_time_s"][0]-full["GW_time_s"][0]),
        scalar_predicted_first_mode=float(full["control_mode"][0]),
        maximum_eigenvalue_relative_difference=float(np.max(abs(lams/m.ta/gam-1))),
        event="Largest local O-to-neighbor-X magnetic-flux difference on the physical interval [-H,H].",
        source_mass_Msun=1e9,distance_Mpc=100.,formation_time_s=10000.,
        coordinate="theta=pi*(y+H)/(2H); even j map to original cosine modes with factor (-1)^(j/2)",
        time_step_history_s=[dt*m.ta],scope="Both allowed scalar y parities; x tearing parity and z invariance retained.",
        transverse_parity="psi,v,bz,p,rho even; ux,w odd; projected each step")
    print(json.dumps(meta),flush=True)
    np.savez_compressed(ROOT/"results/full_parity_nonlinear_initial.npz",q=q,x=m.x,noise=noise,mean=mean,seed_std=sig,eigenvalues=lams)
    (ROOT/"results/full_parity_nonlinear_initial.json").write_text(json.dumps(dict(metadata=meta),indent=2))
    if "--initial-only" in sys.argv:return
    rows=[];elapsed=0.;stage=0;restore=False
    def save():
        (ROOT/"results/full_parity_nonlinear.json").write_text(json.dumps(dict(metadata=meta,rows=rows),indent=2))
        np.savez_compressed(ROOT/"results/full_parity_nonlinear_final.npz",q=q,old=old,x=m.x,time_s=elapsed,dt=dt)
    with ThreadPoolExecutor(max_workers=2) as pool:
        n=np.array(list(pool.map(m.nonlinear,q)));oldn=np.array(list(pool.map(m.nonlinear,old)))
        for step in range(6001):
            if step%20==0:
                row=dict(time_s=elapsed,control=islands(m,q[0],delta),GW=islands(m,q[1],delta))
                rows.append(row)
                width=max(row[k]["flux_halfwidth_over_delta10"] for k in ["control","GW"])
                if step%200==0:
                    print(json.dumps(dict(step=step,wall_s=time.time()-start,**row)),flush=True);save()
                if width>=1.5:break
                target=.001/lref if width>.8 and stage==0 else (.0005/lref if width>1.2 and stage==1 else dt)
                if target!=dt:
                    ratio=target/dt;dt=target;m.prepare_step(dt,ratio=ratio)
                    stage+=1;restore=True;meta["time_step_history_s"].append(dt*m.ta)
            new=step_pair(m,q,old,n,oldn)
            new=.5*(new+np.array([1,-1,1,-1,1,1,1])[:,None]*new[...,::-1])
            old,q=q,new;oldn,n=n,np.array(list(pool.map(m.nonlinear,new)));elapsed+=dt*m.ta
            if restore:m.prepare_step(dt);restore=False
        save()
    print(json.dumps(dict(completed_steps=step,wall_s=time.time()-start,last=rows[-1])),flush=True)
if __name__=="__main__":main()
