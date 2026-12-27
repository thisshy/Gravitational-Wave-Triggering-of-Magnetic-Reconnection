"""Physics-based variance reduction using a common activity fold-clock proxy.

All reported flare events are from full nonlinear MHD and the B1 radiation
model. The proxy uses linear O/X flux, the same slow loading and an analytic
Airy delay, solely to reduce common-seed sampling noise. Its coefficient is 1.
"""
import time,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import ROOT,OUT,TF,inputs,noise_draws,existing_phases,write_json
from run_spatial_paired_timing import local_flux
from flare_model import parameters

DEST=OUT/'flare_distance'
DISTANCES=[50.,100.,200.,400.,800.]


def fold_clock(seed,gamma,p):
    scale=p['sheet_flux_scale_Wb'];loading=p['background_loading_Wb_s'];deficit=p['initial_trigger_deficit_Wb']
    def amplitudes(t):return seed*np.exp(gamma[None,:]*t[:,None])
    lower=np.zeros(len(seed));upper=np.full(len(seed),deficit/loading)
    for _ in range(32):
        mid=(lower+upper)/2
        flux=2*np.sum(abs(amplitudes(mid)),axis=1)*scale+loading*mid
        hit=flux>=deficit;upper=np.where(hit,mid,upper);lower=np.where(hit,lower,mid)
    lo=lower.copy();hi=lower.copy();done=np.zeros(len(seed),bool)
    for _ in range(600):
        active=~done
        if not active.any():break
        ids=np.flatnonzero(active);candidate=hi[ids]+100
        flux,_=local_flux(amplitudes(np.where(active,hi+100,hi))[active],True)
        hit=flux*scale+loading*candidate>=deficit
        lo[ids]=hi[ids];hi[ids]=candidate;done[ids[hit]]=True
    if not done.all():raise RuntimeError('Activity fold not reached')
    for _ in range(18):
        mid=(lo+hi)/2;flux,_=local_flux(amplitudes(mid),True)
        hit=flux*scale+loading*mid>=deficit
        hi=np.where(hit,mid,hi);lo=np.where(hit,lo,mid)
    plus,_=local_flux(amplitudes(hi+5),True)
    minus,_=local_flux(amplitudes(hi-5),True)
    slope=(plus-minus)*scale/10+loading
    if np.any(slope<=0):raise RuntimeError('A positive first-fold slope is required')
    rate=slope/p['trigger_flux_scale_Wb']
    # Overdamped fold: zeta*tau*xidot=rate*t+sqrt(3)*xi^2.
    delay=2.338107410459767*(p['damping']**2*p['alfven_time_s']**2/(np.sqrt(3)*rate))**(1/3)
    return hi,hi+delay


def run_distance(distance):
    path=DEST/f'matched_fold_D{distance:g}.npz'
    if path.exists():return dict(distance_Mpc=distance,reused=True)
    started=time.time();p=parameters()
    gamma,sigma,c,parity,_,_=inputs(64)
    discrete=np.load(ROOT/'results/full_parity_nonlinear_initial.npz')['eigenvalues']/.01
    growth=np.exp(gamma*TF*(np.logaddexp(140000/TF,-140000/TF)-np.log(2.)))
    z=noise_draws(20000,64);angles=existing_phases(20000)
    folds=[];clocks=[]
    for start in range(0,len(z),128):
        zz=z[start:start+128]
        mean=(100/distance)*np.real(c*np.exp(1j*angles[start:start+len(zz),None]))
        seed=(sigma*zz+np.array([0.,1.,-1.])[:,None,None]*mean)*parity*growth
        fold,clock=fold_clock(seed.reshape(-1,128),discrete,p)
        folds.append(fold.reshape(3,len(zz)));clocks.append(clock.reshape(3,len(zz)))
        if start%2560==0:
            print(json.dumps(dict(reference='activity_fold',distance_Mpc=distance,samples_done=start+len(zz),wall_s=time.time()-started)),flush=True)
    np.savez_compressed(path,time_s=np.concatenate(clocks,axis=1),fold_time_s=np.concatenate(folds,axis=1),phase_rad=angles)
    return dict(distance_Mpc=distance,wall_s=time.time()-started)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:results=list(pool.map(run_distance,DISTANCES))
    write_json(DEST/'fold_reference_completion.json',dict(results=results,
         proxy='Linear 128-mode O/X flux with identical activity fold condition and overdamped Airy delay',
         status='Statistical control variate only, not a replacement for nonlinear B1 events'))


if __name__=='__main__':main()
