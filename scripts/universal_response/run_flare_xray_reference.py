"""Variance-reduction reference with linear flux and the actual B1 clock.

The active-region and radiation equations match those used on nonlinear MHD
histories. The reference starts on the stable branch 6000 s before its fold,
after which the initial-memory contribution decays. Any reference error is
removed by the matched nonlinear correction, with fixed coefficient 1.
"""
import argparse,time,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import ROOT,OUT,TF,inputs,noise_draws,existing_phases,write_json
from run_spatial_paired_timing import local_flux
from flare_model import parameters,integrate

DEST=OUT/'flare_distance'
DISTANCES=[50.,100.,200.,400.,800.]


def reference_times(seed, folds, discrete, p):
    """Linear O/X magnetic flux with the same nonlinear activity and radiation clock."""
    if np.any(folds<6000):raise RuntimeError('Reference start precedes MHD matching')
    offsets=folds-6000
    relative=np.arange(0.,10000.1,100.)
    phi=[]
    for t in relative:
        amp=seed*np.exp(discrete[None,:]*(offsets[:,None]+t))
        value,_=local_flux(amp,True)
        phi.append(value*p['sheet_flux_scale_Wb'])
    phi=np.array(phi).T
    f0=p['critical_f']+(phi[:,0]+p['background_loading_Wb_s']*offsets-p['initial_trigger_deficit_Wb'])/p['trigger_flux_scale_Wb']
    if np.any(abs(3*np.sqrt(3)/2*f0)>=1):raise RuntimeError('Reference must start on a stable branch')
    x0=-2/np.sqrt(3)*np.cos(np.arccos(-3*np.sqrt(3)/2*f0)/3)
    flare=integrate(relative,phi,p,initial_displacement=x0,loading_time_offset=offsets,cadence=2.)
    tt=[r['B1_time_s'] for r in flare['branch_statistics']]
    if any(t is None for t in tt):raise RuntimeError('B1 statistical reference did not finish')
    return np.array(tt)+offsets


def run_distance(distance,samples=20000):
    path=DEST/f'matched_xray_D{distance:g}_n{samples}.npz'
    if path.exists():return dict(distance_Mpc=distance,reused=True)
    started=time.time();p=parameters()
    gamma,sigma,c,parity,_,_=inputs(64)
    discrete=np.load(ROOT/'results/full_parity_nonlinear_initial.npz')['eigenvalues']/.01
    growth=np.exp(gamma*TF*(np.logaddexp(140000/TF,-140000/TF)-np.log(2.)))
    z=noise_draws(samples,64);angles=existing_phases(samples)
    folddata=np.load(DEST/f'matched_fold_D{distance:g}.npz')['fold_time_s'][:,:samples]
    clocks=[]
    for start in range(0,len(z),128):
        zz=z[start:start+128]
        mean=(100/distance)*np.real(c*np.exp(1j*angles[start:start+len(zz),None]))
        seed=((sigma*zz+np.array([0.,1.,-1.])[:,None,None]*mean)*parity*growth).reshape(-1,128)
        folds=folddata[:,start:start+len(zz)].ravel()
        clocks.append(reference_times(seed, folds, discrete, p).reshape(3,len(zz)))
        if start%1280==0:
            print(json.dumps(dict(reference='linear_flux_actual_B1',distance_Mpc=distance,samples_done=start+len(zz),wall_s=time.time()-started)),flush=True)
    np.savez_compressed(path,time_s=np.concatenate(clocks,axis=1),phase_rad=angles)
    return dict(distance_Mpc=distance,samples=samples,wall_s=time.time()-started)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--samples',type=int,default=20000)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=5) as pool:
        futures=[pool.submit(run_distance,d,args.samples) for d in DISTANCES]
        results=[f.result() for f in futures]
    write_json(DEST/f'xray_reference_completion_n{args.samples}.json',results)
    if args.samples==16:
        for d in DISTANCES:
            tt=np.load(DEST/f'matched_xray_D{d:g}_n16.npz')['time_s']
            linear=tt[0]-tt[1:].mean(axis=0)
            actual=np.array([json.loads((DEST/f'sample_{i:02d}_complete.json').read_text())['B1_phase_pair_mean_advance_s'][DISTANCES.index(d)] for i in range(16)])
            print(json.dumps(dict(distance_Mpc=d,correction_mean_s=float((actual-linear).mean()),correction_SE_s=float((actual-linear).std(ddof=1)/4),correlation=float(np.corrcoef(actual,linear)[0,1]))),flush=True)


if __name__=='__main__':main()
