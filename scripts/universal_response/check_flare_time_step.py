"""One archived late-trajectory comparison before increasing a uniform step.

This is a single prescribed check, not a convergence scan. No old results are
modified. The target is 0.004/lambda_ref, with a finer fallback above 1.8 delta.
"""
import time,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import ROOT,OUT,write_json
from flare_sheet import FastSheet
from flare_model import parameters,integrate
from run_full_parity_nonlinear import islands
from run_tearing_sector_nonlinear import tearing_projection


def main():
    started=time.time();m=FastSheet(N=1201,harmonics=128,n_y=.5)
    source=ROOT/'results/nonlinear_interior_reversed/sample_00'
    with np.load(str(source)+'_final.npz') as z:q=z['q'].copy();elapsed=float(z['time_s'])
    lref=float(np.load(str(source)+'_initial.npz')['eigenvalues'][19])
    meta=json.loads(source.with_suffix('.json').read_text())['metadata']
    delta=meta['reference_inner_width_m']/m.result['a_m']
    original=np.load(ROOT/'results/coupled_flare_positive_case/lightcurves.npz')
    oldtime=original['local_time_s'];originalphi=np.stack((original['local_flux_control_Wb'],original['local_flux_GW_Wb']))
    end=float(oldtime[-1]);dt=.004/lref
    p=parameters();recordtime=[elapsed];recordphi=[[islands(m,branch,delta,True)['max_local_reconnected_flux']*p['sheet_flux_scale_Wb'] for branch in q]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        n=np.array(list(pool.map(m.nonlinear,q)))
        from scipy.sparse import eye
        from scipy.sparse.linalg import splu
        identity=eye(7*m.nx,format='csc')
        factors=[splu(identity-dt*operator) for operator in m.L]
        new=np.empty_like(q)
        for j,factor in enumerate(factors):
            new[:,j]=factor.solve((q[:,j]+dt*n[:,j]).reshape(2,-1).T).T.reshape(2,7,m.nx)
        del factors
        old,q=q,tearing_projection(new);oldn,n=n,np.array(list(pool.map(m.nonlinear,q)));elapsed+=dt*m.ta
        m.prepare_step(dt)
        step=1
        while True:
            recordtime.append(elapsed);recordphi.append([islands(m,branch,delta,True)['max_local_reconnected_flux']*p['sheet_flux_scale_Wb'] for branch in q])
            if elapsed>=end-1e-7:break
            target=min(.004/lref,(end-elapsed)/m.ta)
            if target!=dt:
                m.prepare_step(target,ratio=target/dt);dt=target
            ratio=m.step_ratio
            rhs=(1+ratio)*q-ratio**2/(1+ratio)*old+dt*((1+ratio)*n-ratio*oldn)
            new=np.empty_like(q)
            for j,factor in enumerate(m.lu):
                new[:,j]=factor.solve(rhs[:,j].reshape(2,-1).T).T.reshape(2,7,m.nx)
            old,q=q,tearing_projection(new);oldn,n=n,np.array(list(pool.map(m.nonlinear,q)))
            elapsed+=dt*m.ta;step+=1
            if m.step_ratio!=1.:m.prepare_step(dt)
            if step%50==0:print(json.dumps(dict(check_step=step,time_s=elapsed,wall_s=time.time()-started)),flush=True)
    rt=np.array(recordtime);rp=np.array(recordphi).T
    before=oldtime<rt[0]-1e-8
    combinedtime=np.r_[oldtime[before],rt]
    combinedphi=np.column_stack((originalphi[:,before],rp))
    control=integrate(oldtime,originalphi,p)['branch_statistics']
    checked=integrate(combinedtime,combinedphi,p)['branch_statistics']
    errors=np.array([c['B1_time_s'] for c in checked])-np.array([c['B1_time_s'] for c in control])
    with np.load(ROOT/'results/selected_energy_release/checkpoint.npz') as z:reference=z['q']
    field_error=float(np.linalg.norm(q-reference)/np.linalg.norm(reference))
    flux_error=float(max(np.max(abs(np.interp(oldtime[~before],rt,rp[i])-originalphi[i,~before])/originalphi[i,~before]) for i in range(2)))
    report=dict(step_seconds=.004/lref*m.ta,steps=step,wall_s=time.time()-started,
                B1_time_error_s=errors.tolist(),B1_advance_error_s=float(errors[0]-errors[1]),
                maximum_relative_flux_error=flux_error,relative_final_field_error=field_error,
                passed=bool(np.max(abs(errors))<1 and abs(errors[0]-errors[1])<.3 and flux_error<2e-4 and field_error<1e-3))
    write_json(OUT/'flare_distance/time_step_comparison.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
