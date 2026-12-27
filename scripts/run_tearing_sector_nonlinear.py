"""Continue the fixed paired sample in its invariant transverse tearing sector."""
from pathlib import Path
import sys,json,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from nonlinear_sheet import NonlinearSheet
from run_full_parity_nonlinear import islands,step_pair

def tearing_projection(q):
    signs=np.array([1,-1,1,-1,1,1,1])[:,None]
    return .5*(q+signs*q[...,::-1])

def main():
    start=time.time();m=NonlinearSheet(N=1201,harmonics=128,n_y=.5)
    initial=np.load(ROOT/"results/full_parity_nonlinear_initial.npz")
    q=tearing_projection(initial["q"]);lams=initial["eigenvalues"];lref=lams[19]
    meta_path=ROOT/"results/full_parity_nonlinear_initial.json"
    if not meta_path.exists():meta_path=ROOT/"results/full_parity_nonlinear.json"
    meta=json.loads(meta_path.read_text())["metadata"].copy()
    delta=meta["reference_inner_width_m"]/m.result["a_m"]
    dt=.003/lref;m.prepare_step(dt)
    old=q.copy();old[:,1:]*=np.exp(-lams*dt)[None,:,None,None]
    meta.update(transverse_parity="psi,v,bz,p,rho even; ux,w odd; projection each step",
        time_step_history_s=[dt*m.ta],
        supersedes="Unprojected run developed an odd-x zero harmonic outside the stated tearing sector.")
    name="full_parity_nonlinear_tearing";rows=[];elapsed=0.;stage=0;restore=False
    def save():
        (ROOT/"results"/(name+".json")).write_text(json.dumps(dict(metadata=meta,rows=rows),indent=2))
        np.savez_compressed(ROOT/"results"/(name+"_final.npz"),q=q,old=old,x=m.x,time_s=elapsed,dt=dt)
    print(json.dumps(meta),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        n=np.array(list(pool.map(m.nonlinear,q)));oldn=np.array(list(pool.map(m.nonlinear,old)))
        for step in range(6001):
            if step%20==0:
                row=dict(time_s=elapsed,control=islands(m,q[0],delta),GW=islands(m,q[1],delta))
                rows.append(row);width=max(row[k]["flux_halfwidth_over_delta10"] for k in ["control","GW"])
                if step%200==0:
                    print(json.dumps(dict(step=step,wall_s=time.time()-start,**row)),flush=True);save()
                if width>=1.5:break
                target=.001/lref if width>.8 and stage==0 else (.0005/lref if width>1.2 and stage==1 else dt)
                if target!=dt:
                    ratio=target/dt;dt=target;m.prepare_step(dt,ratio=ratio)
                    stage+=1;restore=True;meta["time_step_history_s"].append(dt*m.ta)
            new=tearing_projection(step_pair(m,q,old,n,oldn))
            old,q=q,new;oldn,n=n,np.array(list(pool.map(m.nonlinear,new)));elapsed+=dt*m.ta
            if restore:m.prepare_step(dt);restore=False
        save()
    print(json.dumps(dict(completed_steps=step,wall_s=time.time()-start,last=rows[-1])),flush=True)
if __name__=="__main__":main()
