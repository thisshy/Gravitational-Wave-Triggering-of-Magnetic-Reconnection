"""Predetermined samples 3--15 for the nonlinear correction to paired onset time."""
from pathlib import Path
import sys,json,time,numpy as np
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from scipy.special import beta
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from nonlinear_sheet import NonlinearSheet
from run_full_parity_nonlinear import islands,step_pair
from run_tearing_sector_nonlinear import tearing_projection
from run_paired_timing import crossing_time

def run_case(index,interior_only=False,source_scale=1.):
    start=time.time();m=NonlinearSheet(N=1201,harmonics=128,n_y=.5)
    initial=np.load(ROOT/"results/full_parity_nonlinear_initial.npz")
    lams=initial["eigenvalues"];lref=lams[19]
    fields=tearing_projection(initial["q"][0,1:]/initial["q"][0,1:,0,m.nx//2,None,None])
    even=json.loads((ROOT/"results/hot_radiative_modes.json").read_text())[:64]
    odd=json.loads((ROOT/"results/hot_complementary_parity.json").read_text())[:64]
    modes=[r for pair in zip(odd,even) for r in pair];gam=np.array([r["gamma_per_s"] for r in modes])
    sig=np.array([r["effective_seed_std"] for r in modes])*np.sqrt(2*gam*10000*beta(gam*10000,.5))
    ze=np.random.default_rng(240924).standard_normal((index+1,200))[-1,:64]
    zo=np.random.default_rng(240925).standard_normal((index+1,200))[-1,:64]
    z=np.empty(128);z[1::2]=ze;z[0::2]=zo;phase=np.repeat((-1.)**np.arange(1,65),2)
    reference_seed=np.array([sig*z,sig*z+initial["mean"]])*phase
    seed=np.array([sig*z,sig*z+source_scale*initial["mean"]])*phase
    threshold=np.array([r["flux_threshold"] for r in modes])
    match=float(np.min(crossing_time(reference_seed,.04*threshold,gam,10000)))
    amp=seed*np.exp(gam*10000*(np.logaddexp(match/10000,-match/10000)-np.log(2)))
    q=np.zeros((2,129,7,m.nx));q[:,1:]=amp[:,:,None,None]*fields
    q=tearing_projection(q);old=q.copy();dt=.003/lref
    old[:,1:]*=np.exp(-lams*dt)[None,:,None,None];m.prepare_step(dt)
    meta=json.loads((ROOT/"results/full_parity_nonlinear_tearing.json").read_text())["metadata"].copy()
    delta=meta["reference_inner_width_m"]/10000
    meta.update(realization_index=index,source_scale=source_scale,matching_time_after_formation_s=match,time_step_history_s=[dt*m.ta],
        event_stop="Both branches reach flux width 1.02 delta_10",endpoint_half_islands_included=not interior_only,statistical_use="Correction to the same-discrete-linear mean; no parameter tuning.")
    for key in ["scalar_individual_mode_predicted_advance_s","scalar_predicted_first_mode"]:meta.pop(key,None)
    folder=ROOT/("results/nonlinear_interior_reversed" if source_scale==-1 else ("results/nonlinear_interior" if interior_only else "results/nonlinear_ensemble"));folder.mkdir(exist_ok=True);stem=folder/f"sample_{index:02d}"
    np.savez_compressed(str(stem)+"_initial.npz",central_amplitudes=q[:,:,0,m.nx//2],eigenvalues=lams)
    rows=[];elapsed=0.;stage=0;restore=False
    def save():
        stem.with_suffix(".json").write_text(json.dumps(dict(metadata=meta,rows=rows),indent=2))
        np.savez_compressed(str(stem)+"_final.npz",q=q,x=m.x,time_s=elapsed)
    print(json.dumps(dict(sample=index,event="started")),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        n=np.array(list(pool.map(m.nonlinear,q)));oldn=np.array(list(pool.map(m.nonlinear,old)))
        for step in range(7001):
            if step%20==0:
                row=dict(time_s=elapsed,control=islands(m,q[0],delta,interior_only),GW=islands(m,q[1],delta,interior_only));rows.append(row)
                widths=[row[k]["flux_halfwidth_over_delta10"] for k in ["control","GW"]]
                if step%200==0:
                    save();print(json.dumps(dict(sample=index,step=step,wall_s=time.time()-start,time_s=elapsed,widths=widths)),flush=True)
                if min(widths)>=1.02:break
                target=.001/lref if max(widths)>.8 and stage==0 else (.0005/lref if max(widths)>1.2 and stage==1 else dt)
                if target!=dt:
                    ratio=target/dt;dt=target;m.prepare_step(dt,ratio=ratio);stage+=1;restore=True
                    meta["time_step_history_s"].append(dt*m.ta)
            new=tearing_projection(step_pair(m,q,old,n,oldn));old,q=q,new
            oldn,n=n,np.array(list(pool.map(m.nonlinear,new)));elapsed+=dt*m.ta
            if restore:m.prepare_step(dt);restore=False
        save()
    result=dict(sample=index,completed_steps=step,wall_s=time.time()-start,final_widths=widths)
    print(json.dumps(result),flush=True)
    return result
def main():
    import argparse
    from functools import partial
    parser=argparse.ArgumentParser()
    parser.add_argument("--interior-only",action="store_true")
    parser.add_argument("--indices",type=int,nargs="+",default=list(range(3,16)))
    parser.add_argument("--source-scale",type=float,choices=[1.,-1.],default=1.)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=min(args.workers,len(args.indices))) as pool:
        results=list(pool.map(partial(run_case,interior_only=args.interior_only,source_scale=args.source_scale),args.indices))
    folder=ROOT/("results/nonlinear_interior_reversed" if args.source_scale==-1 else ("results/nonlinear_interior" if args.interior_only else "results/nonlinear_ensemble"))
    (folder/"completion.json").write_text(json.dumps(results,indent=2))
if __name__=="__main__":main()
