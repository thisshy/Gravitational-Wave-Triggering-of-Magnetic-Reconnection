"""Nonlinear timing correction from the first sixteen fixed microscopic samples."""
from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def event(rows,key):
    times=np.array([r["time_s"] for r in rows]);width=np.array([r[key]["flux_halfwidth_over_delta10"] for r in rows])
    hit=np.flatnonzero(width>=1.)
    if not len(hit):return None
    j=int(hit[0]);time=float(np.interp(1.,width[j-1:j+1],times[j-1:j+1]))
    site=rows[j][key]["O_point_y_over_H"]
    return dict(time_s=time,site=site,event_kind="endpoint half-island" if abs(site)==1 else "interior island")
def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--interior-only",action="store_true")
    parser.add_argument("--source-scale",type=float,choices=[1.,-1.],default=1.)
    args=parser.parse_args()
    reference_name="matched_linear_interior_reversed" if args.source_scale==-1 else ("matched_linear_interior" if args.interior_only else "matched_linear_ensemble")
    output_name="nonlinear_interior_reversed_analysis" if args.source_scale==-1 else ("nonlinear_interior_analysis" if args.interior_only else "nonlinear_ensemble_analysis")
    reference=np.load(ROOT/f"results/{reference_name}.npz");L=reference["advance_s"];samples=len(L)
    allrows={}
    path=ROOT/"results/full_parity_nonlinear_tearing.json"
    if path.exists():allrows[0]=json.loads(path.read_text())["rows"]
    path=ROOT/"results/nonlinear_fixed_samples.json"
    if path.exists():
        d=json.loads(path.read_text())
        for i in [1,2]:allrows[i]=[dict(time_s=r["time_s"],**next(c for c in r["cases"] if c["realization_index"]==i)) for r in d["rows"]]
    for i in range(3,16):
        path=ROOT/f"results/nonlinear_ensemble/sample_{i:02d}.json"
        if path.exists():allrows[i]=json.loads(path.read_text())["rows"]
    if args.source_scale==-1:
        allrows={}
        for i in range(16):
            path=ROOT/f"results/nonlinear_interior_reversed/sample_{i:02d}.json"
            if path.exists():allrows[i]=json.loads(path.read_text())["rows"]
    elif args.interior_only:
        for i in range(16):
            path=ROOT/f"results/nonlinear_interior/sample_{i:02d}.json"
            if path.exists():allrows[i]=json.loads(path.read_text())["rows"]
            elif i in allrows:
                crossings=[event(allrows[i],key) for key in ["control","GW"]]
                if any(c is not None and abs(c["site"])==1 for c in crossings):del allrows[i]
    rows=[]
    for i in range(16):
        if i not in allrows:continue
        c=event(allrows[i],"control");g=event(allrows[i],"GW")
        if c is None or g is None:continue
        shift=c["time_s"]-g["time_s"]
        rows.append(dict(realization_index=i,linear_advance_s=float(L[i]),nonlinear_advance_s=shift,
            nonlinear_correction_s=shift-float(L[i]),control_crossing=c,GW_crossing=g))
    out=dict(source_scale=args.source_scale,planned_samples=16,completed_crossing_pairs=len(rows),cases=rows,estimator=None,
        event_scope="Interior O-point threshold only." if args.interior_only else "First local flux threshold including endpoint half-islands; not an interior-only MHD ensemble.")
    if len(rows)==16:
        corrections=np.array([r["nonlinear_correction_s"] for r in rows]);Ls=L[:16]
        varL=L.var(ddof=1);varR=corrections.var(ddof=1);cov=np.cov(Ls,corrections,ddof=1)[0,1]
        variance=varL/samples+varR/16+2*cov/samples
        out["estimator"]=dict(matched_linear_mean_s=float(L.mean()),mean_nonlinear_correction_s=float(corrections.mean()),
            estimated_nonlinear_mean_advance_s=float(L.mean()+corrections.mean()),
            sampling_standard_error_s=float(np.sqrt(variance)),
            linear_MC_samples=samples,nonlinear_samples=16,
            linear_variance_s2=float(varL),correction_variance_s2=float(varR),linear_correction_covariance_s2=float(cov),
            raw_small_sample_nonlinear_mean_s=float(np.mean([r["nonlinear_advance_s"] for r in rows])),
            interpretation="Control-variate estimate for a fixed model and fixed local threshold; no nonlinear population CDF is inferred.")
        plt.rcParams.update({"axes.labelsize":16,"xtick.labelsize":14,"ytick.labelsize":14,"legend.fontsize":11.5})
        fig,ax=plt.subplots(figsize=(7,4));ax.scatter(Ls,corrections,color="#2867a6",s=32,label="16 predetermined MHD pairs")
        ax.axhline(0,color="#999999",lw=.8);ax.set_xlabel("Linear timing advance (s)");ax.set_ylabel("Nonlinear correction (s)")
        ax.spines[["top","right"]].set_visible(False);ax.tick_params(top=False,right=False);ax.legend(frameon=False)
        fig.tight_layout();fig.savefig(ROOT/("figures/nonlinear_interior_reversed_correction.png" if args.source_scale==-1 else ("figures/nonlinear_interior_correction.png" if args.interior_only else "figures/nonlinear_timing_correction.png")),dpi=320,facecolor="white");plt.close(fig)
    (ROOT/f"results/{output_name}.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
