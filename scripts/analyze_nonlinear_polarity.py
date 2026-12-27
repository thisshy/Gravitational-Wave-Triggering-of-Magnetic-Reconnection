"""Paired even/odd nonlinear response, retaining common-noise covariance."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    plus=json.loads((ROOT/"results/nonlinear_interior_analysis.json").read_text())
    minus=json.loads((ROOT/"results/nonlinear_interior_reversed_analysis.json").read_text())
    out=dict(positive_completed=plus["completed_crossing_pairs"],
        negative_completed=minus["completed_crossing_pairs"],estimates=None,
        scope="Two fixed opposite waveforms on the same predetermined noise realizations; not a continuous polarization or arrival-time average.")
    if plus["completed_crossing_pairs"]==minus["completed_crossing_pairs"]==16:
        Lp=np.load(ROOT/"results/matched_linear_interior.npz")["advance_s"]
        Lm=np.load(ROOT/"results/matched_linear_interior_reversed.npz")["advance_s"]
        Np=np.array([r["nonlinear_advance_s"] for r in plus["cases"]])
        Nm=np.array([r["nonlinear_advance_s"] for r in minus["cases"]])
        estimates={}
        for name,sign in [("two_sign_average",1.),("odd_under_reversal",-1.)]:
            L=(Lp+sign*Lm)/2;N=(Np+sign*Nm)/2;correction=N-L[:16]
            variance=L.var(ddof=1)/len(L)+correction.var(ddof=1)/16+2*np.cov(L[:16],correction,ddof=1)[0,1]/len(L)
            estimates[name]=dict(linear_mean_s=float(L.mean()),
                mean_nonlinear_correction_s=float(correction.mean()),
                estimated_nonlinear_mean_s=float(L.mean()+correction.mean()),
                sampling_standard_error_s=float(np.sqrt(variance)))
        out["estimates"]=estimates
    (ROOT/"results/nonlinear_polarity_analysis.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
