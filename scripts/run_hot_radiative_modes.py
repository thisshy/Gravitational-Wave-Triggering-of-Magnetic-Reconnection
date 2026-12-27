"""Hot-sheet thermoresistive mode band with parameterized photon shot noise."""
from pathlib import Path
import sys,json,numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from transport_tearing import transport_mode
def solve(n):
    r=transport_mode(10000.,n,beta=.4,contrast=1,conduction=True,thermal_drag=True,
          radiation=True,photon_energy_eV=100.,N=2401)
    delta=(2*r["lambda_a"]*r["eta_center_m2_s"]/(r["a_m"]*r["vA_m_s"])/r["ka"]**2)**.25
    r.update(flux_threshold=delta*delta/4,inner_layer_estimate_m=r["a_m"]*delta,
       baseline_median_s=float(np.log(delta*delta/4/(r["effective_seed_std"]*.6744897501960817))/r["gamma_per_s"]))
    return r
if __name__=="__main__":
    out=ROOT/"results"/"hot_radiative_modes.jsonl"
    known={r["n_y"]:r for r in [json.loads(x) for x in out.read_text().splitlines()] } if out.exists() else {}
    with out.open("a") as f,ProcessPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(solve,n) for n in range(1,201) if n not in known]):
            r=future.result();known[r["n_y"]]=r;f.write(json.dumps(r)+"\n");f.flush()
            if len(known)%25==0:print(json.dumps(dict(modes=len(known),last_n=r["n_y"],overlap=r["radiative_mode_overlap"])),flush=True)
    rows=[known[n] for n in sorted(known)]
    (ROOT/"results"/"hot_radiative_modes.json").write_text(json.dumps(rows,indent=2))
    print(json.dumps(dict(modes=len(rows),minimum_overlap=min(r["radiative_mode_overlap"] for r in rows),
       largest_radiative_noise_fraction=max(r["diffusion_radiative"]/r["diffusion_D"] for r in rows))),flush=True)
