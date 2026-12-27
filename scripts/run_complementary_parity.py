"""Complete the hot-sheet reflecting spectrum with the GW-unforced parity.

On [-H,H], scalar Neumann eigenfunctions comprise cos(n*pi*y/H) and
sin((n+1/2)*pi*y/H). The affine along-sheet GW force projects only onto
the first sector; local thermal fluctuations populate both.
"""
from pathlib import Path
import sys,json,numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from transport_tearing import transport_mode
def solve(n):
    r=transport_mode(10000.,n,beta=.4,contrast=1,conduction=True,thermal_drag=True,
        radiation=True,photon_energy_eV=100.,N=2401)
    delta=(2*r["lambda_a"]*r["eta_center_m2_s"]/(r["a_m"]*r["vA_m_s"])/r["ka"]**2)**.25
    r.update(flux_threshold=delta**2/4,inner_layer_estimate_m=10000*delta,
        scalar_parity="odd about y=0",direct_affine_GW_projection="zero by parity")
    return r
if __name__=="__main__":
    out=ROOT/"results/hot_complementary_parity.jsonl"
    known={r["n_y"]:r for r in [json.loads(s) for s in out.read_text().splitlines()]} if out.exists() else {}
    with out.open("a") as f,ProcessPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(solve,n+.5) for n in range(200) if n+.5 not in known]):
            r=future.result();known[r["n_y"]]=r;f.write(json.dumps(r)+"\n");f.flush()
            if len(known)%25==0:print(json.dumps(dict(completed=len(known),last_mode=r["n_y"])),flush=True)
    rows=[known[n] for n in sorted(known)]
    (ROOT/"results/hot_complementary_parity.json").write_text(json.dumps(rows,indent=2))
    print(json.dumps(dict(completed=len(rows),minimum_mode_overlap=min(r["radiative_mode_overlap"] for r in rows))),flush=True)
