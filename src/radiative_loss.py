"""Colgan cooling table from a pinned MPI-AMRVAC source, log-linear interpolation.

Lambda has units W m^3; Q=n_e n_H Lambda. Our benchmark uses pure-H number
density with the tabulated solar-abundance emission coefficient as a standard
trace-metal coronal loss approximation, not a new atomic-physics calculation.
"""
from pathlib import Path
import re,urllib.request
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SOURCE_COMMIT="1319820af1afb0bdeed1b1280d03d30697592409"
SOURCE_URL=f"https://raw.githubusercontent.com/amrvac/amrvac/{SOURCE_COMMIT}/src/physics/mod_radiative_cooling.t"
def colgan_loss(T):
    path=ROOT/"cache"/"mod_radloss_tables.t"
    if not path.exists():
        from tempfile import NamedTemporaryFile
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE_URL,timeout=60) as stream:
            data = stream.read()
        with NamedTemporaryFile(dir=path.parent,delete=False) as f:
            f.write(data)
        Path(f.name).replace(path)
    source=path.read_text()
    def values(name):
        s=re.search(r"data\s+"+name+r"\s*/([^/]+)/",source,re.I|re.S).group(1)
        return np.array([float(v) for v in re.findall(r"[-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?",s)])
    x=values("t_Colgan");y=values("l_Colgan");z=np.log10(np.asarray(T))
    if np.any((z<x[0])|(z>x[-1])):raise ValueError("Temperature outside pinned Colgan table")
    idx=np.clip(np.searchsorted(x,z)-1,0,len(x)-2)
    slope=(y[idx+1]-y[idx])/(x[idx+1]-x[idx])
    logL=y[idx]+slope*(z-x[idx])
    # erg cm^3/s -> W m^3: 1e-7 * 1e-6.
    return 10**logL*1e-13,slope
