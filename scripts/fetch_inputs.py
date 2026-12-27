"""Download the public GOES-16 annual files and/or SMBHB merger catalogs.

Run with "goes", "catalogs", or both. For the HMI ZIP use
scripts/active_region_validation/fetch_series.py --hours 48.
"""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests


ROOT = Path(__file__).resolve().parents[1]
GOES = ("https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/"
        "goes/goes16/l2/data/xrsf-l2-avg1m_science/")
SISSA = "https://people.sissa.it/~barausse/catalogs/models_LISA_after_PTAs/"
# Keep the original compressed names expected by the population scripts.
INPUTS = {
    "goes": (GOES, ROOT / "data/observability_20261017", b"\x89HDF\r\n\x1a\n",
             [f"sci_xrsf-l2-avg1m_g16_y{year}_v2-2-2.nc" for year in (2020, 2024)]),
    "catalogs": (SISSA, ROOT / "results/population_catalogs", b"BZh",
                 ["HS-nod-SN-high-accr.dat.bz2", "Q3nod_K16.dat.bz2", "Q3d_K16.dat.bz2"]),
}


def check_header(path, magic):
    with path.open("rb") as stream:
        if stream.read(len(magic)) != magic:
            raise ValueError(f"Unexpected file format for {path}")


def download(url, path, magic):
    if path.exists():
        check_header(path, magic)
        print("Already present:", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Fetching", url, flush=True)
    with requests.get(url, stream=True, headers={"Accept-Encoding": "identity"},
                      timeout=(20, 90)) as response:
        response.raise_for_status()
        if response.status_code != 200 or not response.url.startswith("https://"):
            raise OSError(f"Expected a complete HTTPS response for {url}")
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with temp.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
            size = response.headers.get("Content-Length")
            if size is not None and temp.stat().st_size != int(size):
                raise OSError(f"Incomplete download for {url}")
            check_header(temp, magic)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=tuple(INPUTS))
    args = parser.parse_args()
    for dataset in args.datasets:
        base, directory, magic, names = INPUTS[dataset]
        for name in names:
            download(base + name, directory / name, magic)


if __name__ == "__main__":
    main()
