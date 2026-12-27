"""Recompute the driven tearing sector for the fully averaged seed limit."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from transport_tearing import transport_mode

OUT = ROOT / 'results/active_region_validation/seed_sensitivity'
# H in Mm, half-thickness in km, central / ambient density, antinode flag.
BASE = (100, 10, 2, False)
SHEETS = {'base': BASE}
SHEETS.update({f'H{v}': (v, 10, 2, False) for v in (50, 75, 150, 200)})
SHEETS.update({f'a{v}': (100, v, 2, False) for v in (5, 7.5, 12.5, 15)})
SHEETS.update({f'rho{v}': (100, 10, v, False) for v in (1, 1.1, 1.25, 1.5, 2.25, 2.5)})
SHEETS['antinode'] = (100, 10, 2, True)


def solve(name, n, grid):
    H, a, rho, alt = SHEETS[name]
    # A shift near the tearing branch speeds up inverse iteration. The
    # operator and normalization do not depend on the shift.
    shift = 1.5 if rho <= 2 else 1.7
    result = transport_mode(a*1e3, n-.5 if alt else n, H=H*1e6, contrast=rho-1,
                            N=grid, beta=.4, thermal_drag=True, conduction=True,
                            radiation=True, photon_energy_eV=100.,
                            shift_factor=shift, velocity_antinode=alt)
    meta = result['eigenmode']
    if not (result['gamma_per_s'] > 0 and result['lambda_imag'] == 0
            and meta['parity_score'] < 1.e-4 and result['radiative_mode_overlap'] > .90
            and meta['radiative_relative_residual'] < 1.e-4 and result['diffusion_D'] > 0):
        raise ValueError((result['gamma_per_s'], result['lambda_imag'], meta['parity_score'],
                          result['radiative_mode_overlap'], meta['radiative_relative_residual']))
    return result


def modes(name, grid):
    return OUT/f'{name}_N{grid}.json'


def run(names, grid, workers):
    OUT.mkdir(exist_ok=True, parents=True)
    todo = [name for name in names if not modes(name, grid).exists()]
    rows = {name: {} for name in todo}
    errors = []
    with ProcessPoolExecutor(workers) as pool:
        tasks = {pool.submit(solve, name, n, grid): (name, n)
                 for name in todo for n in range(1, 65)}
        for job in as_completed(tasks):
            name, n = tasks[job]
            try:
                rows[name][n] = job.result()
            except Exception as exc:
                errors.append((name, n, str(exc)))
                print('REJECT', name, n, exc, flush=True)
                continue
            if len(rows[name]) == 64:
                data = [rows[name][n] for n in range(1, 65)]
                modes(name, grid).write_text(json.dumps(data, allow_nan=False)+'\n')
                print('complete', name, grid, min(r['radiative_mode_overlap'] for r in data),
                      max(r['eigenmode']['radiative_relative_residual'] for r in data), flush=True)
    if errors:
        raise RuntimeError(f'{len(errors)} failed mode checks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=int, default=2401)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    run(args.names or list(SHEETS), args.grid, args.workers)
