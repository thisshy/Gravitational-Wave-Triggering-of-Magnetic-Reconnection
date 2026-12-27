"""Amplitude-dependent continuous-phase spatial statistics and MHD controls."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import ROOT, OUT, TF, inputs, noise_draws, existing_phases, setup_outputs, write_json
from run_spatial_paired_timing import crossing


def run_scale(scale):
    started = time.time()
    stem = OUT / f'linear_phase_e{scale:g}.npz'
    if stem.exists():
        return dict(scale=scale, reused=True)
    if scale == 1.:
        original = np.load(ROOT / 'results/interior_phase_average.npz')
        np.savez_compressed(stem, time_s=original['time_s'], phase_rad=original['phase_rad'])
        return dict(scale=scale, reused_original=True)
    gamma, sigma, c, parity, _, _ = inputs()
    baseline = __import__('json').loads((ROOT / 'results/spatial_interior_timing.json').read_text())
    z = noise_draws(20000)
    angles = existing_phases(20000)
    times = []
    for start in range(0, len(z), 128):
        zz = z[start:start + 128]
        mean = np.real(c * np.exp(1j * angles[start:start + len(zz), None])) * scale
        seeds = sigma * zz + np.array([1., -1.])[:, None, None] * mean
        tt, _ = crossing((seeds * parity).reshape(-1, 400), gamma,
                         baseline['threshold'], interior_only=True)
        times.append(tt.reshape(2, len(zz)))
        if start % 2560 == 0:
            print(__import__('json').dumps(dict(scale=scale, samples_done=start + len(zz),
                  wall_s=time.time() - started)), flush=True)
    np.savez_compressed(stem, time_s=np.concatenate(times, axis=1), phase_rad=angles)
    return dict(scale=scale, wall_s=time.time() - started)


def matched_reference():
    stem = OUT / 'matched_phase_linear.npz'
    if stem.exists():
        return
    started = time.time()
    gamma, sigma, c, parity, _, _ = inputs(64)
    discrete_gamma = np.load(ROOT / 'results/full_parity_nonlinear_initial.npz')['eigenvalues'] / .01
    match = 140000.
    log_growth = gamma * TF * (np.logaddexp(match / TF, -match / TF) - np.log(2.))
    conversion = np.exp(log_growth - discrete_gamma * match)
    baseline = __import__('json').loads((ROOT / 'results/spatial_interior_timing.json').read_text())
    z = noise_draws(20000, 64)
    angles = existing_phases(20000)
    times = []
    for start in range(0, len(z), 128):
        zz = z[start:start + 128]
        mean = np.real(c * np.exp(1j * angles[start:start + len(zz), None]))
        seeds = sigma * zz + np.array([0., 1., -1.])[:, None, None] * mean
        tt, _ = crossing((seeds * parity * conversion).reshape(-1, 128), discrete_gamma,
                         baseline['threshold'], exponential=True, interior_only=True)
        times.append(tt.reshape(3, len(zz)))
        if start % 2560 == 0:
            print(__import__('json').dumps(dict(event='matched_reference', samples_done=start + len(zz),
                  wall_s=time.time() - started)), flush=True)
    np.savez_compressed(stem, time_s=np.concatenate(times, axis=1), phase_rad=angles,
                        fixed_matching_time_s=match, gamma_per_s=discrete_gamma)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    setup_outputs()
    scales = [.125, .25, .5, 1., 2.]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_scale, scales))
    matched_reference()
    write_json(OUT / 'linear_phase_completion.json', results)


if __name__ == '__main__':
    main()
