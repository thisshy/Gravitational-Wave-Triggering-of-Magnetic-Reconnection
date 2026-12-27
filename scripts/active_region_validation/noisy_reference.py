"""Likelihood propagation through the linear-flux B1 reference with added noise."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np

from arrival_ensemble import (ROOT, DEST, LARGE, TF, MATCH, inputs, parameters, fold_clock,
                              reference_times, noise_draws, mean_sem, write_json, complex_shifts)
from input_limit import (FREQUENCY, FrozenSeedFilter, trapezoidal_weights, quadrature,
                         signals, time_projection)

ASD = 1.885365075860395e-11
OUT = DEST/'mechanical'
BATCH = 512


def transform():
    rec = FrozenSeedFilter(FREQUENCY)
    f = rec.acceleration_factor(np.ones_like(FREQUENCY), trapezoidal_weights(FREQUENCY))
    basis, sv, _ = np.linalg.svd(f, full_matrices=False)
    scale = np.hypot(1, sv*ASD)
    return rec, basis, scale


def clocks(first):
    path = OUT/f'control_{first}.npz'
    if path.exists():
        return
    _, basis, scale = transform()
    last = min(first+BATCH, LARGE)
    z = noise_draws(last, 64)[first:]
    # In the no-wave law the even coordinates are iid standard normal in
    # this basis before recoloring. Keep the odd coordinates independent.
    z[:, 1::2] = (z[:, 1::2]*scale)@basis.T
    g, sigma, _, sign, _, _ = inputs(64)
    growth = np.exp(g*TF*(np.logaddexp(MATCH/TF, -MATCH/TF)-np.log(2.)))
    states = sigma*z*sign*growth
    rate = np.load(ROOT/'results/full_parity_nonlinear_initial.npz')['eigenvalues']/.01
    times = []
    for k in range(0, len(states), 128):
        block = states[k:k+128]
        folds, _ = fold_clock(block, rate, parameters())
        times.extend(reference_times(block, folds, rate, parameters()))
    temp = path.with_suffix('.tmp.npz')
    np.savez(temp, time_s=times, basis=basis, scale=scale)
    temp.replace(path)
    print(first, last, flush=True)


def weights(z, basis, scale, rec, n, m, k):
    x, wt = quadrature(n)
    mu, wm = quadrature(m)
    phase = np.pi*(np.arange(k)+.5)/k
    signal = time_projection(rec, *signals(), x*86400.)
    approx = complex_shifts(x*86400.)[:, 1::2]/rec.sigma
    interp_err = np.linalg.norm(signal-np.stack([approx.real, -approx.imag], axis=-1))
    print('Relative interpolation error', interp_err/np.linalg.norm(signal))
    u = (basis.T@signal)/scale[:, None]
    vec = (u@np.array([np.cos(phase), np.sin(phase)])).transpose(0, 2, 1)
    vec = vec[:, None, :, :]*(1-((mu+1)/2)**2)[None, :, None, None]
    w = np.broadcast_to(wt[:, None, None]*wm[None, :, None]/k, vec.shape[:-1]).ravel()
    flat = vec.reshape(len(w), -1)
    h = -.5*np.sum(flat**2, axis=1)
    # Symmetrize the antipodal directions. E_0[L-1] is exactly zero.
    result = []
    for i in range(0, len(z), 256):
        d = z[i:i+256]@flat.T
        result.extend((np.cosh(d)*np.exp(h)-1)@w)
    return np.asarray(result)


def summary():
    rec, _, _ = transform()
    control = []
    for first in range(0, LARGE, BATCH):
        with np.load(OUT/f'control_{first}.npz') as data:
            if first == 0:
                basis, scale = data['basis'], data['scale']
            np.testing.assert_allclose(data['basis'], basis, atol=1.e-13)
            np.testing.assert_allclose(data['scale'], scale)
            control.extend(data['time_s'])
    t = np.asarray(control)
    z = noise_draws(LARGE, 64)[:, 1::2]
    score = weights(z, basis, scale, rec, 32, 8, 12)
    check = weights(z[:512], basis, scale, rec, 64, 16, 24)
    max_error = np.max(abs(score[:512]-check))
    assert max_error < 1.e-6
    deadlines = np.arange(18000, 28001, 50)
    stats = []
    for d in deadlines:
        event = np.asarray(t <= d, float)
        # Sample covariance = unbiased estimator with E[score]=0. Influence
        # terms give an asymptotic standard error with independent controls.
        stats.append([d, event.mean(), *mean_sem((event-event.mean())*(score-score.mean())
                                                 *LARGE/(LARGE-1))])
    table = np.array(stats)
    out = dict(asd=ASD, N=LARGE, score=mean_sem(score), tv=mean_sem(.5*abs(score)),
               mean_advance=mean_sem(-(t-t.mean())*(score-score.mean())*LARGE/(LARGE-1)),
               fixed_deadline=table[deadlines == 23000][0].tolist(),
               grid_largest_absolute=table[abs(table[:, 2]).argmax()].tolist(),
               quadrature_max_abs_error=float(max_error))
    np.savez(OUT/'propagation.npz', table=table, time=t, score=score)
    write_json(OUT/'summary.json', out)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(clocks, range(0, LARGE, BATCH)))
    summary()
