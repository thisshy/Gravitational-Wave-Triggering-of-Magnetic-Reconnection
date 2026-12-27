"""ASD ceiling after averaging conditional TV over arrivals and orientations.

Run sensitivity_modes.py for each spatial grid before running this script.
The source and normalization follow input_limit.py. All amplitudes in the
solver are in units of 1e-11 m/s^2/sqrt(Hz) at the sheet end.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, loggamma

from sensitivity_modes import OUT, ROOT, SHEETS, modes
from input_limit import quadrature, signals, vector_tv, trapezoidal_weights
from orientation import angular_rule
from formation_window_sensitivity import accumulated_growth

UNIT = 1.e-11
REF = 1.137651188433525
TARGET = .01


@lru_cache(None)
def waveform():
    # input_limit.signals returns -(H_ref/2) h'' at H_ref=100 Mm.
    dt, t, templates = signals()
    take = np.abs(t) <= 2.4e6
    return dt, t[take], -2.e-8*templates[take]


def prior(order, hours, kind):
    x, w = quadrature(order)
    if kind == 'gaussian':
        w *= np.exp(-2*x*x)  # truncated at +/- 2 std
    elif kind == 'early':
        x = (x-1)/2
    elif kind == 'late':
        x = (x+1)/2
    elif kind != 'uniform':
        raise ValueError(kind)
    return hours*3600*x, w/w.sum()


def whitened(rows, H, times, tf, shape, thermal, ohmic, tau, fine):
    gamma = np.array([r['gamma_per_s'] for r in rows])
    b = np.array([r['C'][0]*r['a_m']/r['vA_m_s'] for r in rows])
    key = 'diffusion_ohmic' if ohmic else 'diffusion_D'
    D = np.array([r[key]*r['vA_m_s']/r['a_m'] for r in rows])*thermal**2
    duration = 36/gamma.min()+tf
    def window(t):
        return np.exp(-np.outer(gamma, accumulated_growth(t, tf, shape)))

    # Symmetric scalar window: s^2 = 4D int_0^infty W^2 dt.
    t = np.arange(0., duration+1., 60. if fine else 120.)
    w = trapezoidal_weights(t)
    win = window(t)
    sigma = np.sqrt(4*D*((win*win)@w))
    g = -2*b/(H*sigma)
    if tau == 0:
        # One-sided white acceleration noise: covariance A^2 delta(t-t')/2.
        factor = g[:, None]*win*np.sqrt(w)
    else:
        if shape != 'tanh':
            raise ValueError('The colored-noise transform assumes tanh')
        f = np.geomspace(1.e-11, .1, 12001 if fine else 6001)
        p = gamma[:, None]*tf
        spec = tf*np.exp((p-1)*np.log(2)-gammaln(p)
                         +2*loggamma(p/2+1j*np.pi*f*tf).real)
        factor = g[:, None]*spec*np.sqrt(trapezoidal_weights(f)/(1+(2*np.pi*tau*f)**2))

    dt, t, hdd = waveform()
    span = duration+np.max(abs(times))
    assert span < t[-1] and span < -t[0]
    k = abs(t) <= span
    t, hdd = t[k], hdd[k]
    signal = np.stack([window(t+arrival)@hdd for arrival in times])
    signal *= (b*dt/sigma)[:, None]
    U, sv, _ = np.linalg.svd(UNIT*factor, full_matrices=False)
    return U.T@signal, sv


def solve_bound(signal, sv, wt, order, fine):
    q, prob = angular_rule(order, True)
    def average(a, lower=False):
        x = signal/np.hypot(1, a*sv)[:, None]
        eig = np.linalg.eigvalsh(x.swapaxes(-1, -2)@x)
        lam = eig[:, None, :]*q[:, None]
        # Only for bracketing: attenuating each whitened axis yields
        # a lower bound by data processing. Never cap a reported root.
        if lower:
            lam = np.minimum(lam, 20.)
        return float(wt@vector_tv(lam, 48 if fine else 32, 48 if fine else 32)@prob)

    at_ref = average(REF)
    lo = REF
    while average(lo, lower=True) <= TARGET:
        lo *= .5
        if lo < 1.e-6:
            at_zero = average(0.)
            if at_zero < TARGET:
                return dict(limit=None, tv_at_reference=at_ref, tv_at_zero=at_zero)
            lo = 0.
            break
    hi = max(REF, 2*lo)
    while average(hi, lower=True) > TARGET:
        hi *= 2
    limit = brentq(lambda a: average(a, lower=True)-TARGET, lo, hi, xtol=1.e-7)
    tv = average(limit)
    assert abs(tv-TARGET) < 1.e-7
    return dict(limit=limit, tv_at_reference=at_ref, tv_at_limit=tv)


def estimate(sheet='base', grid=2401, tf=1.e4, shape='tanh', hours=24.,
             kind='uniform', thermal=1., ohmic=False, tau=0., count=64,
             fine=True, archived=False):
    if archived:
        assert sheet == 'base' and grid == 2401
        path = ROOT/'results/hot_radiative_modes.json'
    else:
        path = modes(sheet, grid)
    rows = json.loads(path.read_text())[:count]
    assert len(rows) == count
    H = SHEETS[sheet][0]*1.e6
    n = (64 if fine else 32)*max(1, int(np.ceil(hours/24)))
    times, wt = prior(n, hours, kind)
    x, sv = whitened(rows, H, times, tf, shape, thermal, ohmic, tau, fine)
    return solve_bound(x, sv, wt, 10 if fine else 6, fine)


def cases():
    jobs = {key: dict(sheet=key) for key in SHEETS}
    jobs.update({f'T{tf}': dict(tf=tf) for tf in [2500, 5000, 20000, 40000]})
    jobs['erf'] = dict(shape='erf')
    jobs.update({f'W{w}': dict(hours=w) for w in [6, 12, 48]})
    jobs.update({key: dict(kind=key) for key in ['early', 'late', 'gaussian']})
    jobs.update({f'thermal{x}': dict(thermal=x) for x in [.1, .5, 2, 5, 10]})
    jobs['ohmic'] = dict(ohmic=True)
    jobs.update({f'OU{tau}': dict(tau=tau) for tau in [300, 1800, 10000]})
    jobs.update({f'cut{n}': dict(archived=True, count=n) for n in [16, 32, 64, 128, 200]})
    # Joint corner checks at fixed thickness, density and end conditions.
    for s, tf, rms, width in product(['base', 'H50', 'H200'], [5000, 20000],
                                     [.5, 2.], [12, 48]):
        jobs[f'joint_{s}_{tf}_{rms}_{width}'] = dict(sheet=s, tf=tf, thermal=rms, hours=width)
    return jobs


def compare(item):
    key, params = item
    raw = estimate(**params)
    coarse = estimate(**params, fine=False)
    result = dict(params=params, **raw, coarse=coarse['limit'])
    if key in SHEETS:
        refined = estimate(**params, grid=3601)
        result.update(refined=refined['limit'], tv_refined_at_reference=refined['tv_at_reference'])
        if raw['limit'] is None:
            result['tv_refined_at_zero'] = refined['tv_at_zero']
        else:
            np.testing.assert_allclose(refined['limit'],raw['limit'],rtol=.005)
    if raw['limit'] is not None:
        np.testing.assert_allclose(coarse['limit'],raw['limit'],rtol=.001)
    print(key, json.dumps(result), flush=True)
    return key, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    waveform()
    with ProcessPoolExecutor(args.workers) as pool:
        out = dict(pool.map(compare, cases().items()))
    assert abs(out['base']['limit']/REF-1) < 1.e-4
    assert abs(out['base']['limit']/out['cut200']['limit']-1) < .001
    result = dict(asd_unit=UNIT, target=TARGET, reference=REF, sheet_H_Mm_a_km_density_antinode=SHEETS,
                  estimates=out)
    (OUT/'averages.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
