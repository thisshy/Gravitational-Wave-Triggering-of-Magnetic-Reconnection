"""Matched-input and frozen-seed TV limits for a single Gaussian tidal channel."""
from pathlib import Path
import json

import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, ndtr
from scipy.stats import chi2, ncx2
from background_limit import (ROOT, DEST, TF, FREQUENCY, FrozenSeedFilter, inputs,
                              trapezoidal_weights, phase_mixture_tv)


def vector_tv(lam, nt=32, np_=48):
    """Radial likelihood crossing. Quadrants in theta, full phase, vectorized.
    Used only for small to moderate signals in a bracket around TV=0.01.
    """
    lam = np.maximum(np.asarray(lam), 0.)
    if lam.max() > 25:
        raise ValueError('Use full radial quadrature for large signals')
    flat = lam.reshape(-1, 2)
    out = np.empty(len(flat))
    ph = 2*np.pi*(np.arange(np_)+.5)/np_
    th = np.pi*.5*(np.arange(nt)+.5)/nt
    for i in range(0, len(flat), 128):
        ll = flat[i:i+128]
        xx = np.sqrt(ll[:, 0, None, None])*np.cos(ph)
        yy = np.sqrt(ll[:, 1, None, None])*np.sin(ph)
        b = -.5*(xx*xx+yy*yy)
        d = xx*np.cos(th[:, None])+yy*np.sin(th[:, None])
        r = np.sqrt(-b.mean(axis=2, keepdims=True)*2 /
                    np.maximum((d*d).mean(axis=2, keepdims=True), 1.e-50))
        for _ in range(7):
            r = np.clip(r, 0, 15)
            v = np.expm1(b+r*d)
            r -= v.mean(axis=2, keepdims=True)/np.maximum(
                (d*v).mean(axis=2, keepdims=True), 1.e-50)
        r = np.clip(r, 0, 15)
        tail = (np.exp(b-.5*r*r+r*d) + np.sqrt(2*np.pi)*d*np.exp(b+.5*d*d)*ndtr(d-r)
                - np.exp(-.5*r*r))
        out[i:i+len(ll)] = tail.mean(axis=(1, 2))
    return out.reshape(lam.shape[:-1])


def isotropic_tv(lam):
    x = brentq(lambda x: np.log(i0e(x))+x-.5*lam, 0., 10.+lam)
    return chi2.cdf(x*x/lam, 2)-ncx2.cdf(x*x/lam, 2, lam)


def signals():
    with np.load(ROOT/'results/oscillatory_rate_reference.npz') as wave:
        t = wave['time_s']*1000.
        u = wave['strain_rate']
    dt = float(np.median(np.diff(t)))
    np.testing.assert_allclose(np.diff(t), dt, rtol=2e-8)
    a = -.5e8*(u[:-4]-8*u[1:-3]+8*u[3:-1]-u[4:])/(12*dt)
    return dt, t[2:-2], np.column_stack([a.real, -a.imag])


def input_gram(dt, s, tau):
    # Minimal OU extension off the finite waveform interval. The boundary
    # contribution avoids differentiating a step at the archive edge.
    d = np.diff(s, axis=0)
    edge = s[[0, -1]].T @ s[[0, -1]]
    return 2*dt*(s.T@s-.5*edge)+2*tau*tau/dt*(d.T@d)+2*tau*edge


def sampled_gram(dt, s, tau):
    if not tau:
        return 2*dt*(s.T@s)
    rho = np.exp(-dt/tau)
    z = s[1:]-rho*s[:-1]
    return 4*tau*(np.outer(s[0], s[0])+z.T@z/(1-rho*rho))


def time_projection(receiver, dt, t, s, arrival):
    keep = abs(t) < np.max(abs(arrival))+38./receiver.gamma.min()
    u = t[keep]
    s = s[keep]
    q = (receiver.g/receiver.sigma)[:, None]
    def project(a):
        x = (u+a)/TF
        kernel = np.exp(-receiver.p[:, None]*(np.logaddexp(x, -x)-np.log(2)))
        return q*(kernel@s)*dt
    return np.array([project(a) for a in arrival])


def seed_gram(receiver, tau, signal):
    psd = 1/(1+(2*np.pi*FREQUENCY*tau)**2)
    f = receiver.acceleration_factor(psd, trapezoidal_weights(FREQUENCY))
    basis, sv, _ = np.linalg.svd(f, full_matrices=False)
    x = basis.T@signal
    def gram(a):
        g = x.swapaxes(-2, -1)@(x/(1+(np.asarray(a)[..., None]*sv)**2)[..., None])
        return np.linalg.eigvalsh(g)
    return gram


def threshold(fun, lo=1.e-11, hi=2.e-10):
    return float(1.e-11*brentq(lambda r: fun(r*1.e-11)-.01, lo/1.e-11, hi/1.e-11,
                              xtol=1.e-8))


def quadrature(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w/2


def average(receiver, dt, t, s, input_eig, nt, nm, angular):
    time, wt = quadrature(nt)
    mu, wm = quadrature(nm)
    projection = (1-(mu+1)**2/4)**2
    signal = time_projection(receiver, dt, t, s, time*86400)
    seed = seed_gram(receiver, 0., signal)
    def tv(val):
        return vector_tv(val, angular, 48)
    def sky(lam):
        return tv(lam[..., None, :]*projection[:, None])@wm
    def joint(a):
        return wt@sky(seed(a))
    # One event in the whitened seed space gives a lower bound on the TV
    # of the mixture. The conditional mean TV is an upper bound.
    f = receiver.acceleration_factor(np.ones_like(FREQUENCY), trapezoidal_weights(FREQUENCY))
    basis, sv, _ = np.linalg.svd(f, full_matrices=False)
    phi = np.arange(96)*2*np.pi/96
    def marginal_lower(a):
        w = (basis.T@signal)/np.hypot(1, sv[:, None]*a)
        _, v = np.linalg.eigh(np.einsum('t,tip,tjp->ij', wt, w, w))
        shift = (v[:, -1]@w)@np.array([np.cos(phi), np.sin(phi)])
        u = shift[:, :, None]*np.sqrt(projection)
        return wt@((ndtr(u-1)+ndtr(-u-1)-2*ndtr(-1)).mean(axis=1)@wm)
    def trace_bound(a):
        return np.exp(-.5)/np.sqrt(2*np.pi)*.5*(8/15)*(wt@seed(a).sum(axis=-1))
    result = dict(order=[nt, nm, angular],
                  observable_lower=threshold(marginal_lower, .5e-11),
                  analytic_upper=threshold(trace_bound, .5e-11),
                  input_sky=threshold(lambda a: sky(input_eig/a**2)),
                  seed_time=threshold(lambda a: wt@tv(seed(a)), .5e-11),
                  seed_joint=threshold(joint, .5e-11),
                  joint_tv_at_old_limit=float(joint(3.63052e-11)))
    print(result, flush=True)
    return result


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    dt, t, s = signals()
    receiver = FrozenSeedFilter(FREQUENCY)
    ref = -inputs(64)[-1]['birth_time_relative_peak_s']
    exact = time_projection(receiver, dt, t, s, np.array([ref]))[0]
    mismatch = np.linalg.norm(receiver.signal-exact)/np.linalg.norm(exact)
    assert mismatch < 1.e-6
    lam_iso = brentq(lambda x: isotropic_tv(x)-.01, .001, 1.)
    result = dict(dt_s=dt, support_s=t[[0, -1]].tolist(), reference_s=ref,
                  seed_relative_error=mismatch, lambda_iso_1pp=lam_iso, cases=[])
    for tau in [0., 300., 1800., 10000.]:
        eig = np.linalg.eigvalsh(input_gram(dt, s, tau))
        grid = np.linalg.eigvalsh(sampled_gram(dt, s, tau))
        seed = seed_gram(receiver, tau, exact)
        a_in = threshold(lambda a: vector_tv(eig/a**2), 1.e-11, 5.e-10)
        a_seed = threshold(lambda a: vector_tv(seed(a)))
        ratio = max(np.max(seed(a)/(eig/a**2)) for a in np.geomspace(1.e-12, 1.e-8, 81))
        for lam in [eig/a_in**2, seed(a_seed)]:
            assert abs(phase_mixture_tv(lam, 384, 192)-.01) < 5.e-8
        assert ratio < 1.
        row = dict(tau_s=tau, input_eigenvalues=eig.tolist(), input_1pp=a_in,
                   seed_1pp=a_seed, max_eig_ratio=float(ratio),
                   isotropic_bracket=np.sqrt(eig/lam_iso).tolist(),
                   sampled_input_1pp=threshold(lambda a: vector_tv(grid/a**2), 1.e-11, 5.e-10),
                   input_TV_at_1e9=float(vector_tv(eig/1.e-18)),
                   seed_TV_at_1e9=float(vector_tv(seed(1.e-9))))
        result['cases'].append(row)
        print(row, flush=True)
    white = np.array(result['cases'][0]['input_eigenvalues'])
    coarse = average(receiver, dt, t, s, white, 32, 10, 24)
    fine = average(receiver, dt, t, s, white, 64, 16, 40)
    for k in ['seed_time', 'input_sky', 'seed_joint']:
        assert abs(coarse[k]/fine[k]-1.) < .002
    result.update(coarse=coarse, averages=fine)
    hours = np.linspace(-48, 48, 385)
    signal = time_projection(receiver, dt, t, s, hours*3600.)
    gram = seed_gram(receiver, 0., signal)
    left, right = np.zeros(len(hours)), np.full(len(hours), 1.e-10)
    for _ in range(30):
        a = (left+right)/2
        passed = vector_tv(gram(a)) >= .01
        left, right = np.where(passed, a, left), np.where(passed, right, a)
    # Only test for a missing 1 pp crossing where the cutoff is zero.
    clipped = np.minimum(gram(0.), 1.)
    target = np.minimum(.01, vector_tv(clipped))
    assert left.max() < result['cases'][0]['input_1pp']
    check = [phase_mixture_tv(x, 384, 128) for x in gram(left)[::32]]
    np.testing.assert_allclose(check, target[::32], atol=5.e-7)
    result['time_scan'] = dict(hours_at_max=hours[left.argmax()], maximum=left.max(),
                               missing=int((left == 0).sum()))
    np.savez(DEST/'input_scan.npz', hours=hours, seed_limit=left)
    (DEST/'input_limit.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['time_scan'])


if __name__ == '__main__':
    main()
