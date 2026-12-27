"""Vary the arrival prior and the quadrupole inclination in the yy channel."""
import json
import numpy as np
from input_limit import (DEST, TF, FREQUENCY, FrozenSeedFilter, signals, quadrature,
                         time_projection, seed_gram, vector_tv, threshold, input_gram)
from arrival_ensemble import complex_shifts, MATCH


def angular_rule(order, inclined):
    x, w = quadrature(24)
    q = (1-((x+1)/2)**2)**2
    weights = w
    if inclined:
        c = (1+x)/2
        psi = np.pi*(np.arange(32)+.5)/32
        a = ((1+c[:, None]**2)/2*np.cos(psi))**2+(c[:, None]*np.sin(psi))**2
        q = (q[:, None, None]*a).ravel()
        weights = np.broadcast_to(w[:, None, None]*w[None, :, None]/32, (24, 24, 32)).ravel()
    # Gauss quadrature of the product distribution by Lanczos on diag(q).
    p = np.sqrt(weights)
    previous = np.zeros_like(p)
    matrix = np.zeros((order, order))
    for k in range(order):
        u = q*p-previous
        matrix[k, k] = p@u
        u -= matrix[k, k]*p
        if k+1 < order:
            norm = np.linalg.norm(u)
            previous, p = norm*p, u/norm
            matrix[k, k+1] = matrix[k+1, k] = norm
    nodes, vectors = np.linalg.eigh(matrix)
    prob = vectors[0]**2
    for k in range(2*order):
        np.testing.assert_allclose(prob@nodes**k, weights@q**k, atol=1.e-13)
    np.testing.assert_allclose(prob@nodes, (16/75 if inclined else 8/15))
    return nodes, prob


def analysis(order, half_width, incl, wave, rec):
    x, w = quadrature(order)
    times = x*half_width*3600.
    val = time_projection(rec, *wave, times)
    gram = seed_gram(rec, 0., val)
    q, weights = angular_rule(order//8+2, incl)
    def avg(a):
        return w@vector_tv(gram(a)[:, None, :]*q[:, None], 32, 48)@weights
    return threshold(avg, .5e-11)


def timing_check(rec, wave):
    dt, t, s = wave
    peak = np.arange(-24., 24.01, .25)*3600
    exact = time_projection(rec, *wave, peak)
    interp = complex_shifts(peak)[:, 1::2]/rec.sigma
    err = np.stack([interp.real, -interp.imag], axis=-1)-exact
    tail = []
    for a in peak:
        keep = (t+a >= MATCH)&(t+a <= 40./rec.gamma.min())
        x = (t[keep]+a)/TF
        kernel = np.exp(-rec.p[:, None]*(np.logaddexp(x, -x)-np.log(2)))
        tail.append((rec.g/rec.sigma)[:, None]*(kernel@s[keep])*dt)
    def norm(m):
        return np.linalg.norm(m, axis=(1, 2))
    return dict(interpolation_rms_ratio=np.linalg.norm(err)/np.linalg.norm(exact),
                interpolation_largest_ratio=max(norm(err)/norm(exact)),
                late_rms_ratio=np.linalg.norm(tail)/np.linalg.norm(exact),
                late_largest_ratio=max(norm(tail)/norm(exact)))


def curves(rec, wave):
    table = np.load(DEST/'input_scan.npz')
    hours = table['hours'][::4]
    ref = table['seed_limit'][::4]
    s = time_projection(rec, *wave, hours*3600)
    gram = seed_gram(rec, 0., s)
    raw = np.linalg.eigvalsh(input_gram(wave[0], wave[2], 0.))
    result = dict(hours=hours, ref=ref)
    for name, incl in [('sky', False), ('all', True)]:
        q, weights = angular_rule(10, incl)
        def tv(lam):
            return vector_tv(lam[..., None, :]*q[:, None], 24, 32)@weights
        result[name+'_input'] = threshold(lambda a: tv(raw/a**2))
        left, right = ref*.12, ref.copy()
        assert (tv(gram(left)) > .01).all()
        for _ in range(22):
            mid = .5*(left+right)
            passed = tv(gram(mid)) >= .01
            left, right = np.where(passed, mid, left), np.where(passed, right, mid)
        result[name] = left
        print(name, result[name+'_input'], left.max())
    np.savez(DEST/'angle_scan.npz', **result)


if __name__ == '__main__':
    rec = FrozenSeedFilter(FREQUENCY)
    wave = signals()
    curves(rec, wave)
    out = dict(accuracy=timing_check(rec, wave), windows=[])
    print(out)
    for h, incl in [(6, False), (12, False), (24, False), (48, False), (24, True)]:
        values = [analysis(n, h, incl, wave, rec) for n in [32, 64]]
        item = dict(half_width_h=h, isotropic_inclination=incl, coarse=values[0], fine=values[1])
        print(item)
        assert abs(values[0]/values[1]-1) < .002
        out['windows'].append(item)
    (DEST/'orientation.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
