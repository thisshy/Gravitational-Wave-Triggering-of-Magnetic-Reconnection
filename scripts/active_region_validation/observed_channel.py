"""Apparent affine motion and a fixed-geometry fold from AR 11158 Bz cutouts."""
import argparse
from datetime import timedelta
import json

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import correlate, detrend
from scipy.optimize import brentq
from compare_to_noaa11158 import (vertical_field, fit_pil, DX_M, DEST,
                                  REFERENCE, PotentialStrappingField, ROOT)
from background_limit import FrozenSeedFilter, phase_mixture_tv
from input_limit import vector_tv


def patch_displacement(f, g, x, y, r, search=8):
    # Normalized cross correlation over a square window, gain/offset invariant.
    a = f[y-r:y+r+1, x-r:x+r+1]
    j = r+search
    b = g[y-j:y+j+1, x-j:x+j+1]
    a = a-a.mean()
    def summed(t):
        u = np.pad(t.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
        n = 2*r+1
        return u[n:, n:]-u[n:, :-n]-u[:-n, n:]+u[:-n, :-n]
    norm = np.sqrt(np.maximum(summed(b*b)-summed(b)**2/a.size, 0.)*(a*a).sum())
    corr = correlate(b, a, mode='valid', method='fft')/np.maximum(1.e-12, norm)
    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
    if search in [abs(ix-search), abs(iy-search)]:
        return np.full(2, np.nan), 0.
    p = corr[iy-1:iy+2, ix-1:ix+2]
    cross = (p[2, 2]-p[2, 0]-p[0, 2]+p[0, 0])*.25
    hess = np.array([[p[1, 2]-2*p[1, 1]+p[1, 0], cross],
                     [cross, p[2, 1]-2*p[1, 1]+p[0, 1]]])
    grad = .5*np.array([p[1, 2]-p[1, 0], p[2, 1]-p[0, 1]])
    if np.linalg.eigvalsh(hess).max() >= 0:
        return np.full(2, np.nan), 0.
    off = -np.linalg.solve(hess, grad)
    if np.linalg.norm(off) > 1:
        return np.full(2, np.nan), 0.
    return np.array([ix, iy])+off-search, p[1, 1]


def track(f, g, center, tangent, length=36., r=10, threshold=.8):
    half = length*5.e5/DX_M
    s = np.linspace(-1., 1., 41)
    xy = np.rint(center+half*s[:, None]*tangent).astype(int)
    s = ((xy-center)@tangent)/half
    pos, score = zip(*(patch_displacement(f, g, x, y, r) for x, y in xy))
    valid = np.asarray(score) >= threshold
    if valid.sum() < 20 or max(s[valid]) < .5 or min(s[valid]) > -.5:
        return np.array([np.nan, np.nan, valid.mean(), np.nan])
    disp = np.asarray(pos)@tangent
    slope, offset = np.polyfit(s[valid], disp[valid], 1)
    return np.array([slope, offset, valid.mean(), np.median(np.asarray(score)[valid])])


def calibration(bz, center, tangent):
    # Inverse warp of a fixed scene, not of the observed changes.
    y, x = np.indices(bz.shape)
    dist = tangent[0]*(x-center[0])+tangent[1]*(y-center[1])
    trials = []
    for slope in [-1., 0., 1.]:
        shift = (.8+slope*dist/(18.e6/DX_M))/(1+slope/(18.e6/DX_M))
        moved = map_coordinates(bz, [y-shift*tangent[1], x-shift*tangent[0]], order=3)
        measured = track(gaussian_filter(bz, 1.), gaussian_filter(moved, 1.), center, tangent)
        trials.append([slope, *measured])
    return trials


def velocity_limit(v, trend='constant', cadence=3600.):
    v = detrend(v, type=trend)
    frequency = np.fft.rfftfreq(len(v), cadence)[1:]
    variance = 2.*np.abs(np.fft.rfft(v)[1:]/len(v))**2
    if len(v) % 2 == 0:
        variance[-1] *= .5
    np.testing.assert_allclose(variance.sum(), np.mean(v*v), rtol=1.e-10)
    # Stationary random Gaussian quadratures with these discrete line powers.
    rec = FrozenSeedFilter(frequency)
    factor = rec.acceleration_factor((2*np.pi*frequency)**2, variance)
    u, sv, _ = np.linalg.svd(factor, full_matrices=True)
    sv = np.pad(sv, (0, len(rec.g)-len(sv)))
    w = u.T@rec.signal
    def lam(eta):
        return np.linalg.eigvalsh(w.T@(w/(1+(eta*sv)**2)[:, None]))
    if max(lam(.001)) >= 1 or vector_tv(lam(.001)) >= .01:
        return dict(rms_m_s=np.std(v), eta=None, message="No crossing up to 1e-3")
    root = brentq(lambda q: vector_tv(lam(10.**q))-.01
                   if max(lam(10.**q)) < 1 else .1, -15., -3.)
    eta = 10.**root
    tv = phase_mixture_tv(lam(eta), 384, 128)
    assert abs(tv-.01) < 1.e-7
    part = factor[9]**2
    return dict(rms_m_s=np.std(v), eta=eta, effective_rms=eta*np.std(v),
                tv_at_10eta=float(vector_tv(lam(10*eta))),
                f10_peak_microHz=frequency[part.argmax()]*1.e6,
                f10_below_22uHz=part[frequency < 22.2e-6].sum()/part.sum(),
                frequency_Hz=frequency.tolist(), line_power_m2_s2=variance.tolist(),
                mode10_fraction=(part/part.sum()).tolist())


def proximity(field, c, fold, r, delta):
    """Height separation below a static fold for a fixed favorable flux increment."""
    if fold is None:
        return
    hc = fold['critical_height_Mm']*1.e6
    length = fold['channel_length_Mm']*1.e6
    def slope(z):
        b = field.field(c, z)
        return length*(b+2*np.log(2*z/r)*(b+z*field.field_gradient(c, z)))
    hc = brentq(slope, hc-1., hc+1., xtol=1.e-7)
    b = field.field(c, hc)
    db = field.field_gradient(c, hc)
    ddb = np.dot(field.k**2*c, np.exp(-field.k*hc))
    curvature = length*(db+2*(b/hc+db)+2*np.log(2*hc/r)*(2*db+hc*ddb))
    assert curvature < 0
    dz = np.sqrt(-2*delta/curvature)
    # Integrate dPsi_eq/dz rather than subtracting two fluxes of order 1e13 Wb.
    x, w = np.polynomial.legendre.leggauss(4)
    def gap(d):
        return .5*d*np.dot(w, [slope(hc-.5*d*(1+v)) for v in x])
    exact = brentq(lambda d: gap(d)-delta, 0., 1.1*dz, xtol=1.e-5)
    assert hc-exact >= 4*r and abs(exact/dz-1.) < 1.e-3
    fold.update(curvature_Wb_m2=curvature, quadratic_m=dz, gap_m=exact)
    if hc-1.e5 > 4*r:
        fold['gap_at_100km_Wb'] = gap(1.e5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hours', type=int, default=48)
    hours = parser.parse_args().hours
    times = [REFERENCE-timedelta(hours=h) for h in range(hours, -1, -1)]
    frames, obs = zip(*(vertical_field(t) for t in times))
    center, tangent = fit_pil(frames[-1], (362., 344.))
    clean = [np.where(np.isfinite(b), b, 0.) for b in frames]
    assert all(np.isfinite(b[240:440, 250:450]).all() for b in frames)
    smoothed = [gaussian_filter(b, 1.) for b in clean]
    tests = [calibration(clean[i], center, tangent) for i in [0, hours//2, hours]]
    print('Known shifts (px)', np.array(tests)[:, :, :2].tolist())
    assert np.isfinite(tests).all()
    result = dict(epochs=list(obs), center=center.tolist(), tangent=tangent.tolist(),
                  tests=tests, cases={})
    for length, r, step, cc in [(36, 10, 1, .8), (36, 7, 1, .8), (36, 14, 1, .8),
                                (24, 10, 1, .8), (48, 10, 1, .8), (36, 10, 1, .9),
                                (36, 10, 2, .8)]:
        key = f'{length}_{r}_{step}_{cc}'
        out = np.array([track(f, g, center, tangent, length, r, cc)
                        for f, g in zip(smoothed[::step], smoothed[step::step])])
        v = out[:, 0]*DX_M/(3600*step)
        if not np.isfinite(v).all():
            result['cases'][key] = dict(bad_intervals=np.flatnonzero(~np.isfinite(v)).tolist(),
                                        min_fraction=out[:, 2].min())
            print(key, result['cases'][key])
            continue
        stats = dict(v=v.tolist(), min_fraction=out[:, 2].min(), med_corr=np.median(out[:, 3]),
                     average=v.mean(), **velocity_limit(v, cadence=3600.*step))
        if key == '36_10_1_0.8':
            if hours >= 48:
                stats['first_half'] = velocity_limit(v[:hours//2])
                stats['second_half'] = velocity_limit(v[hours//2:])
            stats['detrended'] = velocity_limit(v, 'linear')
            reverse = np.array([-DX_M/3600*track(g, f, center, tangent)[0]
                                for f, g in zip(smoothed, smoothed[1:])])
            stats['reverse_missing'] = np.flatnonzero(~np.isfinite(reverse)).tolist()
            if np.isfinite(reverse).all():
                stats['reverse'] = reverse.tolist()
                stats['symmetrized'] = velocity_limit((v+reverse)/2)
        result['cases'][key] = stats
        print(key, *(stats[k] for k in ['min_fraction', 'med_corr', 'rms_m_s', 'eta']))
    with np.load(ROOT/'results/coupled_flare_positive_case/lightcurves.npz') as z:
        delta = float(abs(z['local_flux_GW_Wb']-z['local_flux_control_Wb']).max())
    field = PotentialStrappingField(clean[-1].shape, DX_M, center, tangent, 18.e6)
    coeff = [field.coefficients(b*1.e-4) for b in clean]
    result['fold'] = {}
    for radius in [2., 1., 1.5]:
        folded = [field.fold(c, radius*1.e6, 36.e6, delta) for c in coeff]
        for c, row in zip(coeff, folded):
            proximity(field, c, row, radius*1.e6, delta)
        def take(key):
            return np.array([np.nan if r is None else r[key] for r in folded])
        flux = take('equilibrium_linked_flux_Wb')
        h = take('critical_height_Mm')
        changes = np.diff(flux)
        rate = np.abs(changes[np.isfinite(changes)])/3600.
        if not len(rate):
            result['fold'][str(radius)] = dict(n=0)
            continue
        info = dict(n=len(rate), folds=folded,
                    gap_quantiles_m=np.nanquantile(take('gap_m'), [0., .5, 1.]).tolist(),
                    minmax_height=[np.nanmin(h), np.nanmax(h)],
                    last_step_Wb=changes[-1] if np.isfinite(changes[-1]) else None,
                    rate_quantiles=np.quantile(rate, [0., .1, .5, .9, 1.]).tolist(),
                    rate_ratio=(delta/60.)/np.median(rate))
        print(radius, {k:v for k, v in info.items() if k != 'folds'})
        result['fold'][str(radius)] = info
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST/f'observed_channel_{hours}.json').write_text(json.dumps(
        result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
