"""Reweight the mean conditional bound over catalog sources passing the
existing favorable one-minute response selection, not over observed flares.
Keep the equal-mass, nonspinning waveform convention of that selection.
"""
import bz2
import json
import sys
import numpy as np

from scipy.fft import rfft, rfftfreq
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq
from scipy.special import loggamma, gammaln, ndtr

from seed_sensitivity import ROOT, OUT, REF, UNIT, prior, solve_bound, TARGET
from input_limit import FrozenSeedFilter, FREQUENCY, trapezoidal_weights

sys.path.insert(0, str(ROOT/'scripts'))
from estimate_optimistic_smbhb_trigger_rate import DATA, distances, C_MPC_YR


def catalogs():
    template = json.loads((ROOT/'results/optimistic_smbhb_trigger_rate.json').read_text())['response']
    selection = json.loads((ROOT/'results/optimistic_smbhb_one_minute.json').read_text())
    mgrid = np.array(template['source_mass_grid_Msun'])
    resp = np.array(template['max_phase_and_arrival_first_order_response_s_at_100Mpc'])
    minimum = selection['alpha_for_60s_B1_advance']*selection['reference_first_order_response_s']
    result = {}
    for label, model in selection['models'].items():
        cache = OUT/(model['catalog_file']+'.selected.npz')
        if not cache.exists():
            with bz2.open(DATA/model['catalog_file'], 'rt') as f:
                z, m1, m2, weight = np.loadtxt(f, usecols=[0,1,2,22], unpack=True)
            mz = (m1+m2)*(1+z)
            dc, dl = distances(z)
            alpha = np.interp(np.log10(mz), np.log10(mgrid), resp, left=0, right=0)
            keep = (z < 1) & (100*alpha >= minimum*dl) & (dl > 0)
            rate = 4*np.pi*C_MPC_YR*weight*dc**2
            np.savez(cache, mass=mz[keep], distance=dl[keep], rate=rate[keep])
        with np.load(cache) as data:
            m, d, w = data['mass'], data['distance'], data['rate']
        assert len(w) == model['eligible_catalog_rows_equal_mass']
        np.testing.assert_allclose(w.sum(), model['optimistic_equal_mass_rate_per_year'],rtol=1.e-8,atol=0)
        result[label] = m/1e9, d/100, w/w.sum()
    return result


def project(masses, times, fine):
    """Both quadratures via the Fourier representation of the tanh window.
    In scaled time the strain rate is mass independent. Integration by parts
    differentiates the window, avoiding undersampling of narrow windows.
    """
    with np.load(ROOT/'results/oscillatory_rate_reference.npz') as archive:
        t = archive['time_s']*1000.
        u = archive['strain_rate']
    # The earliest requested point lies in the archive. The end is in the
    # damped tail. Never wrap an inspiral across the end of the waveform.
    span = 655360.
    take = t >= -span/min(masses)-2.e3
    interp = CubicSpline(t[take], u[take], extrapolate=False)
    assert t[0] < -span/min(masses)
    n = 32768 if fine else 16384
    time = np.arange(-n//2, n//2)*(2*span/n)
    wave = rfftfreq(n, 2*span/n)
    count = np.searchsorted(wave, 6.e-4)
    f = wave[1:count]
    omega = 2*np.pi*f
    rec = FrozenSeedFilter(FREQUENCY)
    p = rec.p[:, None]
    win = 1.e4*np.exp((p-1)*np.log(2)-gammaln(p)
                      +2*loggamma(p/2+1j*np.pi*f*1.e4).real)
    b = -.5e8*rec.g
    kernel = (b/rec.sigma)[:, None]*win*omega
    factor = rec.acceleration_factor(np.ones_like(FREQUENCY), trapezoidal_weights(FREQUENCY))
    U, sv, _ = np.linalg.svd(UNIT*factor, full_matrices=False)
    # Separate mode and arrival indices by compressing the smooth window.
    left, s, right = np.linalg.svd(U.T@kernel, full_matrices=False)
    keep = s > s.max()*1.e-13
    basis = left[:, keep]*s[keep]
    exp = np.exp(-1j*times[:, None]*omega)
    matrix = (right[keep, None]*exp).reshape(-1, len(f))
    # Factor 2 combines +/- frequencies. (-1)^k shifts the time origin.
    ft = (2j/n)*(-1.)**np.arange(1, count)
    values = []
    for start in range(0, len(masses), 48):
        rate = np.nan_to_num(interp(time/masses[start:start+48, None]))
        templates = np.stack([rate.real, -rate.imag], axis=1)
        spec = rfft(templates, axis=-1)[:, :, 1:count]*ft
        proj = (spec@matrix.T).real.reshape(len(rate), 2, -1, len(times))
        values.append((basis@proj).transpose(0, 3, 2, 1))
    return np.concatenate(values), sv


def tables(fine):
    # Project to the principal component for a lower bound; put the minor
    # axis back by a triangle inequality, pairing phases +/- phi at fixed
    # cos(phi). The price of that step is at most c*lambda_min/2 (A2).
    z = np.linspace(-10, np.log(100), 2401 if fine else 1201)
    a = np.exp(z)[:, None]
    n = 256 if fine else 128
    c = np.cos((np.arange(n)+.5)*np.pi/(2*n))
    shift = a*c
    lo, hi = np.zeros(len(z)), 10*np.ones(len(z))
    for _ in range(40):
        r = .5*(lo+hi)
        score = np.expm1(-.5*shift**2+r[:, None]*shift)
        score += np.expm1(-.5*shift**2-r[:, None]*shift)
        ok = score.mean(axis=1) >= 0
        lo,hi = np.where(ok,lo,r),np.where(ok,r,hi)
    proj = (ndtr(shift-r[:,None])+ndtr(-shift-r[:,None])).mean(axis=1)-2*ndtr(-r)
    # Integrate directions and orientations, after the phase integral.
    n = 24 if fine else 14
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = (x+1)/2,w/2
    psi = np.pi*(np.arange(n)+.5)/n
    F = (1-x[:,None,None]**2)*np.hypot((1+x[:,None]**2)/2*np.cos(psi), x[:,None]*np.sin(psi))
    wt = np.broadcast_to(w[:,None,None]*w[None,:,None]/n,F.shape).ravel()
    assert abs(wt@(F.ravel()**2)-16/75) < 1.e-12
    def averaged(u):
        arg = np.log(u[:,None]*F.ravel())
        return np.interp(arg,z,proj,left=0.)@wt
    grid = np.linspace(-9, np.log(100), 1201 if fine else 601)
    curve = np.concatenate([averaged(u) for u in np.array_split(np.exp(grid),24)])
    tab = PchipInterpolator(grid, curve)
    def bounds(lam):
        major = np.sqrt(np.maximum(0,lam[...,1]))
        arg = np.log(np.maximum(major,1.e-30))
        low = tab(np.clip(arg,grid[0],grid[-1]))
        low = np.where(arg<grid[0],0.,low)
        extra = np.exp(-.5)/np.sqrt(2*np.pi)*(8/75)*np.maximum(0.,lam[...,0])
        # For tabulated amplitudes below the lower edge use the full trace
        # bound, and cap unrepresented large amplitudes conservatively at 1.
        tiny = np.exp(-.5)/np.sqrt(2*np.pi)*(8/75)*major**2
        high = np.where(arg<grid[0],tiny,low)+extra
        high = np.where(arg>grid[-1],1.,np.minimum(high,1.))
        return low,high
    return bounds


def run(fine):
    sample = catalogs()
    times, wt = prior(64 if fine else 32,24.,'uniform')
    masses = np.concatenate([[1.],*[row[0] for row in sample.values()]])
    x, sv = project(masses,times,fine)
    ref = solve_bound(x[0],sv,wt,10,True)
    np.testing.assert_allclose(ref['limit'],REF,rtol=2.e-5)
    bracket = tables(fine)
    results = {}
    k = 1
    for label,(m,d,w) in sample.items():
        signal = x[k:k+len(m)]/d[:,None,None,None]
        k += len(m)
        def evaluate(asd):
            v = signal/np.hypot(1.,sv*asd)[:,None]
            vals = np.linalg.eigvalsh(v.swapaxes(-2,-1)@v)
            l,h = bracket(vals)
            return float(w@(l@wt)),float(w@(h@wt))
        crossing = [brentq(lambda a: evaluate(a)[i]-TARGET, 0., REF, xtol=1.e-9)
                    for i in (0,1)]
        row = dict(count=len(m), tv_at_reference=evaluate(REF), tv_at_zero=evaluate(0.),
                   limit_bracket=crossing)
        print(label,row,flush=True)
        results[label] = row
    return results

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    result = dict(asd_unit=UNIT,target=TARGET,reference=REF,
                  selection='Equal-mass R60 candidates with catalog-normalized weights. '
                            'New, independent arrival, direction, inclination and phase draws. '
                            'Numerical projection and triangle-inequality brackets on mean conditional TV.',
                  coarse=run(False),fine=run(True))
    for label,row in result['fine'].items():
        np.testing.assert_allclose(row['limit_bracket'], result['coarse'][label]['limit_bracket'],rtol=.005,atol=0.)
    (OUT/'population.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
