"""Analytic timing laws, source-derived Gaussian bounds, and exact phase mixing.

Equal-covariance Gaussian TV is standard probability theory. Continuous-phase
TV is computed in the at-most-two-dimensional whitened signal subspace.
"""
import time
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr, dawsn, beta, logsumexp
from common import ROOT, OUT, TF, inputs, setup_outputs, write_json
from analyze_phase_background import symmetric_shift_tv


def timing_cdf(x, r):
    r = abs(r)
    if x == 0:
        return float(ndtr(-r / 2))
    if x > 0:
        v = np.exp(min(x, 700.))
        return float(ndtr(-r / (1 + v)) + ndtr(-r / np.expm1(min(x, 700.))))
    v = np.exp(x)
    return float(ndtr(-r / (1 + v)) - ndtr(r / np.expm1(x)))


def timing_laws():
    r = np.geomspace(.001, 10., 241)
    probabilities = [.01, .05, .16, .5, .84, .95, .99]
    quantiles = np.array([[brentq(lambda x: timing_cdf(x, rr) - p, -40, 40,
                                  xtol=1e-12) for p in probabilities] for rr in r])
    mean = np.array([np.sqrt(2) * quad(lambda x: dawsn(x / np.sqrt(2)), 0, rr,
                                      epsabs=1e-11)[0] for rr in r])
    exceed = np.array([[1 - timing_cdf(x, rr) for x in [.01, .1, .5, 1.]] for rr in r])
    np.savez_compressed(OUT / 'single_mode_law.npz', seed_to_noise=r,
                        quantile_probabilities=probabilities, quantiles_gamma_dt=quantiles,
                        mean_gamma_dt=mean, exceed_threshold_gamma_dt=[.01, .1, .5, 1.],
                        exceed_probability=exceed)
    pair = __import__('json').loads((ROOT / 'results/paired_timing.json').read_text())
    rr, gamma = pair['mode10_seed_to_noise'], pair['mode10_gamma_per_s']
    mean_reference = np.sqrt(2) / gamma * quad(lambda x: dawsn(x / np.sqrt(2)), 0, rr)[0]
    summary = dict(reference_mode_number=10, reference_seed_to_noise=rr,
                   reference_gamma_per_s=gamma, reference_mean_advance_s=mean_reference,
                   probability_advance=float(ndtr(abs(rr) / 2)),
                   reference_probability_advance_over_seconds={str(t): 1 - timing_cdf(gamma * t, rr)
                                                               for t in [60, 300, 600, 1800]},
                   scope='Single real growing mode, constant late growth, Gaussian frozen seeds, common amplitude threshold',
                   distinction='Paired timing probability is not an ensemble event-probability difference')
    write_json(OUT / 'single_mode_law_summary.json', summary)
    return summary


def phase_mixture_tv(eigenvalues, ntheta=96, nphase=256):
    """TV by the radial likelihood-ratio crossing in the 2D signal subspace."""
    lam = np.maximum(np.asarray(eigenvalues, float), 0.)
    if lam.max() == 0:
        return 0.
    phi = (np.arange(nphase) + .5) * 2 * np.pi / nphase
    mu = np.column_stack([np.sqrt(lam[0]) * np.cos(phi), np.sqrt(lam[1]) * np.sin(phi)])
    norm2 = np.sum(mu * mu, axis=1)
    theta = (np.arange(ntheta) + .5) * 2 * np.pi / ntheta
    values = []
    for angle in theta:
        d = mu @ np.array([np.cos(angle), np.sin(angle)])

        def log_ratio(radius):
            return float(logsumexp(np.logaddexp(radius * d, -radius * d)
                                   - np.log(2.) - .5 * norm2) - np.log(nphase))

        hi = 2.
        while log_ratio(hi) < 0:
            hi *= 2
            if hi > 1e5:
                values.append(0.)
                break
        else:
            a = brentq(log_ratio, 0., hi, xtol=1e-11)
            # Analytic radial integral of each shifted Gaussian beyond a(theta).
            tail = (np.exp(-.5 * norm2 - .5 * a * a + a * d)
                    + d * np.sqrt(2 * np.pi) * np.exp(.5 * (d * d - norm2)) * ndtr(d - a))
            values.append(float(tail.mean() - np.exp(-.5 * a * a)))
    return float(np.mean(values))


def bounds():
    gamma_all, sigma_all, c_all, _, _, case = inputs()
    gamma, sigma, c = gamma_all[1::2], sigma_all[1::2], c_all[1::2]
    rows = __import__('json').loads((ROOT / 'results/hot_radiative_modes.json').read_text())
    b = np.array([r['C'][0] for r in rows]) * .01
    coupling = -2 * b / 1e8
    kernel = .5 * coupling[:, None] * coupling[None, :] * TF
    kernel *= beta((gamma[:, None] + gamma[None, :]) * TF / 2, .5)
    white = kernel / sigma[:, None] / sigma[None, :]
    reference = 1 / np.max(np.diag(white))
    values, basis = np.linalg.eigh(white * reference)
    roundoff = float(values.min())
    values = np.maximum(values, 0.)
    vectors = basis.T @ (np.column_stack([c.real, -c.imag]) / sigma[:, None])
    fixed_phase = np.array([np.cos(case['polarization_phase_rad']), np.sin(case['polarization_phase_rad'])])
    phi = (np.arange(512) + .5) * 2 * np.pi / 512
    circle = np.column_stack([np.cos(phi), np.sin(phi)])

    def gram(asd):
        return vectors.T @ (vectors / (1 + asd * asd / reference * values)[:, None])

    def evaluate(asd):
        g = gram(asd)
        lam = np.maximum(np.linalg.eigvalsh(g), 0.)
        rho = np.sqrt(fixed_phase @ g @ fixed_phase)
        rhophase = np.sqrt(np.einsum('ij,jk,ik->i', circle, g, circle))
        fixed_tv = float(2 * ndtr(rho / 2) - 1)
        antipodal_bound = float(symmetric_shift_tv(rhophase).mean())
        exact_phase_tv = phase_mixture_tv(lam)
        return dict(acceleration_ASD=asd, rho_fixed=rho, gram_eigenvalues=lam.tolist(),
                    fixed_phase_ceiling=fixed_tv, phase_convexity_ceiling=antipodal_bound,
                    phase_mixture_tv=exact_phase_tv)

    asd = np.r_[0., np.geomspace(1e-14, 1e-9, 101)]
    rows = []
    for i, a in enumerate(asd):
        row = evaluate(float(a))
        if row['phase_mixture_tv'] > row['phase_convexity_ceiling'] + 2e-4:
            raise RuntimeError('Phase TV exceeded its valid convexity bound')
        rows.append(row)
        if i % 20 == 0:
            print(__import__('json').dumps(dict(event='bounds', rows_done=i + 1, **row)), flush=True)
    necessary = []
    for target in [.1, .05, .01]:
        root = brentq(lambda x: evaluate(10**x)['phase_mixture_tv'] - target, -13, -9, xtol=1e-8)
        necessary.append(dict(target_probability_change=target,
                              maximum_acceleration_ASD_for_phase_blind_event=10**root))
    benchmark = [evaluate(a) for a in [0., 1e-12, 1e-11, 1e-10]]
    checks = []
    for a in [0., 1e-11, 1e-10]:
        lam = np.linalg.eigvalsh(gram(a))
        base = phase_mixture_tv(lam)
        refined = phase_mixture_tv(lam, ntheta=192, nphase=512)
        checks.append(dict(acceleration_ASD=a, base_tv=base, refined_tv=refined,
                           absolute_quadrature_difference=abs(base - refined)))
    summary = dict(source_mass_Msun=1e9, distance_Mpc=100., formation_time_s=TF,
                   fixed_birth_time_relative_peak_s=case['birth_time_relative_peak_s'],
                   phase_distribution='Uniform [0,2pi)',
                   background='Additional independent common-channel Gaussian white acceleration, one-sided ASD',
                   covariance_eigenvalue_roundoff=roundoff, benchmarks=benchmark,
                   necessary_conditions=necessary, quadrature_checks=checks,
                   physical_scope='Any phase-blind event under common subsequent evolution and additive Gaussian seed closure',
                   limitation='ASD values are conditional model parameters, not measured solar backgrounds',
                   novelty='Source-derived seed/covariance application. Gaussian TV and data processing are standard results')
    write_json(OUT / 'probability_bounds_summary.json', summary)
    write_json(OUT / 'probability_bounds_grid.json', rows)
    np.savez_compressed(OUT / 'probability_bounds.npz', acceleration_ASD=asd,
                        fixed_phase_ceiling=[r['fixed_phase_ceiling'] for r in rows],
                        phase_convexity_ceiling=[r['phase_convexity_ceiling'] for r in rows],
                        phase_mixture_tv=[r['phase_mixture_tv'] for r in rows])
    return summary


def modal_phase_scaling():
    gamma, sigma, c, _, threshold, case = inputs()
    phi = (np.arange(512) + .5) * 2 * np.pi / 512
    mean = np.real(c * np.exp(1j * phi[:, None])) / sigma

    def cdf(t, scale):
        lc = np.logaddexp(t / TF, -t / TF) - np.log(2.)
        x = threshold / sigma * np.exp(-gamma * TF * lc)
        escape = ndtr(scale * mean - x) + ndtr(-scale * mean - x)
        return float((-np.expm1(np.log1p(-np.minimum(escape, 1 - 1e-16)).sum(axis=1))).mean())

    clock = brentq(lambda t: cdf(t, 0.) - .5, 1., 3e5)
    x = threshold / sigma * np.exp(-gamma * TF * (np.logaddexp(clock / TF, -clock / TF) - np.log(2.)))
    escape = 2 * ndtr(-x)
    coefficient = .5 * np.sum(x * np.exp(-x * x / 2) / np.sqrt(2 * np.pi)
                              / np.maximum(1 - escape, 1e-300) * abs(c / sigma)**2 / 2)
    scales = np.geomspace(.01, 3., 121)
    change = np.array([cdf(clock, e) - .5 for e in scales])
    np.savez_compressed(OUT / 'modal_phase_scaling.npz', scales=scales,
                        probability_change=change, second_order_coefficient=coefficient,
                        comparison_time_s=clock)
    summary = dict(comparison_time_s=clock, second_order_probability_coefficient=coefficient,
                   uniform_phase_probability_change_at_reference=cdf(clock, 1.) - .5,
                   fixed_birth_time_relative_peak_s=case['birth_time_relative_peak_s'],
                   scope='Exact independent-mode first amplitude-threshold CDF, with 400 modes and uniform phase. Distinct from the spatial local-island event')
    write_json(OUT / 'modal_phase_scaling_summary.json', summary)
    return summary


if __name__ == '__main__':
    setup_outputs()
    started = time.time()
    result = dict(single_mode=timing_laws(), modal_phase=modal_phase_scaling(), bounds=bounds())
    result['wall_s'] = time.time() - started
    write_json(OUT / 'general_laws_completion.json', result)
