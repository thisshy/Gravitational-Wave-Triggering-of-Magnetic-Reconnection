"""Colored physical backgrounds for the existing solar flare model.

All amplitudes below are effective projected/local model parameters, not
measurements of solar forcing.
"""
from pathlib import Path
import csv
import gc
import json
import sys
import time
import hashlib

import numpy as np
from scipy.special import beta, loggamma
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/universal_response'))
from common import inputs, TF
from flare_model import parameters, integrate
from calculate_general_laws import phase_mixture_tv

DEST = ROOT / 'results/observability_20261017'
TAUS = [300., 1800., 10000.]
FRACTIONS = np.array([.01, .03, .1, .3, 1.])
SOURCE_SCALES = np.array([0., .0403589, 1.])
N_NOISE = 64
NOISE_CADENCE = 5.


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exact_integrated_ou(grid, samples, tau, rng):
    """Stationary unit-variance OU q and its integral, using exact joint steps."""
    q = np.empty((samples, len(grid)))
    phi = np.zeros_like(q)
    q[:, 0] = rng.normal(size=samples)
    for k, step in enumerate(np.diff(grid)):
        xx = step / tau
        one_minus = -np.expm1(-xx)
        rho = np.exp(-xx)
        var_q = -np.expm1(-2*xx)
        covariance = tau * one_minus**2
        var_i = tau**2 * (2*xx + 4*np.expm1(-xx) - np.expm1(-2*xx))
        conditional_i = max(var_i - covariance**2 / var_q, 0.)
        z = rng.normal(size=(2, samples))
        dq = np.sqrt(var_q) * z[0]
        phi[:, k+1] = phi[:, k] + tau*one_minus*q[:, k] + covariance/np.sqrt(var_q)*z[0] + np.sqrt(conditional_i)*z[1]
        q[:, k+1] = rho*q[:, k] + dq
    return q, phi


def standard_error(values):
    return float(np.std(values, ddof=1)/np.sqrt(len(values))) if len(values)>1 else None


def empirical_cdf_gap(x, y):
    grid = np.sort(np.unique(np.r_[x, y]))
    a = np.searchsorted(np.sort(x), grid, side='right')/len(x)
    b = np.searchsorted(np.sort(y), grid, side='right')/len(y)
    return float(np.max(np.abs(a-b)))


def loading_background():
    started = time.time()
    p = parameters()
    source = ROOT/'results/coupled_flare_positive_case/lightcurves.npz'
    z = np.load(source)
    oldtime = z['local_time_s']
    oldphi = np.stack((z['local_flux_control_Wb'], z['local_flux_GW_Wb']))
    baseline = integrate(oldtime, oldphi, p)
    baseline_time = np.array([r['B1_time_s'] for r in baseline['branch_statistics']])
    grid = np.r_[np.arange(oldtime[0], oldtime[-1], NOISE_CADENCE), oldtime[-1]]
    base = np.interp(grid, oldtime, oldphi[0])
    difference = np.interp(grid, oldtime, oldphi[1]-oldphi[0])
    source_flux = base[None, :] + SOURCE_SCALES[:, None]*difference[None, :]
    source0 = integrate(grid, source_flux, p)
    noiseless = np.array([r['B1_time_s'] for r in source0['branch_statistics']])
    check = np.max(np.abs(noiseless[[0, 2]]-baseline_time))
    if check > .1:
        raise RuntimeError(f'Five-second flux interpolation changed baseline B1 by {check} s')
    del baseline
    n_amp, n_source = len(FRACTIONS), len(SOURCE_SCALES)
    times = np.full((len(TAUS), n_amp, N_NOISE, n_source), np.nan)
    peak = np.empty_like(times)
    sample_rows = []
    examples = {}
    summary_rows = []
    process_q = []
    process_phi = []
    rng = np.random.default_rng()
    for itau, tau in enumerate(TAUS):
        qq, pp = exact_integrated_ou(grid, N_NOISE, tau, rng)
        process_q.append(qq)
        process_phi.append(pp)
        for first in range(0, N_NOISE, 16):
            last = min(first+16, N_NOISE)
            # Rows: amplitude, independent realization, source flux scale.
            flux = (source_flux[None, None, :, :]
                    + FRACTIONS[:, None, None, None]*p['background_loading_Wb_s']*pp[None, first:last, None, :])
            curve = integrate(grid, flux.reshape(-1, len(grid)), p)
            stats = curve['branch_statistics']
            for ia in range(n_amp):
                for j in range(first, last):
                    for isrc in range(n_source):
                        row = stats[(ia*(last-first)+(j-first))*n_source+isrc]
                        tt = row['B1_time_s']
                        times[itau, ia, j, isrc] = np.nan if tt is None else tt
                        peak[itau, ia, j, isrc] = row['peak_flux_W_m2']
                        sample_rows.append(dict(tau_s=tau, loading_fraction=float(FRACTIONS[ia]),
                            independent_noise_unit=j, source_flux_scale=float(SOURCE_SCALES[isrc]),
                            B1_time_s='' if tt is None else tt, right_censored=tt is None,
                            censoring_time_s=float(grid[-1]), peak_irradiance_W_m2=row['peak_flux_W_m2']))
            if first == 0:
                for ia in [0, 2, 4]:
                    for isrc in range(n_source):
                        k = ia*(last-first)*n_source+isrc
                        examples[f'flux_tau{int(tau)}_amp{ia}_source{isrc}'] = curve['xray_flux_W_m2'][k].copy()
            print(json.dumps(dict(event='OU_B1', tau_s=tau, noise_units_done=last, total_noise_units=N_NOISE,
                elapsed_s=time.time()-started)), flush=True)
            del curve
            gc.collect()
        for ia, fraction in enumerate(FRACTIONS):
            control = times[itau, ia, :, 0]
            r_control = np.nan_to_num(control, nan=float(grid[-1]))
            for isrc in [1, 2]:
                driven = times[itau, ia, :, isrc]
                r_driven = np.nan_to_num(driven, nan=float(grid[-1]))
                valid = np.isfinite(control)&np.isfinite(driven)
                advance = control[valid]-driven[valid]
                restricted = r_control-r_driven
                # Deadline halfway between the corresponding no-noise onsets.
                deadline = float(.5*(noiseless[0]+noiseless[isrc]))
                indicators = (driven<=deadline).astype(float)-(control<=deadline).astype(float)
                summary_rows.append(dict(tau_s=tau, loading_fraction=float(fraction),
                    loading_rate_rms_Wb_s=float(fraction*p['background_loading_Wb_s']),
                    source_flux_scale=float(SOURCE_SCALES[isrc]),
                    no_noise_B1_advance_s=float(noiseless[0]-noiseless[isrc]),
                    independent_noise_units=N_NOISE, completed_pairs=int(valid.sum()),
                    control_censored=int(np.isnan(control).sum()), driven_censored=int(np.isnan(driven).sum()),
                    paired_advance_mean_complete_s=float(advance.mean()) if len(advance) else None,
                    paired_advance_SE_complete_s=standard_error(advance),
                    restricted_mean_advance_s=float(restricted.mean()),
                    restricted_mean_advance_SE_s=standard_error(restricted),
                    control_B1_sd_complete_s=float(np.std(control[np.isfinite(control)],ddof=1)),
                    driven_B1_sd_complete_s=float(np.std(driven[np.isfinite(driven)],ddof=1)),
                    control_restricted_B1_sd_s=float(np.std(r_control,ddof=1)),
                    cutoff_time_s=deadline,
                    cutoff_probability_change=float(indicators.mean()),
                    cutoff_probability_change_SE=standard_error(indicators),
                    empirical_restricted_CDF_gap=empirical_cdf_gap(r_control,r_driven)))
    response = np.load(ROOT/'results/universal_response_20261009/flare_distance/B1_flux_response.npz')
    tker, kernel = response['time_s'], response['kernel_per_Wb']
    # J(u) = integral_u^T K_Phi(s) ds, obtained by reversed trapezoids.
    tail = np.r_[np.cumsum((.5*(kernel[1:]+kernel[:-1])*np.diff(tker))[::-1])[::-1],0.]
    # Integrate z' = J - z/tau exactly on each linear segment of J.
    # This gives the population variance without a Monte Carlo estimate.
    variance = []
    steps = np.diff(tker)
    sigma = 0.1 * p['background_loading_Wb_s']
    for tau in TAUS:
        zconv = np.zeros_like(tail)
        for i, dt in enumerate(steps):
            weight = -np.expm1(-dt/tau)
            slope = (tail[i+1] - tail[i])/dt
            zconv[i+1] = (np.exp(-dt/tau)*zconv[i] + tau*weight*tail[i]
                          + tau*(dt - tau*weight)*slope)
        var = 2*sigma**2*np.trapezoid(tail*zconv, tker)
        correction = sigma*np.trapezoid(tail*np.exp(-(tker-tker[0])/tau), tker)
        variance.append(dict(tau_s=tau, linear_population_timing_SD_s=np.sqrt(var),
                             conditional_SD_s=np.sqrt(max(var-correction**2, 0.))))
    write_json(DEST/'physical_noise_loading_population_variance.json', dict(rows=variance))
    jgrid = np.interp(grid, tker, tail, left=tail[0], right=0.)
    linear_rows=[]
    for itau,tau in enumerate(TAUS):
        # Linear B1 advancement for unit loading-rate RMS, propagated by exact OU paths.
        lin = np.trapz(process_q[itau]*jgrid[None,:], grid, axis=1)
        for fraction in FRACTIONS:
            shift=lin*fraction*p['background_loading_Wb_s']
            linear_rows.append(dict(tau_s=tau, loading_fraction=float(fraction),
                first_order_B1_jitter_sd_s=float(np.std(shift,ddof=1)),
                first_order_mean_advance_s=float(shift.mean()),
                first_order_mean_SE_s=standard_error(shift)))
    write_csv(DEST/'physical_noise_loading_samples.csv',sample_rows)
    write_csv(DEST/'physical_noise_loading_summary.csv',summary_rows)
    write_csv(DEST/'physical_noise_loading_linear_check.csv',linear_rows)
    np.savez_compressed(DEST/'physical_noise_loading.npz',tau_s=TAUS,
        loading_fraction=FRACTIONS,source_flux_scale=SOURCE_SCALES,B1_time_s=times,
        peak_irradiance_W_m2=peak,censoring_time_s=grid[-1],no_noise_B1_time_s=noiseless,
        input_time_s=grid,unit_ou_loading_rate=np.asarray(process_q),
        unit_integrated_loading_Wb_per_Wb_s=np.asarray(process_phi),
        kernel_loading_weight_s_per_Wb=jgrid)
    np.savez_compressed(DEST/'physical_noise_lightcurve_examples.npz',time_s=source0['time_s'],
        no_noise_flux_W_m2=source0['xray_flux_W_m2'],**examples)
    report=dict(scope='Fixed existing paired MHD flux histories followed by the full active-region and radiative ODE; not a rerun of MHD or phase averaging',
        source_file=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_flux_scales=SOURCE_SCALES.tolist(), source_scale_interpretation='0.0403589 is the established approximately 60-s scalar magnetic-flux-history benchmark; 1 is the existing 21.75-min reference. Scaling flux histories does not assert equivalence to a new GW mass or distance.',
        tau_s=TAUS,loading_fraction=FRACTIONS.tolist(),independent_units_per_tau=N_NOISE,
        random_seed='Unspecified; new numpy.default_rng entropy; exact sampled noise realizations saved',
        loading_model='Stationary OU loading rate q, with deltaPhi(t_i)=0; independent of the original MHD realization',
        amplitude_status='Effective local loading-rate parameter scan, not observationally calibrated photospheric flux rates',
        common_noise='The same solar loading process is used for each source-history branch and amplitude within an independent unit',
        noise_sampling_interval_s=NOISE_CADENCE,B1_output_interval_s=1.,ode_max_step_s=5.,
        baseline_interpolation_B1_difference_s=float(check),no_noise_B1_time_s=noiseless.tolist(),
        input_interval_s=[float(grid[0]),float(grid[-1])],
        censoring='No magnetic-flux extrapolation; trajectories not crossing B1 inside the known flux interval are right censored. Complete-pair summaries are conditional. Restricted means include all realizations at min(T_B1,T_end).',
        cadence_scope='A trailing 60-s average of model 1-8 Angstrom irradiance. Instrument noise is handled separately.',
        summaries=summary_rows,linear_checks=linear_rows,wall_s=time.time()-started)
    write_json(DEST/'physical_noise_loading_report.json',report)
    return report


def colored_mechanical():
    started=time.time()
    gamma_all,sigma_all,c_all,_,_,_=inputs(64)
    gamma,sigma,c=gamma_all[1::2],sigma_all[1::2],c_all[1::2]
    modes=json.loads((ROOT/'results/hot_radiative_modes.json').read_text())[:64]
    coupling=-2*np.array([r['C'][0] for r in modes])*.01/1e8
    white=.5*coupling[:,None]*coupling[None,:]*TF*beta((gamma[:,None]+gamma[None,:])*TF/2,.5)
    # Angular frequency x=omega*Tf. I_n is the exact Fourier transform of G_n^-1.
    nodes,weights=leggauss(768)
    xx=20*(nodes+1)
    ff=xx/(2*np.pi*TF)
    wf=20*weights/(2*np.pi*TF)
    pp=gamma*TF
    lnI=(np.log(TF)+(pp[:,None]-1)*np.log(2)-loggamma(pp[:,None])
         +2*np.real(loggamma((pp[:,None]+1j*xx[None,:])/2)))
    I=np.exp(lnI)
    kernels=[]
    white_quad=(coupling[:,None]*I*wf[None,:])@(coupling[:,None]*I).T
    qerror=float(np.max(np.abs(np.diag(white_quad)-np.diag(white))/np.diag(white)))
    if qerror>.003:
        raise RuntimeError(f'Colored covariance white-limit quadrature mismatch {qerror}')
    taus=[0.]+TAUS
    asds=np.r_[0.,np.geomspace(1e-14,1e-9,31)]
    curves=[];conditions=[];grams=[];check_cov=[]
    source_white=np.column_stack((c.real,-c.imag))/sigma[:,None]
    for tau in taus:
        covariance=white if tau==0 else (coupling[:,None]*I*(wf/(1+(2*np.pi*ff*tau)**2))[None,:])@(coupling[:,None]*I).T
        kernels.append(covariance)
        normalized=covariance/sigma[:,None]/sigma[None,:]
        scale=1/np.max(np.diag(normalized))
        lam,basis=np.linalg.eigh(normalized*scale)
        minimum=float(lam.min())
        lam=np.maximum(lam,0.)
        vectors=basis.T@source_white
        def gram(asd):
            return vectors.T@(vectors/(1+asd*asd/scale*lam)[:,None])
        def bound(asd):
            return phase_mixture_tv(np.maximum(np.linalg.eigvalsh(gram(asd)),0.))
        gvals=[]
        for aa in asds:
            gg=gram(aa);value=phase_mixture_tv(np.maximum(np.linalg.eigvalsh(gg),0.))
            curves.append(dict(correlation_time_s=tau, low_frequency_acceleration_ASD=float(aa),
                acceleration_rms_m_s2=None if tau==0 else float(aa/(2*np.sqrt(tau))),
                final_B1_probability_change_upper_bound=value,
                mode10_added_seed_variance=float(aa*aa*covariance[9,9])))
            gvals.append(np.linalg.eigvalsh(gg))
        grams.append(gvals)
        for target in [.1,.05,.01]:
            root=brentq(lambda loga:bound(10**loga)-target,-14,-8,xtol=1e-7)
            conditions.append(dict(correlation_time_s=tau,target_probability_change=target,
                max_low_frequency_acceleration_ASD=float(10**root),
                corresponding_acceleration_rms_m_s2=None if tau==0 else float(10**root/(2*np.sqrt(tau)))))
        check_cov.append(dict(correlation_time_s=tau, covariance_eigenvalue_roundoff=minimum,
            mode10_variance_relative_to_white_same_low_frequency_ASD=float(covariance[9,9]/white[9,9])))
        print(json.dumps(dict(event='colored_mechanical',correlation_time_s=tau,elapsed_s=time.time()-started)),flush=True)
    write_csv(DEST/'physical_noise_mechanical_bounds.csv',curves)
    write_csv(DEST/'physical_noise_mechanical_thresholds.csv',conditions)
    np.savez_compressed(DEST/'physical_noise_mechanical.npz',correlation_time_s=taus,
        low_frequency_ASD=asds,normalized_frequency=xx,frequency_Hz=ff,
        mode_gamma_per_s=gamma,window_transform_s=I,covariance_per_ASD_squared=np.asarray(kernels),
        gram_eigenvalues=np.asarray(grams))
    report=dict(formation_time_s=TF,even_modes=64,odd_modes='Original background retained; not directly driven in the specified common channel',
        covariance='Sigma_ij(A0,tau)=Sigma_N,ij+A0^2 g_i g_j int_0^infty I_i(f) I_j(f)/(1+(2pi f tau)^2) df',
        spectrum='Single-sided OU acceleration PSD S_a(f)=A0^2/(1+(2pi f tau)^2), with A0=2 sigma_a sqrt(tau)',
        amplitude_status='Effective prescribed spatial mechanical projection; not measured from km/s solar velocities',
        interpretation='The same-low-frequency-ASD comparison isolates correlation-time filtering; it does not compare processes of equal acceleration RMS.',
        event_scope='Total variation of phase-mixture seeds bounds any later common final B1 event, including nonlinear MHD, active-region dynamics and independent additional loading/measurement noise. It is a ceiling, not a calculated event probability.',
        white_limit_quadrature_max_diagonal_relative_difference=qerror,checks=check_cov,
        necessary_conditions=conditions,wall_s=time.time()-started)
    write_json(DEST/'physical_noise_mechanical_report.json',report)
    return report


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    started=time.time()
    loading=loading_background()
    mechanical=colored_mechanical()
    write_json(DEST/'physical_noise_completion.json',dict(loading_report='physical_noise_loading_report.json',
        mechanical_report='physical_noise_mechanical_report.json',wall_s=time.time()-started,
        complete=True,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(json.dumps(dict(event='complete',wall_s=time.time()-started)),flush=True)

if __name__=='__main__':
    main()
