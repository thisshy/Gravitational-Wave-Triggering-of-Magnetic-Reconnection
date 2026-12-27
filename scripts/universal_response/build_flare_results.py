"""Summarize full B1 histories and draw independent single-axis flare PNGs."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from common import ROOT, OUT, FIG, write_json
from flare_model import parameters

DATA = OUT/'flare_distance'
DEST = FIG/'flare_results'
DISTANCES = np.array([50., 100., 200., 400., 800.])
COLORS = ['#B7793C', '#416D9B', '#25877B', '#8269A4', '#829441']
plt.rcParams.update({'font.family':'DejaVu Sans', 'mathtext.fontset':'dejavusans',
                     'axes.labelsize':16, 'xtick.labelsize':14, 'ytick.labelsize':14,
                     'legend.fontsize':11.5, 'axes.linewidth':1.,
                     'xtick.direction':'out', 'ytick.direction':'out'})


def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(top=False, right=False)


def save(fig, name):
    DEST.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST/name, dpi=320, facecolor='white')
    plt.close(fig)


def summarize():
    cases = sorted(json.loads((DATA/'completion.json').read_text()), key=lambda x:x['sample'])
    ids = np.array([c['sample'] for c in cases],int)
    if len(set(ids)) != len(ids):
        raise ValueError('Repeated nonlinear draw')
    signed = np.array([c['B1_signed_advance_s'] for c in cases])
    nonlinear = signed.mean(axis=2)
    linear = []
    for d in DISTANCES:
        ref = np.load(DATA/f'matched_xray_D{d:g}_n20000.npz')
        for c in cases:
            if not np.isclose(c['phase_rad'],ref['phase_rad'][c['sample']],atol=1e-14):
                raise ValueError('Control-variate phases do not match the nonlinear draws')
        tt=ref['time_s']
        linear.append(tt[0]-tt[1:].mean(axis=0))
    linear = np.array(linear).T
    count, big = len(ids), len(linear)
    correction = nonlinear-linear[ids]
    cov_l = np.cov(linear,rowvar=False,ddof=1)
    cov_c = np.cov(correction,rowvar=False,ddof=1)
    overlap = np.cov(np.column_stack((linear[ids],correction)),rowvar=False,ddof=1)[:5,5:]
    covariance = cov_l/big+cov_c/count+(overlap+overlap.T)/big
    means = linear.mean(axis=0)+correction.mean(axis=0)
    error = np.sqrt(np.maximum(np.diag(covariance),0.))
    reconnection_times = np.array([c['reconnection_times_after_match_s'] for c in cases],float)
    if not np.all(np.isfinite(reconnection_times)):
        raise ValueError('Missing reconnection event')
    reconn = (reconnection_times[:,0,None]-reconnection_times[:,1:]).reshape(count,5,2)
    stats = [s for c in cases for s in c['branch_statistics']]
    if not all(s['B1_time_s'] is not None for s in stats):
        raise ValueError('A full B1 event is missing')
    relative_balance = [abs(s['energy_balance_residual_J'])/parameters()['energy_scale_J'] for s in stats]
    peaks = np.array([[s['peak_flux_W_m2'] for s in c['branch_statistics']] for c in cases])
    energies = np.array([[s['dissipated_energy_J'] for s in c['branch_statistics']] for c in cases])
    rows=[]
    for j,d in enumerate(DISTANCES):
        rows.append(dict(distance_Mpc=float(d), mean_B1_advance_s=float(means[j]),
                   sampling_standard_error_s=float(error[j]),
                   raw_16_unit_mean_B1_advance_s=float(nonlinear[:,j].mean()),
                   raw_sampling_standard_error_s=float(nonlinear[:,j].std(ddof=1)/np.sqrt(count)),
                   matched_statistical_reference_mean_s=float(linear[:,j].mean()),
                   mean_B1_minus_reference_correction_s=float(correction[:,j].mean()),
                   correction_standard_error_s=float(correction[:,j].std(ddof=1)/np.sqrt(count)),
                   control_variate_correlation=float(np.corrcoef(nonlinear[:,j],linear[ids,j])[0,1]),
                   individual_signed_advance_quantiles_s=np.quantile(signed[:,j,:],[.05,.5,.95]).tolist(),
                   weak_scaled_coefficient_s=float(means[j]*(d/100)**2),
                   weak_scaled_coefficient_standard_error_s=float(error[j]*(d/100)**2)))
    result = dict(source_mass_Msun=1e9, distances_Mpc=DISTANCES.tolist(),
                  matching_time_s=140000., Fourier_harmonics=128, independent_noise_phase_units=count,
                  trajectories_per_unit=11, total_nonlinear_trajectories=count*11,
                  phase_distribution='Existing uniform [0,2pi) draws with antipodal partners',
                  flare_clock='First crossing of 1e-7 W m^-2 by trailing 60-s soft X-ray irradiance',
                  all_branches_reached_B1=True,
                  statistical_reference_units=big,
                  estimator='Mean(L_large)+mean(B1_MHD-L_matched), fixed control-variate coefficient 1',
                  statistical_reference='Linear O/X flux followed by the same activity and radiation B1 clock',
                  uncertainty='One sampling standard error across independent paired units, including reference overlap covariance',
                  distance_covariance_s2=covariance.tolist(), rows=rows,
                  maximum_macro_energy_balance_relative_residual=float(max(relative_balance)),
                  peak_flux_relative_to_control_range=[float((peaks[:,1:]/peaks[:,0,None]).min()),float((peaks[:,1:]/peaks[:,0,None]).max())],
                  dissipated_energy_relative_to_control_range=[float((energies[:,1:]/energies[:,0,None]).min()),float((energies[:,1:]/energies[:,0,None]).max())],
                  individual_clock_correlation=float(np.corrcoef(reconn.ravel(),signed.ravel())[0,1]),
                  weak_reference='D^-2 reference normalized at the predefined 100 Mpc source distance',
                  cases=cases)
    write_json(DATA/'B1_distance_summary.json',result)
    np.savez_compressed(DATA/'B1_distance_units.npz',distance_Mpc=DISTANCES,
                        B1_signed_advance_s=signed, B1_phase_pair_mean_s=nonlinear,
                        reconnection_signed_advance_s=reconn,statistical_reference_phase_pair_mean_s=linear,
                        correction_s=correction,mean_B1_advance_s=means,standard_error_s=error,
                        estimator_covariance_s2=covariance)
    return result, signed, reconn, means, error


def timing_transfer(signed, reconn):
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.subplots_adjust(left=.155, right=.98, bottom=.19, top=.97)
    advance_r = reconn / 60
    advance_b1 = signed / 60
    low = min(float(advance_r.min()), float(advance_b1.min()))
    high = max(float(advance_r.max()), float(advance_b1.max()))
    pad = .07 * (high - low)
    limits = (low - pad, high + pad)
    near_zero = ax.inset_axes([.105, .57, .34, .37], facecolor='white')
    for target, bounds, size in [(ax, limits, 28), (near_zero, (-2, 2), 18)]:
        target.plot(bounds, bounds, lw=1.1, color='#53636E', ls=(0, (4, 3)), zorder=1)
        for j, (distance, color) in enumerate(zip(DISTANCES, COLORS)):
            target.scatter(advance_r[:, j, :].ravel(), advance_b1[:, j, :].ravel(),
                           marker='o', s=size, facecolors='none', edgecolors=color, lw=.95,
                           label=f'{distance:g} Mpc', zorder=3)
        target.set(xlim=bounds, ylim=bounds)
    near_zero.set_xticks([-2, 0, 2])
    near_zero.set_yticks([-2, 0, 2])
    near_zero.tick_params(length=2, labelsize=9, pad=1.5)
    for spine in near_zero.spines.values():
        spine.set_color('#7B868C')
        spine.set_linewidth(.75)
    ax.set_xlabel('Reconnection advance (min)')
    ax.set_ylabel('B1 threshold advance (min)')
    ax.legend(frameon=False, loc='lower right', fontsize=10.5, labelspacing=.24,
              handlelength=.95, handletextpad=.5, borderaxespad=.35)
    clean(ax)
    save(fig, 'FigureA_reconnection_to_B1_flare.png')


def flare_lightcurves():
    curves=np.load(DATA/'sample_00_lightcurves.npz')
    case=json.loads((DATA/'sample_00_complete.json').read_text())
    time=(curves['time_s']-case['B1_times_after_match_s'][0])/60
    fig,ax=plt.subplots(figsize=(7,4))
    fig.subplots_adjust(left=.145,right=.98,bottom=.18,top=.98)
    for branch,color,label,style in [
            (0,'#243746','Control','-'),
            (3,'#B66D3E',r'100 Mpc, $\phi$','-'),
            (4,'#B66D3E',r'100 Mpc, $\phi+\pi$','--')]:
        ax.plot(time,curves['flux_W_m2'][branch]/1e-7,
                color=color,lw=2.,ls=style,label=label)
    ax.axhline(1.,color='#52636A',lw=1.,ls=':')
    start=min(case['B1_times_after_match_s'][j] for j in [0,3,4])
    end=max(case['branch_statistics'][j]['peak_time_s'] for j in [0,3,4])
    ax.set_xlim((start-case['B1_times_after_match_s'][0])/60-2,
                (end-case['B1_times_after_match_s'][0])/60+4)
    ax.set_ylim(0,1.85)
    ax.set_xlabel('Time relative to control B1 (min)')
    ax.set_ylabel(r'$\overline{F}_X/(10^{-7}\,\mathrm{W\,m^{-2}})$')
    ax.legend(frameon=False,fontsize=10.5,loc='upper center',ncol=3,
              handlelength=1.8,columnspacing=1.2,handletextpad=.6)
    clean(ax)
    save(fig,'FigureD_B1_phase_lightcurves.png')


def distance_law(means,error):
    fig,ax=plt.subplots(figsize=(7,4))
    fig.subplots_adjust(left=.145,right=.98,bottom=.18,top=.98)
    ax.errorbar(DISTANCES,means,yerr=error,fmt='o-',lw=1.9,color='#75529B',ms=6.,capsize=3.,
                label='Nonlinear MHD + B1 flare model')
    if means[1]>0:
        x=np.geomspace(50,900,101)
        ax.plot(x,means[1]*(100/x)**2,color='#263C4D',lw=1.3,ls=(0,(4,3)),
                label=r'$D_L^{-2}$ reference (100 Mpc)')
    if np.all(means-error>0):
        ax.set_yscale('log')
        ax.set_ylim(np.min(means-error)*.63,np.max(means+error)*1.4)
    else:
        ax.axhline(0,color='#53636E',lw=.7)
    ax.set_xscale('log');ax.set_xlim(43,930)
    ax.set_xticks(DISTANCES,labels=[f'{d:g}' for d in DISTANCES])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r'Luminosity distance, $D_L$ (Mpc)')
    ax.set_ylabel('Mean B1 flare advance (s)')
    ax.legend(frameon=False,loc='upper right',fontsize=10.5)
    clean(ax)
    save(fig,'FigureB_nonlinear_B1_distance_law.png')


def probability_bounds():
    data = np.load(DATA / 'B1_probability_bounds.npz')
    x = data['acceleration_ASD'][1:]
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.subplots_adjust(left=.17, right=.94, bottom=.21, top=.97)
    colors = ['#818F83', '#245781', '#8EA6B5', '#A39AB0', '#ABB6AB']
    for distance, tv, color in zip(data['distance_Mpc'], data['phase_mixture_tv'], colors):
        reference = distance == 100
        ax.loglog(x, 100 * tv[1:], lw=2.6 if reference else 1.35, color=color,
                  label=f'{distance:g} Mpc', zorder=3 if reference else 2)
    summary = json.loads((DATA / 'B1_probability_bounds_summary.json').read_text())
    one_point = next(row for row in summary['necessary_conditions_at_100_Mpc']
                     if np.isclose(row['target_probability_change'], .01))
    limit = one_point['maximum_acceleration_ASD']
    ax.axhline(1., color='#53636E', lw=.9, ls=(0, (3, 3)), zorder=0)
    ax.vlines(limit, 1e-5, 1., color=colors[1], lw=.85, linestyles=':', zorder=1)
    ax.scatter(limit, 1., s=45, color=colors[1], edgecolor='white', lw=1., zorder=5)
    ax.text(1.18e-13, 1.21, '1 percentage point', color='#354A59', fontsize=10.5)
    ax.annotate(r'$3.63\times10^{-11}$', (limit, 1.), xytext=(11, 13),
                textcoords='offset points', color=colors[1], fontsize=11,
                arrowprops={'arrowstyle': '-', 'lw': .7, 'color': colors[1]})
    ax.set(xlim=(1e-13, 1e-9), ylim=(1e-5, 100.))
    ax.set_xlabel(r'Mechanical acceleration ASD ($\mathrm{m\,s^{-2}\,Hz^{-1/2}}$)', fontsize=14)
    ax.set_ylabel(r'Bound on $|\Delta P_{B1}|$ (%)')
    ax.legend(frameon=False, loc='lower left', ncol=2, fontsize=10.5, handlelength=1.7,
              labelspacing=.4, columnspacing=.7)
    clean(ax)
    save(fig, 'FigureC_B1_probability_background_bound.png')


def main():
    probability_bounds()
    if not (DATA/'completion.json').exists() or not (DATA/'xray_reference_completion_n20000.json').exists():
        print('B1 probability-bound figure saved; full MHD histories or B1 statistical references still running',flush=True)
        return
    result,signed,reconn,means,error=summarize()
    timing_transfer(signed,reconn)
    distance_law(means,error)
    flare_lightcurves()
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2),flush=True)


if __name__=='__main__':
    main()
