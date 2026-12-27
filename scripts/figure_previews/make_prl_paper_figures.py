"""Single-column paper figures from archived results and the onset replay.

No ensemble or
activity-region parameter calculations are repeated by this script.
"""
from pathlib import Path
import argparse
import json
import shutil

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.ndimage import maximum_filter
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'figures/prl_revision_20261001'
DATA = ROOT / 'results/prl_revision_20261001'
PREVIEW = ROOT / 'results/prl_preview_20261001'
BLUE, ORANGE, INK, GREEN = '#24699A', '#B65638', '#283745', '#268878'
PHASE = .3055870564711318
TF = 1e4
ARRIVAL = 35709.80936881987


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'stix',
                         'font.size': 8, 'axes.labelsize': 9, 'axes.linewidth': .75,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'legend.fontsize': 7.5, 'xtick.direction': 'out', 'ytick.direction': 'out',
                         'xtick.major.size': 3, 'ytick.major.size': 3,
                         'xtick.major.width': .75, 'ytick.major.width': .75,
                         'savefig.dpi': 320, 'savefig.facecolor': 'white'})


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(top=False, right=False)


def finish(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    labels = list(fig.texts)
    for ax in fig.axes:
        labels.extend(ax.texts)
        labels.extend([ax.title, ax.xaxis.label, ax.yaxis.label,
                       ax.xaxis.offsetText, ax.yaxis.offsetText])
        for axis, limits in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            lo, hi = sorted(limits)
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if lo <= tick.get_loc() <= hi:
                    labels.extend([tick.label1, tick.label2])
        if ax.get_legend() is not None:
            labels.extend(ax.get_legend().get_texts())
    for legend in fig.legends:
        labels.extend(legend.get_texts())
    overflow = []
    for label in labels:
        if not label.get_visible() or not label.get_text():
            continue
        box = label.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > width+1 or box.y1 > height+1:
            overflow.append(label.get_text())
    if overflow:
        raise RuntimeError(f'Labels outside the figure: {name}: {overflow}')
    fig.savefig(OUT/name, dpi=320, facecolor='white')
    plt.close(fig)
    print(json.dumps({'saved': name, 'text_overflow': []}), flush=True)


def response_window():
    z = np.load(PREVIEW/'figure01_response_window.npz')
    previous = read_json(PREVIEW/'provenance.json')['figure1']
    assert abs(previous['phase_rad']-PHASE) < 1e-12
    # A pi shift reverses the entire first-order response exactly.
    values = -z['first_order_advance_s']/60.
    masses, offsets = z['masses_Msun'], z['peak_offset_over_Tf']
    limit = np.max(abs(values))
    fig, ax = plt.subplots(figsize=(3.4, 2.65))
    fig.subplots_adjust(left=.17, right=.765, bottom=.205, top=.98)
    im = ax.pcolormesh(masses, offsets, values, shading='gouraud', cmap='RdBu_r',
                       norm=TwoSlopeNorm(vmin=-limit, vcenter=0., vmax=limit), rasterized=True)
    for level in [-1.5, -1., -.5, .5, 1., 1.5]:
        if values.min() < level < values.max():
            ax.contour(masses, offsets, values, levels=[level], colors=INK, linewidths=.5, alpha=.8)
    # Omit zero-line fragments in near-zero regions with no visible response.
    zero_guide = np.ma.masked_where(maximum_filter(abs(values), size=5) < .07, values)
    ax.contour(masses, offsets, zero_guide, levels=[0.], colors=INK,
               linewidths=.65, linestyles='--', alpha=.78)
    reference = (1e9, -ARRIVAL/TF)
    ax.scatter(*reference, s=22, facecolors='white', edgecolors=INK, linewidths=.95, zorder=8)
    ax.annotate('Reference', reference, xytext=(11, -3), textcoords='offset points',
                va='center', fontsize=7.4, color=INK, zorder=9,
                arrowprops={'arrowstyle': '-', 'lw': .6, 'color': INK})
    ax.set_xscale('log')
    ax.set_xlim(masses[0], masses[-1])
    ax.set_ylim(-8, 8)
    ax.set_yticks([-8, -4, 0, 4, 8])
    ax.set_xlabel(r'$M_z$ ($M_\odot$)', labelpad=3)
    ax.set_ylabel(r'$t_{\rm peak}/T_f$', labelpad=3)
    cax = fig.add_axes([.795, .205, .022, .775])
    cb = fig.colorbar(im, cax=cax, ticks=[-1.5, -1., -.5, 0., .5, 1., 1.5])
    cb.set_label(r'$\langle\Delta t_r\rangle_Z^{(1)}$ (min)', fontsize=9, labelpad=4)
    cb.ax.tick_params(labelsize=7.5, length=2.5, pad=2)
    clean(ax)
    finish(fig, 'Figure01_response_window.png')
    np.savez_compressed(DATA/'response_window.npz', masses_Msun=masses,
                        peak_offset_over_Tf=offsets, first_order_advance_s=values*60)
    return {'source': str(PREVIEW/'figure01_response_window.npz'), 'phase_rad': PHASE+np.pi,
            'reference_first_order_s': -previous['reference_first_order_s'],
            'distance_Mpc': 100., 'formation_time_s': TF,
            'phase_relation': 'pi-shifted original phase, same projection as the epsilon=-1 positive case',
            'scope': 'Signed first-order linear-space ensemble response; not finite-amplitude nonlinear means'}


def magnetic_structure():
    onset = read_json(DATA/'onset_snapshots.json')['events']['GW']
    z = np.load(DATA/onset['state_file'])
    q, x = z['q'], z['x']
    case = read_json(ROOT/'results/nonlinear_interior_reversed/sample_00.json')
    a, H = 1e4, 1e8
    delta = case['metadata']['reference_inner_width_m']
    centers = [onset['features'][b]['O_point_y_over_H'] for b in ['control', 'GW']]
    ymin, ymax = max(-1., min(centers)-.10), min(1., max(centers)+.10)
    yH = np.linspace(ymin, ymax, 1001)
    j = np.arange(q.shape[1])
    k = j*np.pi*a/(2*H)
    basis = np.cos(np.pi*(yH[:, None]+1)/2*j)
    full_y = np.linspace(-1, 1, 8193)
    full_basis = np.cos(np.pi*(full_y[:, None]+1)/2*j)
    mask = abs(x[1:-1]*a) <= 2.5*delta
    xc = x[1:-1][mask]
    hm, hp = x[1:-1]-x[:-2], x[2:]-x[1:-1]
    maps, fluxes, stationary = [], [], []
    for branch in range(2):
        psi = q[branch, :, 0, :]
        dxx = 2*psi[:, :-2]/(hm*(hm+hp))-2*psi[:, 1:-1]/(hm*hp)+2*psi[:, 2:]/(hp*(hm+hp))
        current = basis@(-dxx[:, mask]+k[:, None]**2*psi[:, 1:-1][:, mask])
        flux = basis@psi[:, 1:-1][:, mask]+(-np.logaddexp(xc, -xc)+np.log(2.))[None, :]
        central = full_basis@psi[:, np.argmin(abs(x))]
        peaks, _ = find_peaks(central)
        lows, _ = find_peaks(-central)
        if central[0] < central[1]:
            lows = np.r_[0, lows]
        if central[-1] < central[-2]:
            lows = np.r_[lows, len(central)-1]
        O = int(peaks[np.argmin(abs(full_y[peaks]-centers[branch]))])
        left, right = lows[lows<O], lows[lows>O]
        if not len(left) or not len(right):
            raise RuntimeError('Controlling island lacks its physical neighboring X points')
        X = max([int(left[-1]), int(right[0])], key=lambda index: central[index])
        maps.append(current)
        fluxes.append((flux-central[X])/(.5*(delta/a)**2))
        stationary.append((float(full_y[O]), float(full_y[X])))
    maximum = max(float(np.max(abs(m))) for m in maps)
    limit = max(.05, np.ceil(maximum/.05)*.05)
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 4.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.18, right=.76, bottom=.14, top=.905, hspace=.22)
    for index, (ax, current, flux, label) in enumerate(zip(axes, maps, fluxes, ['(a) No GW', r'(b) GW, $\sigma=-1$'])):
        im = ax.pcolormesh(yH*H/1e6, xc*a/delta, current.T, shading='auto', cmap='PuOr_r',
                           vmin=-limit, vmax=limit, rasterized=True)
        ax.contour(yH*H/1e6, xc*a/delta, flux.T, levels=[-4, -2, -1, -.4, .4, .8, 1.2],
                   colors=INK, linewidths=.5, alpha=.8)
        ax.contour(yH*H/1e6, xc*a/delta, flux.T, levels=[0.], colors='black', linewidths=.95)
        O, X = stationary[index]
        ax.scatter(O*H/1e6, 0, marker='o', s=15, facecolor='white', edgecolor=INK, linewidths=.8, zorder=8)
        ax.scatter(X*H/1e6, 0, marker='x', s=17, color=INK, linewidths=.9, zorder=8, clip_on=False)
        ax.text(.015, 1.025, label, transform=ax.transAxes, ha='left', va='bottom', fontsize=9, color=INK)
        ax.set_xlim(ymin*H/1e6, ymax*H/1e6+.25)
        ax.set_ylim(-2.5, 2.5)
        clean(ax)
    axes[1].set_xlabel('Along sheet $y$ (Mm)', labelpad=3)
    fig.text(.027, .5225, r'Across sheet $x/\delta_{10}$', rotation=90, ha='center', va='center', fontsize=9)
    cax = fig.add_axes([.795, .14, .022, .765])
    cb = fig.colorbar(im, cax=cax)
    ticks = np.linspace(-limit, limit, 5)
    cb.set_ticks(ticks, labels=[f'{tick:.2f}' for tick in ticks])
    cb.set_label(r'$\delta J_z/J_{0z}(0)$', fontsize=9, labelpad=4)
    cb.ax.tick_params(labelsize=7.5, length=2.5, pad=2)
    fig.legend(handles=[Line2D([0], [0], color='black', lw=.95, label='Separatrix'),
                        Line2D([0], [0], marker='o', color='none', markeredgecolor=INK, markerfacecolor='white', markersize=3.5, label='O point'),
                        Line2D([0], [0], marker='x', color=INK, lw=0, markersize=3.8, label='X point')],
               loc='upper center', bbox_to_anchor=(.49, .995), frameon=False, ncol=3,
               fontsize=7, handlelength=1.4, handletextpad=.45, columnspacing=.85, borderaxespad=.15)
    finish(fig, 'Figure02_magnetic_structure.png')
    return {'source': onset['state_file'], 'time_after_matching_s': float(z['time_s']),
            'widths': {b:onset['features'][b]['flux_halfwidth_over_delta10'] for b in ['control', 'GW']},
            'O_and_controlling_X_y_over_H': stationary, 'maximum_current_perturbation': maximum,
            'scope': 'Actual paired fields at the GW first crossing; both states use the same physical time',
            'colormap': 'PuOr_r, negative purple and positive orange, symmetric about zero'}


def reconnection_clock():
    source = read_json(ROOT/'results/nonlinear_interior_reversed/sample_00.json')
    onset = read_json(DATA/'onset_snapshots.json')
    tg, tc = [onset['events'][b]['time_s']/3600 for b in ['GW', 'control']]
    fig, ax = plt.subplots(figsize=(3.4, 2.45))
    fig.subplots_adjust(left=.18, right=.98, bottom=.23, top=.98)
    ax.axvspan(tg, tc, color=BLUE, alpha=.08, zorder=0)
    ax.axhline(1, color=INK, lw=.6, ls=(0, (3, 2)))
    for branch, color, dash, label in [('control', BLUE, '--', 'No GW'), ('GW', ORANGE, '-', r'GW, $\sigma=-1$')]:
        t = np.array([row['time_s'] for row in source['rows']])/3600
        w = np.array([row[branch]['flux_halfwidth_over_delta10'] for row in source['rows']])
        ax.plot(t, w, color=color, ls=dash, lw=1.2, label=label)
        crossing = onset['events'][branch]['time_s']/3600
        ax.scatter(crossing, 1, s=18, facecolors='white', edgecolors=color, linewidths=.9, zorder=8)
    cw = onset['events']['GW']['features']['control']['flux_halfwidth_over_delta10']
    ax.scatter(tg, cw, s=12, color=BLUE, zorder=7)
    ax.annotate('', xy=(tc, 1.15), xytext=(tg, 1.15), arrowprops={'arrowstyle':'<->', 'color':INK, 'lw':.85})
    ax.text((tg+tc)/2, 1.163, f'{onset["advance_s"]/60:.2f} min', ha='center', va='bottom', fontsize=8, color=INK)
    ax.set_xlim(2.2, 3.35)
    ax.set_ylim(.75, 1.25)
    ax.set_yticks([.8, 1., 1.2])
    ax.set_xlabel(r'$t-t_i$ (h)', labelpad=3)
    ax.set_ylabel(r'$w_{\rm flux}/\delta_{10}$', labelpad=3)
    ax.legend(frameon=False, loc='upper left', handlelength=1.8)
    clean(ax)
    finish(fig, 'Figure03_reconnection_clock.png')
    return {'source': 'nonlinear_interior_reversed/sample_00.json', 'refined_crossings': onset['events'],
            'advance_s': onset['advance_s'], 'control_width_at_GW_crossing': cw,
            'branch_colors': {'control': BLUE, 'GW': ORANGE}}


def phase_statistics():
    z = np.load(PREVIEW/'figure03_phase_bins.npz')
    ps = read_json(ROOT/'results/interior_phase_average.json')['phase_averaged_advance_s']
    fig, ax = plt.subplots(figsize=(3.4, 2.65))
    fig.subplots_adjust(left=.17, right=.955, bottom=.21, top=.79)
    ax.plot(z['theoretical_phase_rad']/np.pi, z['first_order_advance_min'], ls=(0,(4,2)), color=INK, lw=1.05, label='First order')
    ax.errorbar(z['phase_centers_rad']/np.pi, z['linear_mean_min'], yerr=z['standard_error_min'],
                color=BLUE, lw=1.05, marker='o', ms=2.4, capsize=1.5, label='Linear mean')
    ax.axhline(ps['mean']/60, color=GREEN, lw=1.05, ls=(0,(2,2)), label='Phase average')
    nonlinear = [read_json(ROOT/'results/nonlinear_interior_analysis.json'),
                 read_json(ROOT/'results/nonlinear_interior_reversed_analysis.json')]
    for index, cohort in enumerate(nonlinear):
        est = cohort['estimator']
        ax.errorbar((PHASE+index*np.pi)%(2*np.pi)/np.pi, est['estimated_nonlinear_mean_advance_s']/60,
                    yerr=est['sampling_standard_error_s']/60, marker='D', ms=4.5, color=ORANGE,
                    markeredgecolor='white', markeredgewidth=.6, capsize=3, lw=1.05, zorder=8,
                    label='MHD mean' if index == 0 else None)
    ax.axhline(0, color=INK, lw=.5, alpha=.6)
    ax.set_xlim(0,2)
    ax.set_ylim(-2.5,4.5)
    ax.set_xticks([0,.5,1,1.5,2])
    ax.set_yticks([-2,0,2,4])
    ax.set_xlabel(r'$\varphi/\pi$', labelpad=3)
    ax.set_ylabel(r'$\langle\Delta t\rangle$ (min)', labelpad=3)
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5,1.035), ncol=2,
              handlelength=1.8, columnspacing=1.1, labelspacing=.25, borderaxespad=0)
    clean(ax)
    finish(fig, 'Figure04_phase_statistics.png')
    return {'source': str(PREVIEW/'figure03_phase_bins.npz'), 'linear_phase_average_s': ps,
            'MHD': [cohort['estimator'] for cohort in nonlinear],
            'scope': 'Continuous phase curve is linear; MHD is computed at only two fixed phases',
            'full_distribution': 'FigureS01_phase_distribution.png'}


def flare_clock():
    z = np.load(ROOT/'results/coupled_flare_positive_case/lightcurves.npz')
    summary = read_json(ROOT/'results/coupled_flare_positive_case/summary.json')
    t = z['time_s']/3600
    fig, ax = plt.subplots(figsize=(3.4,2.45))
    fig.subplots_adjust(left=.18, right=.98, bottom=.23, top=.98)
    for branch, color, dash, label in [('control',BLUE,'--','No GW'), ('GW',ORANGE,'-',r'GW, $\sigma=-1$')]:
        ax.plot(t, z[f'flux_{branch}_W_m2']/1e-7, color=color, ls=dash, lw=1.2, label=label)
        ax.scatter(summary[branch]['times']['B_class_s']/3600, 1, s=18, facecolors='white', edgecolors=color, linewidths=.9, zorder=8)
    tg, tc = [summary[b]['times']['B_class_s']/3600 for b in ['GW', 'control']]
    ax.axhline(1, color=INK, lw=.6, ls=(0,(3,2)))
    ax.annotate('', xy=(tc,1.62), xytext=(tg,1.62), arrowprops={'arrowstyle':'<->','color':INK,'lw':.85})
    ax.text((tg+tc)/2,1.655,f'{summary["B_class_advance_s"]/60:.2f} min',ha='center',va='bottom',fontsize=8,color=INK)
    ax.set_xlim(3.5,t[-1])
    ax.set_ylim(0,1.85)
    ax.set_yticks([0,.5,1,1.5])
    ax.set_xlabel('Time since initial state (h)',labelpad=3)
    ax.set_ylabel(r'$\overline{F}_X$ ($10^{-7}$ W m$^{-2}$)',labelpad=3)
    ax.legend(frameon=False,loc='upper left',handlelength=1.8)
    clean(ax)
    finish(fig,'Figure05_flare_clock.png')
    return {'source':'coupled_flare_positive_case/lightcurves.npz',
            'B1_advance_s':summary['B_class_advance_s'],
            'scope':'Trailing 60-s mean of an assumed soft-X-ray proxy, not an observed GOES flare',
            'branch_colors':{'control':BLUE,'GW':ORANGE}}


def clock_energy():
    family = read_json(PREVIEW/'figure04_clock_energy.json')['points']
    selected = [point for point in family if point['accepted']]
    assert len(selected)==19
    fig,ax=plt.subplots(figsize=(3.4,2.8))
    fig.subplots_adjust(left=.17,right=.765,bottom=.20,top=.98)
    norm=plt.Normalize(1.8,3.)
    for scale,marker in [(7e4,'o'),(1e5,'s'),(1.5e5,'^')]:
        rows=sorted([point for point in selected if point['flux_scale_Wb']==scale],key=lambda p:p['deficit_Wb'])
        xx=[p['B_advance_min'] for p in rows]
        yy=[p['relative_dissipation_change_percent']*100 for p in rows]
        ax.plot(xx,yy,color='#9BA9B3',lw=.7,zorder=1)
        im=ax.scatter(xx,yy,c=[p['deficit_Wb']/1e3 for p in rows],cmap='viridis',norm=norm,
                      marker=marker,s=23,edgecolors='white',linewidths=.45,zorder=3,
                      label=rf'$\Phi_c={scale/1e5:g}\times10^5$ Wb')
    reference=next(p for p in selected if p['deficit_Wb']==3000 and p['flux_scale_Wb']==1e5)
    ax.scatter(reference['B_advance_min'],reference['relative_dissipation_change_percent']*100,
               s=57,facecolors='none',edgecolors=INK,linewidths=.85,zorder=6)
    ax.axhline(0,color=INK,lw=.55,alpha=.65)
    ax.set_xlim(19.65,21.9)
    ax.set_ylim(-.12,4.8)
    ax.set_xticks([20,21])
    ax.set_yticks([0,1,2,3,4])
    ax.set_xlabel(r'$\Delta t_X$ (min)',labelpad=3)
    ax.set_ylabel(r'$\Delta E_{\rm diss}/E_0$ ($10^{-4}$)',labelpad=3)
    ax.legend(frameon=False,loc='upper left',fontsize=7.5,handletextpad=.25,labelspacing=.25)
    cax=fig.add_axes([.795,.20,.022,.78])
    cb=fig.colorbar(im,cax=cax,ticks=[1.8,2.2,2.6,3.])
    cb.set_label(r'$\Phi_d$ ($10^3$ Wb)',fontsize=9,labelpad=4)
    cb.ax.tick_params(labelsize=7.5,length=2.5,pad=2)
    clean(ax)
    finish(fig,'Figure06_clock_energy.png')
    return {'source':str(PREVIEW/'figure04_clock_energy.json'),'pairs':len(selected),
            'reference':reference,'ordinate':'Fractional energy difference in units of 1e-4',
            'scope':'19 reduced activity-region pairs share one measured MHD flux-history pair; not 19 independent MHD tests'}


def phase_distribution():
    shutil.copyfile(ROOT/'figures/prl_preview_20261001/Figure03_phase_statistics.png',OUT/'FigureS01_phase_distribution.png')
    return read_json(PREVIEW/'provenance.json')['figure3']


def population():
    shutil.copyfile(ROOT/'figures/optimistic_smbhb_one_minute.png',OUT/'FigureS02_population.png')
    return {'source':'figures/optimistic_smbhb_one_minute.png','scope':'Conditional favorable opportunity rate, not the actual solar flare rate'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--figures',default='1,2,3,4,5,6,7,8')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    DATA.mkdir(parents=True,exist_ok=True)
    style()
    path=DATA/'paper_figure_provenance.json'
    provenance=read_json(path) if path.exists() else {}
    functions={1:response_window,2:magnetic_structure,3:reconnection_clock,4:phase_statistics,
               5:flare_clock,6:clock_energy,7:phase_distribution,8:population}
    for index in map(int,args.figures.split(',')):
        provenance[f'figure{index}']=functions[index]()
        path.write_text(json.dumps(provenance,indent=2),encoding='utf-8')
        print(json.dumps({'completed_figure':index}),flush=True)


if __name__=='__main__':
    main()
