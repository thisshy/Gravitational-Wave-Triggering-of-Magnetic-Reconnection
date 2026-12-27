"""Individual manuscript plots from the single-channel calculations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'results/active_region_validation'
OUT = ROOT/'figures/channel_limits'
BLUE, ORANGE, TEAL, INK = '#154B86', '#BD4B10', '#00766F', '#193245'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'stixsans',
                     'font.size': 14, 'axes.labelsize': 16, 'axes.labelcolor': INK,
                     'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.edgecolor': INK, 'axes.linewidth': 1.05, 'axes.axisbelow': True,
                     'legend.frameon': False, 'legend.fontsize': 12, 'axes.spines.top': False,
                     'axes.spines.right': False, 'xtick.major.size': 5, 'ytick.major.size': 5,
                     'lines.solid_capstyle': 'round', 'savefig.dpi': 340})


def panel():
    fig, ax = plt.subplots(figsize=(7.15, 4.45), layout='constrained')
    ax.grid(axis='y', color='#DFE7ED', linewidth=.85)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT/(name+'.png'), facecolor='white', pad_inches=.04)
    plt.close(fig)


def limits():
    info = json.loads((DATA/'input_limit.json').read_text())
    g = np.load(DATA/'angle_scan.npz')
    fig, ax = panel()
    ax.axvspan(-24, 24, color='#F2F6FA', zorder=-3)
    for name, label, color, marker in [('ref', 'Fixed', BLUE, 'o'), ('sky', 'Sky', ORANGE, 's'),
                                       ('all', 'Sky + inclination', TEAL, '^')]:
        a = info['cases'][0]['input_1pp'] if name == 'ref' else g[name+'_input']
        ax.axhline(a*1.e11, ls=(0, (5, 3)), color=color, lw=1.9)
        ax.text(47, a*1.e11+.065, f'{a*1.e11:.2f}', ha='right', va='bottom', color=color,
                fontsize=12.5, fontweight='medium')
        ax.plot(g['hours'], g[name]*1.e11, color=color, lw=2.8, marker=marker, markevery=12,
                markersize=6, markerfacecolor='white', markeredgewidth=1.6, label=label)
    ax.scatter([info['reference_s']/3600], [info['cases'][0]['seed_1pp']*1.e11],
               s=78, facecolor=BLUE, edgecolor='white', linewidth=1.3, zorder=6)
    ax.set(xlim=(-48, 48), xticks=np.arange(-48, 49, 12), ylim=(0, 7.3), yticks=[0, 2, 4, 6],
           xlabel=r'Peak time relative to marginality (h)',
           ylabel=r'$\mathcal{A}_{1\%}$  ($10^{-11}$ m s$^{-2}$ Hz$^{-1/2}$)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.), ncol=3, handlelength=2.,
              handletextpad=.55, columnspacing=1.2, borderaxespad=.05)
    save(fig, 'arrival_limits')


def velocity():
    obs = json.loads((DATA/'observed_channel_24.json').read_text())['cases']
    fig, ax = panel()
    t = np.arange(24)-23.5
    for r, color, style in [(7, ORANGE, '--'), (14, TEAL, '-.'), (10, BLUE, '-')]:
        y = np.array(obs[f'36_{r}_1_0.8']['v'])
        ax.plot(t, y-y.mean(), color=color, ls=style, lw=2.7 if r == 10 else 1.8,
                label=f'{2*r+1} px', marker='o' if r == 10 else None, markersize=3.8)
    ax.axhline(0, color=INK, lw=.9)
    ax.set(xlim=(-24, 0), xticks=np.arange(-24, 1, 4),
           xlabel='Time from last magnetogram (h)',
           ylabel=r'$U_{\rm ph}-\langle U_{\rm ph}\rangle$  (m s$^{-1}$)')
    h, lab = ax.get_legend_handles_labels()
    ax.legend([h[0], h[2], h[1]], [lab[0], lab[2], lab[1]], loc='lower center',
              bbox_to_anchor=(.5, 1.), ncol=3, borderaxespad=.05)
    save(fig, 'tracking')


def fold():
    info = json.loads((DATA/'observed_channel_48.json').read_text())['fold']
    fig, ax = panel()
    for rad, color, marker in [('1.0', TEAL, '^'), ('1.5', ORANGE, 's'), ('2.0', BLUE, 'o')]:
        values = [a['gap_m'] if a is not None else np.nan for a in info[rad]['folds']]
        ax.plot(np.arange(-48, 1), values, color=color, marker=marker, lw=2.1,
                label=rad+' Mm', markersize=4.5, markerfacecolor='white', markeredgewidth=1.3)
    ax.set(xlim=(-49, 1), xticks=np.arange(-48, 1, 6),
           xlabel='Time from last magnetogram (h)',
           ylabel=r'Critical height separation (m)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.), ncol=3, borderaxespad=.05)
    save(fig, 'static_gap')


def timing():
    arr = np.load(DATA/'sky48/mechanical/propagation.npz')['table']
    x, _, y, dy = arr.T
    fig, ax = panel()
    x, y, dy = x/1000, y*100, dy*100
    ax.axhline(0., color=INK, lw=.9)
    ax.fill_between(x, y-dy, y+dy, color='#B3D5EC', alpha=.8, linewidth=0.)
    ax.plot(x, y, color=BLUE, lw=2.35)
    j = np.argmin(abs(x-23))
    ax.errorbar(x[j], y[j], yerr=dy[j], color=ORANGE, marker='o', markersize=7,
                lw=1.8, capsize=4, capthick=2)
    ax.set(xlim=(18, 28), xlabel=r'Deadline after matching (ks)',
           ylabel=r'$\Delta P_{\rm B1}$  (percentage points)')
    ax.xaxis.set_major_locator(MultipleLocator(2))
    save(fig, 'deadline')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    limits()
    if (DATA/'observed_channel_48.json').exists():
        fold()
    if (DATA/'observed_channel_24.json').exists():
        velocity()
    if (DATA/'sky48/mechanical/propagation.npz').exists():
        timing()
