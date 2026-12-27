"""Publication figures and reference scales for the observational extension."""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.constants import G, c, epsilon_0, e, m_e, parsec
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/observability_20261017'
FIG = ROOT / 'figures/observability_20261017'
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':16,'xtick.labelsize':14,'ytick.labelsize':14,'legend.fontsize':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.1,'savefig.facecolor':'white'})
def canvas():
    fig,ax=plt.subplots(figsize=(7,4))
    ax.tick_params(direction='out',top=False,right=False)
    return fig,ax
def save(fig,name):
    fig.tight_layout(pad=.7)
    fig.savefig(FIG/name,dpi=320,facecolor='white')
    plt.close(fig)
def main():
    rows=list(csv.DictReader((OUT/'physical_noise_loading_summary.csv').open()))
    variance=json.loads((OUT/'physical_noise_loading_population_variance.json').read_text())['rows']
    fig,ax=canvas()
    for tau,color in zip([300,1800,10000],['#176B95','#B96336','#764893']):
        sel=[r for r in rows if float(r['tau_s'])==tau and abs(float(r['source_flux_scale'])-.0403589)<1e-8 and int(r['control_censored'])==0]
        sigma=next(r['linear_population_timing_SD_s'] for r in variance if r['tau_s']==tau)
        fractions=np.geomspace(.01,1,150)
        ax.loglog(fractions,sigma*fractions/.1,'--',color=color,lw=1.7,label=rf'$\tau_q={tau:g}\,\mathrm{{s}}$')
        ax.loglog([float(r['loading_fraction']) for r in sel],[float(r['control_B1_sd_complete_s']) for r in sel],'o',color=color,ms=5)
    ax.axhline(60,color='#303030',lw=1.7,ls='--',label='60-s flux benchmark')
    ax.axhline(1304.9853765,color='#9C3458',lw=1.6,ls=':',label='Reference advance: 21.75 min')
    ax.set(xlabel=r'Loading fluctuations $\sigma_q/\dot\Phi_b$',ylabel=r'B1 timing scatter $\sigma_T$ (s)',xlim=(.007,1.4),ylim=(1.5,2300))
    ax.plot([],[],'o',color='black',ms=5,label='Full B1 dynamics')
    ax.legend(loc='lower right',frameon=False,fontsize=10)
    save(fig,'FigureS08_loading_timing.png')
    rows=list(csv.DictReader((OUT/'physical_noise_mechanical_bounds.csv').open()))
    fig,ax=canvas()
    for tau,color,style in zip([0,300,1800,10000],['#222222','#258D9D','#458963','#9A9D32'],['--','-',':','-']):
        sel=[r for r in rows if float(r['correlation_time_s'])==tau and float(r['low_frequency_acceleration_ASD'])>0]
        xkey='low_frequency_acceleration_ASD'
        ykey='final_B1_probability_change_upper_bound'
        ax.loglog([float(r[xkey]) for r in sel],[100*float(r[ykey]) for r in sel],color=color,ls=style,lw=2,label='White' if tau==0 else rf'$\tau_a={tau:g}\,\mathrm{{s}}$')
    ax.axhline(1,color='#A65D45',ls='--',lw=1.2)
    ax.set(xlabel=r'Low-frequency acceleration ASD $\mathcal{A}_0$'+'\n'+r'$(\mathrm{m\,s^{-2}\,Hz^{-1/2}})$',ylabel='B1 probability bound (%)',xlim=(1e-13,2e-10),ylim=(.02,100))
    ax.legend(frameon=False,loc='lower left',ncol=2)
    save(fig,'FigureS09_colored_background.png')
    samples=list(csv.DictReader((OUT/'goes_timing_samples.csv').open()))
    fig,ax=canvas()
    for year,low,color,label in [(2020,True,'#2367AA','2020, low background'),(2020,False,'#A7598E','2020, all valid blocks'),(2024,False,'#C57629','2024, all valid blocks')]:
        rr=[r for r in samples if int(r['year'])==year and (not low or float(r['background_max_W_m2'])<1e-7)]
        a=np.array([float(r['baseline_subtracted_B1_increment_control_onset_s']) for r in rr])
        b=np.array([float(r['baseline_subtracted_B1_increment_GW_onset_s']) for r in rr])
        difference=a[:,None]-b[None,:]
        np.fill_diagonal(difference,np.nan)
        values=np.sort(difference[np.isfinite(difference)])/60
        # Plot empirical quantiles of every finite off-diagonal combination.
        probs=np.linspace(0,1,min(values.size,4000))
        ax.plot(np.quantile(values,probs),probs,color=color,lw=2,label=label)
    ax.axvline(1304.98530151458/60,color='#222222',lw=1.2,ls='--',label='Input advance: 21.75 min')
    ax.axvline(0,color='#555555',lw=.8,ls=':')
    ax.set_xscale('symlog',linthresh=30,linscale=1)
    ax.set(xlabel=r'Recovered advance $\Delta T_{\rm rec}$ (min)',ylabel='Cumulative fraction',xlim=(-360,360),ylim=(0,1))
    ax.set_xticks([-300,-100,-30,0,30,100,300])
    ax.set_xticklabels(['$-300$','$-100$','$-30$','$0$','$30$','$100$','$300$'])
    ax.legend(frameon=False,loc='upper left',fontsize=10.5)
    save(fig,'FigureS10_GOES_timing.png')
    mass=1e9*1.988409870698051e30
    distance=100e6*parsec
    tg=G*mass/c**3
    af=.686;mf=.952
    report={'detector_frame_total_mass_Msun':1e9,'luminosity_distance_Mpc':100,'GM_over_c3_s':tg,'strain_scale_GM_c2D':G*mass/(c*c*distance),'reference_peak_strain':1.19e-13,'reference_peak_dimensionless_factor':1.19e-13/(G*mass/(c*c*distance)),'nonspinning_GW_ISCO_Hz':1/(6**1.5*np.pi*tg),'qnm_220_Hz_Berti_fit':(1.5251-1.1568*(1-af)**.1292)/(2*np.pi*mf*tg),'qnm_remnant_mass_fraction':mf,'qnm_remnant_spin':af,'electron_density_m3':1.1957e15,'electron_plasma_frequency_Hz':np.sqrt(1.1957e15*e*e/(epsilon_0*m_e))/(2*np.pi),'interpretation':'The QNM frequency is a reference Berti-fit estimate. Peak strain remains the existing full IMRPhenomT waveform result. 100 Mpc is a reference, not a measured merger or a typical population distance.'}
    (OUT/'source_context.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
