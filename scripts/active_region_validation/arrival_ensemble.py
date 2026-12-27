"""Paired B1 experiments under a declared arrival and incidence distribution."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'universal_response'))
from common import ROOT, OUT, TF, inputs, existing_phases, noise_draws, write_json
from run_flare_distance import run_case, MATCH
from run_flare_xray_reference import reference_times
from run_flare_fold_reference import fold_clock
from flare_model import parameters

DEST = ROOT/'results/active_region_validation/sky48'
LARGE = 20000
SMALL = 32
ORIGINAL = OUT/'flare_distance'


def sample_geometry(n):
    # Separate streams ensure arbitrary batches reproduce the same draws.
    peak = np.random.default_rng(121501).uniform(-86400, 86400, n)
    mu = np.random.default_rng(121502).uniform(-1, 1, n)
    return peak, mu


def complex_shifts(peak):
    # Positive peak = peak after the growth-rate zero. Archive uses the opposite convention.
    with np.load(ROOT/'results/hot_smooth_formation_T10000.npz') as a:
        grid = a['birth_time_s']
        table = a['complex_rescaled_seed'][:64]
    if np.min(-peak) < grid[0] or np.max(-peak) > grid[-1]:
        raise ValueError('Out of tabulated time range')
    c = np.zeros((len(peak), 128), complex)
    c[:, 1::2] = np.column_stack([np.interp(-peak, grid, v) for v in table])
    return c


def full(i, pilot=False):
    peak, mu = sample_geometry(i+1)
    factor = 1-mu[-1]**2
    vector = factor*complex_shifts(peak[-1:])[0]
    configuration = dict(peak_relative_formation_s=peak[-1], cos_ky=mu[-1],
                         yy_projection=factor, signal='face-on, yy tidal channel only')
    return run_case(i, 3, seed_override=(vector, configuration),
                    destination=DEST/('pilot' if pilot else 'nonlinear'), pilot=pilot)


def batch(task):
    start, end, kind = task
    f = DEST/f'{kind}_{start}_{end}.npz'
    if f.exists() and kind != 'check':
        return
    gamma, sigma, c, sign, _, _ = inputs(64)
    p = parameters()
    with np.load(ROOT/'results/full_parity_nonlinear_initial.npz') as a:
        rate = a['eigenvalues']/.01
    growth = np.exp(gamma*TF*(np.logaddexp(MATCH/TF, -MATCH/TF)-np.log(2.)))
    z = noise_draws(end,64)[start:]
    phase = existing_phases(end)[start:]
    peak, mu = [v[start:] for v in sample_geometry(end)]
    if kind != 'check':
        c = complex_shifts(peak)
        if kind == 'joint':
            c *= (1-mu**2)[:,None]
    shift = np.real(c*np.exp(1j*phase[:,None]))
    seed = (sigma*z + np.array([0.,1.,-1.])[:,None,None]*shift)*sign*growth
    clocks = []
    for block in range(0, len(z), 128):
        states = seed[:,block:block+128].reshape(-1,128)
        fold, _ = fold_clock(states,rate,p)
        tt = reference_times(states,fold,rate,p)
        clocks.append(tt.reshape(3,-1))
    times = np.concatenate(clocks,axis=1)
    if kind == 'check':
        reference = np.load(ORIGINAL/'matched_xray_D100_n20000.npz')['time_s'][:,start:end]
        print('Reference maximum error (s)', np.max(abs(reference-times)))
        np.testing.assert_allclose(times,reference,rtol=0,atol=.2)
        return
    tmp = f.with_suffix('.tmp.npz')
    np.savez(tmp, time_s=times, peak=peak, mu=mu, phase=phase)
    tmp.replace(f)
    print(kind,start,end,flush=True)


def tasks():
    for kind in ['joint','arrival']:
        for first in range(0,LARGE,512):
            yield first,min(first+512,LARGE),kind


def mean_sem(x):
    return [float(np.mean(x)),float(np.std(x,ddof=1)/np.sqrt(len(x)))]


def summary():
    result = dict(n=SMALL,M=LARGE)
    table = {}
    for kind in ['joint','arrival']:
        times = np.concatenate([np.load(DEST/f'{a}_{b}_{e}.npz')['time_s']
                                for b,e,a in tasks() if a == kind],axis=1)
        table[kind] = times[0]-times[1:].mean(axis=0)
        result[kind+'_linear'] = mean_sem(table[kind])
    old = np.load(ORIGINAL/'matched_xray_D100_n20000.npz')['time_s']
    result['fixed_linear'] = mean_sem(old[0]-old[1:].mean(axis=0))
    cases = [json.loads((DEST/'nonlinear'/f'sample_{i:02d}_complete.json').read_text())
             for i in range(SMALL)]
    peaks,mu = sample_geometry(SMALL)
    for name,expected in [('peak_relative_formation_s',peaks),('cos_ky',mu),
                          ('phase_rad',existing_phases(SMALL))]:
        np.testing.assert_array_equal([v[name] for v in cases],expected)
    signed = np.array([v['B1_signed_advance_s'][0] for v in cases])
    shifts = signed.mean(axis=1)
    base = table['joint']
    err = shifts-base[:SMALL]
    n = len(err)
    def stats(ref,delta):
        cov = np.cov(ref[:len(delta)],delta,ddof=1)[0,1]
        var = np.var(ref,ddof=1)/len(ref)+np.var(delta,ddof=1)/len(delta)+2*cov/len(ref)
        return [float(ref.mean()+delta.mean()),float(np.sqrt(var))]
    stats_full = stats(base,err)
    leave = [stats(np.delete(base,i),np.delete(err,i))[0] for i in range(n)]
    # Paired bootstrap respects the overlap of the nonlinear and reference samples.
    rng = np.random.default_rng(121503)
    ids = rng.integers(n,size=(4000,n))
    vals = []
    for i in range(0,len(ids),100):
        ix = ids[i:i+100]
        extra = rng.integers(n,LARGE,size=(len(ix),LARGE-n))
        vals.extend((base[ix].sum(axis=1)+base[extra].sum(axis=1))/LARGE+err[ix].mean(axis=1))
    result.update(joint_full=stats_full,raw=mean_sem(shifts),correction=mean_sem(err),
                  correlation=float(np.corrcoef(shifts,base[:n])[0,1]),
                  paired_branch_quantiles_s=np.quantile(signed,[.05,.5,.95]).tolist(),
                  positive_and_negative=[int((signed>0).sum()),int((signed<0).sum())],
                  bootstrap95_s=np.quantile(vals,[.025,.975]).tolist(),
                  leave_one_range_s=[min(leave),max(leave)],
                  nonlinear_branches=len(cases)*3)
    energy = np.array([[b['dissipated_energy_J'] for b in unit['branch_statistics']]
                       for unit in cases])
    residual = np.array([[b['energy_balance_residual_J'] for b in unit['branch_statistics']]
                         for unit in cases])
    peak_flux = np.array([[b['peak_flux_W_m2'] for b in unit['branch_statistics']]
                          for unit in cases])
    assert np.all(peak_flux >= 1.e-7)
    result.update(max_relative_energy_residual=float(np.max(abs(residual/energy))),
                  max_relative_energy_change=float(np.max(abs(energy/energy[:, :1]-1))),
                  max_relative_peak_change=float(np.max(abs(peak_flux/peak_flux[:, :1]-1))),
                  branch_gt_60s=int(np.sum(signed > 60)), branch_lt_minus60s=int(np.sum(signed < -60)),
                  direct_half_means_s=[float(v.mean()) for v in np.split(shifts, 2)],
                  corrected_half_means_s=[float(base.mean()+v.mean()) for v in np.split(err, 2)])
    controls = [json.loads((ORIGINAL/f'sample_{i:02d}_complete.json').read_text())
                for i in range(16)]
    for name in ('B1_times_after_match_s', 'reconnection_times_after_match_s'):
        dt = [a[name][0]-b[name][0] for a, b in zip(controls, cases)]
        result['common_control_'+name] = [min(dt), max(dt)]
    write_json(DEST/'summary.json',result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['pilot','reference','mhd','summary'])
    parser.add_argument('--workers',type=int,default=12)
    args = parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    if args.stage == 'pilot':
        gamma,sigma,c,_,_,case = inputs(64)
        np.testing.assert_allclose(complex_shifts(np.array([-case['birth_time_relative_peak_s']]))[0],
                                   c,rtol=1e-11)
        print(full(0,pilot=True))
        batch((0,12,'check'))
        print('pilot OK')
    elif args.stage == 'summary':
        summary()
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            if args.stage == 'mhd':
                list(pool.map(full,range(SMALL)))
            else:
                list(pool.map(batch,tasks()))
