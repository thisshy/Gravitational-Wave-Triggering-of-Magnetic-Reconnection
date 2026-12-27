"""Matched nonlinear MHD distance ensemble followed through the B1 flare clock.

All five distances and their antipodal phases share a control, matching clock,
MHD time steps, macro initial state, magnetic reservoir and radiation parameters.
A checkpoint contains every state; reruns resume rather than replacing results.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
from common import ROOT, OUT, TF, inputs, noise_draws, existing_phases, write_json
from flare_sheet_columns import ColumnSheet
from run_full_parity_nonlinear import islands
from run_tearing_sector_nonlinear import tearing_projection
from flare_model import parameters, integrate, first_time

MATCH = 140000.
DISTANCES = np.array([50., 100., 200., 400., 800.])
DEST = OUT / 'flare_distance'


def run_case(index, threads=6, *, seed_override=None, destination=DEST, pilot=False):
    # Optional 100 Mpc arrival/sky experiment uses disjoint checkpoint paths.
    if seed_override is not None and destination == DEST:
        raise ValueError("Separate outputs required for a changed signal")
    if pilot and destination == DEST:
        raise ValueError("Pilot requires separate outputs")
    distances = DISTANCES if seed_override is None else np.array([100.])
    destination.mkdir(parents=True, exist_ok=True)
    stem = destination / f'sample_{index:02d}'
    done = stem.with_name(stem.name+'_complete.json')
    if done.exists():
        return json.loads(done.read_text())
    started = time.time()
    m = ColumnSheet(N=1201, harmonics=128, n_y=.5)
    original = np.load(ROOT / 'results/full_parity_nonlinear_initial.npz')
    lams = original['eigenvalues']
    lref = lams[19]
    fields = original['q'][0, 1:] / original['q'][0, 1:, 0, m.nx//2, None, None]
    fields = tearing_projection(fields)
    gamma, sigma, c, parity, _, _ = inputs(64)
    z = noise_draws(index+1, 64)[-1]
    angle = float(existing_phases(index+1)[-1])
    mean = np.real(c*np.exp(1j*angle))
    if seed_override is not None:
        c, configuration = seed_override
        mean = np.real(c*np.exp(1j*angle))
    scales = np.r_[0., np.column_stack((100./distances, -100./distances)).ravel()]
    seed = sigma*z + scales[:, None]*mean
    growth = gamma*TF*(np.logaddexp(MATCH/TF, -MATCH/TF)-np.log(2.))
    q = np.zeros((len(scales), 129, 7, m.nx))
    q[:, 1:] = (seed*parity*np.exp(growth))[:, :, None, None]*fields
    q = tearing_projection(q)
    dt = .003/lref
    old = q.copy()
    old[:, 1:] *= np.exp(-lams*dt)[None, :, None, None]
    meta0 = json.loads((ROOT / 'results/full_parity_nonlinear_tearing.json').read_text())['metadata']
    delta = meta0['reference_inner_width_m']/m.result['a_m']
    p = parameters()
    meta = dict(sample=index, phase_rad=angle, distances_Mpc=distances.tolist(),
                seed_shift_multipliers=scales.tolist(), matching_time_s=MATCH,
                N=1201, Fourier_harmonics=128, time_step_history_s=[dt*m.ta],
                active_region_parameters=p,
                branch_order='control, then phi and phi+pi at each increasing distance',
                event='First B1 crossing of trailing 60-s soft X-ray flux',
                initial_state='Declared reference macro state fixed across all draws and distances')
    if seed_override is not None:
        meta.update(configuration)
    history_path = stem.with_suffix('.json')
    checkpoint = stem.with_name(stem.name+'_checkpoint.npz')
    elapsed, stage, start_step = 0., 0, 0
    rows = []
    if checkpoint.exists() and history_path.exists():
        with np.load(checkpoint) as saved:
            q, old = saved['q'], saved['old']
            elapsed, dt = float(saved['time_s']), float(saved['dt'])
            stage, start_step = int(saved['stage']), int(saved['step'])
        history = json.loads(history_path.read_text())
        meta = history['metadata']
        rows = [r for r in history['rows'] if r['time_s'] <= elapsed+1e-8]
    meta['time_step_policy'] = '0.004/lambda_ref, 0.0005/lambda_ref above max width 1.8 delta'
    meta['time_step_validation_advance_error_s'] = -.009171653573503136
    meta['column_evaluation_halo'] = m.column_halo
    meta['real_grid_points'] = m.ny
    meta['equivalent_derivative_optimization'] = True
    m.prepare_step(dt)
    restore = False
    last_flare_check = -np.inf

    def save(step):
        temporary_history = history_path.with_suffix('.json_writing')
        write_json(temporary_history, dict(metadata=meta, rows=rows))
        temporary_history.replace(history_path)
        temporary = checkpoint.with_name(checkpoint.stem+'_writing.npz')
        np.savez_compressed(temporary, q=q, old=old, time_s=elapsed, dt=dt,
                            stage=stage, step=step)
        temporary.replace(checkpoint)

    def flare_history():
        ts = np.array([r['time_s'] for r in rows])
        phi = np.array([[b['max_local_reconnected_flux'] for b in r['branches']]
                        for r in rows]).T*p['sheet_flux_scale_Wb']
        return ts, phi

    with ThreadPoolExecutor(max_workers=threads) as pool:
        n = np.array(list(pool.map(m.nonlinear, q)))
        oldn = np.array(list(pool.map(m.nonlinear, old)))
        for step in range(start_step, 18001):
            if pilot and step == 3:
                if not np.isfinite(q).all() or not np.isfinite(n).all():
                    raise ArithmeticError('Pilot failed')
                return dict(steps=step, maximum=float(np.max(abs(q))))
            every = 1
            if step % every == 0:
                diags = [islands(m, state, delta, True) for state in q]
                if not rows or elapsed > rows[-1]['time_s']:
                    rows.append(dict(time_s=elapsed, branches=diags))
                widths = np.array([d['flux_halfwidth_over_delta10'] for d in diags])
                if step % 200 == 0:
                    save(step)
                    print(json.dumps(dict(sample=index, step=step, elapsed_s=elapsed,
                              wall_s=time.time()-started, width_min=float(widths.min()),
                              width_max=float(widths.max()))), flush=True)
                ts, phi = flare_history()
                folds = [first_time(ts, row+p['background_loading_Wb_s']*ts, p['initial_trigger_deficit_Wb']) for row in phi]
                if (all(t is not None for t in folds) and elapsed > max(folds)+1600.
                        and elapsed-last_flare_check > 300.):
                    last_flare_check = elapsed
                    flare = integrate(ts, phi, p)
                    stats = flare['branch_statistics']
                    if (all(s['B1_time_s'] is not None for s in stats)
                            and elapsed > max(s['peak_time_s'] for s in stats)+360.):
                        break
                target = .0005/lref if widths.max() > 1.8 else .004/lref
                if target != dt:
                    ratio = target/dt
                    dt = target
                    m.prepare_step(dt, ratio=ratio)
                    stage = 2 if widths.max() > 1.8 else 1
                    restore = True
                    meta['time_step_history_s'].append(dt*m.ta)
            ratio = m.step_ratio
            rhs = ((1+ratio)*q-ratio*ratio/(1+ratio)*old
                   +dt*((1+ratio)*n-ratio*oldn))
            new = np.empty_like(q)
            for j, lu in enumerate(m.lu):
                new[:, j] = lu.solve(rhs[:, j].reshape(len(scales), -1).T).T.reshape(len(scales), 7, m.nx)
            new = tearing_projection(new)
            old, q = q, new
            oldn, n = n, np.array(list(pool.map(m.nonlinear, new)))
            elapsed += dt*m.ta
            if restore:
                m.prepare_step(dt)
                restore = False
        else:
            raise RuntimeError(f'Sample {index}: declared flare events not completed')
        save(step)
    ts, phi = flare_history()
    flare = integrate(ts, phi, p)
    stats = flare['branch_statistics']
    if not all(s['B1_time_s'] is not None for s in stats):
        raise RuntimeError(f'Sample {index}: missing B1 event')
    times = np.array([s['B1_time_s'] for s in stats])
    reconnection = [first_time(ts, np.array([r['branches'][j]['flux_halfwidth_over_delta10']
                         for r in rows]), 1.) for j in range(len(scales))]
    signed = (times[0]-times[1:]).reshape(len(distances), 2)
    result = dict(sample=index, phase_rad=angle, distance_Mpc=distances.tolist(),
                  B1_times_after_match_s=times.tolist(),
                  B1_signed_advance_s=signed.tolist(),
                  B1_phase_pair_mean_advance_s=signed.mean(axis=1).tolist(),
                  reconnection_times_after_match_s=reconnection,
                  branch_statistics=stats, completed_steps=step,
                  wall_s=time.time()-started)
    if seed_override is not None:
        result.update(configuration)
    np.savez_compressed(stem.with_name(stem.name+'_lightcurves.npz'),
                        time_s=flare['time_s'], flux_W_m2=flare['xray_flux_W_m2'],
                        displacement=flare['displacement'], local_time_s=ts, local_flux_Wb=phi)
    write_json(done, result)
    print(json.dumps(dict(event='flare_complete', sample=index, wall_s=result['wall_s'],
                         mean_advance_s=result['B1_phase_pair_mean_advance_s'])), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=16)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, args.samples)) as pool:
        futures = [pool.submit(run_case, i, args.threads) for i in range(args.samples)]
        results = [f.result() for f in futures]
    write_json(DEST/'completion.json', results)


if __name__ == '__main__':
    main()
