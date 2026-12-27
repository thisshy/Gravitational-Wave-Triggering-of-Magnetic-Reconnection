"""Replay the archived predetermined pair and save actual first-crossing fields.

The archived seeds and time-step schedule are reused without changing the
ensemble files. Event fields are obtained with a variable-step BDF2 solve,
not an interpolation of two field arrays.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'results/prl_revision_20261001'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from nonlinear_sheet import NonlinearSheet
from run_full_parity_nonlinear import islands, step_pair
from run_tearing_sector_nonlinear import tearing_projection
from analyze_nonlinear_ensemble import event


def main():
    start = time.time()
    DATA.mkdir(parents=True, exist_ok=True)
    history = json.loads((ROOT / 'results/nonlinear_interior_reversed/sample_00.json').read_text())
    archived = {b: event(history['rows'], b) for b in ['control', 'GW']}
    initial = np.load(ROOT / 'results/nonlinear_interior_reversed/sample_00_initial.npz')
    reference = np.load(ROOT / 'results/full_parity_nonlinear_initial.npz')
    m = NonlinearSheet(N=1201, harmonics=128, n_y=.5)
    fields = tearing_projection(reference['q'][0, 1:] / reference['q'][0, 1:, 0, m.nx//2, None, None])
    q = np.zeros((2, 129, 7, m.nx))
    q[:, 1:] = initial['central_amplitudes'][:, 1:, None, None] * fields
    q = tearing_projection(q)
    lams = initial['eigenvalues']
    lref = float(lams[19])
    dt = .003/lref
    old = q.copy()
    old[:, 1:] *= np.exp(-lams*dt)[None, :, None, None]
    delta = history['metadata']['reference_inner_width_m']/m.result['a_m']
    checkpoint = DATA / 'replay_checkpoint.npz'
    summary_path = DATA / 'onset_snapshots.json'
    state = {'events': {}, 'maximum_archived_width_difference': 0.,
             'source': 'nonlinear_interior_reversed/sample_00_initial.npz',
             'archived_crossings': archived,
             'scope': 'Predetermined realization 0, source_scale=-1, same seeds and time-step schedule',
             'event_field_method': 'Root of the local width using a variable-step BDF2 solve inside one existing step; no field interpolation'}
    elapsed, stage, first_step = 0., 0, 0
    if checkpoint.exists():
        z = np.load(checkpoint)
        q, old = z['q'], z['old']
        elapsed, dt = float(z['time_s']), float(z['dt'])
        stage, first_step = int(z['stage']), int(z['step'])
        state = json.loads(summary_path.read_text())
    m.prepare_step(dt)

    def features(arr):
        return {b: islands(m, arr[i], delta, True) for i, b in enumerate(['control', 'GW'])}

    def save(step):
        np.savez_compressed(checkpoint, q=q, old=old, x=m.x, time_s=elapsed,
                            dt=dt, stage=stage, step=step)
        summary_path.write_text(json.dumps(state, indent=2))

    with ThreadPoolExecutor(max_workers=2) as pool:
        n = np.array(list(pool.map(m.nonlinear, q)))
        oldn = np.array(list(pool.map(m.nonlinear, old)))
        for step in range(first_step, 7001):
            previous_dt = dt
            before = features(q)
            restore = False
            if step % 20 == 0:
                index = step//20
                if index < len(history['rows']):
                    row = history['rows'][index]
                    if abs(row['time_s']-elapsed) > 1e-5:
                        raise RuntimeError('Replay time-step schedule differs from the archive')
                    error = max(abs(before[b]['flux_halfwidth_over_delta10']-row[b]['flux_halfwidth_over_delta10']) for b in before)
                    state['maximum_archived_width_difference'] = max(error, state['maximum_archived_width_difference'])
                    if error > 1e-5:
                        raise RuntimeError(f'Replay no longer matches the archived pair: {error}')
                if step % 200 == 0:
                    save(step)
                    print(json.dumps({'step': step, 'time_s': elapsed,
                                      'widths': {b:v['flux_halfwidth_over_delta10'] for b,v in before.items()},
                                      'wall_s': time.time()-start}), flush=True)
                width = max(v['flux_halfwidth_over_delta10'] for v in before.values())
                target = .001/lref if width > .8 and stage == 0 else (.0005/lref if width > 1.2 and stage == 1 else dt)
                if target != dt:
                    dt = target
                    m.prepare_step(dt, ratio=dt/previous_dt)
                    stage += 1
                    restore = True
            new = tearing_projection(step_pair(m, q, old, n, oldn))
            after = features(new)
            for branch_index, branch in enumerate(['control', 'GW']):
                if branch in state['events'] or after[branch]['flux_halfwidth_over_delta10'] < 1:
                    continue
                if before[branch]['flux_halfwidth_over_delta10'] >= 1:
                    raise RuntimeError('First crossing was missed')
                span_s = dt*m.ta
                cache = {0.: q, span_s: new}

                def width_residual(span):
                    if span not in cache:
                        partial_dt = span/m.ta
                        m.prepare_step(partial_dt, ratio=partial_dt/previous_dt)
                        cache[span] = tearing_projection(step_pair(m, q, old, n, oldn))
                    return islands(m, cache[span][branch_index], delta, True)['flux_halfwidth_over_delta10']-1

                span = brentq(width_residual, 0., span_s, xtol=1e-4, rtol=1e-10)
                root_state = cache[span]
                crossing_s = elapsed+span
                root_features = features(root_state)
                filename = f'onset_{branch}.npz'
                np.savez_compressed(DATA/filename, q=root_state, x=m.x, time_s=crossing_s)
                state['events'][branch] = {'time_s': crossing_s, 'state_file': filename,
                                          'features': root_features,
                                          'difference_from_archived_crossing_s': crossing_s-archived[branch]['time_s']}
                summary_path.write_text(json.dumps(state, indent=2))
                print(json.dumps({'captured': branch, **state['events'][branch]}), flush=True)
                restore = True
            old, q = q, new
            oldn, n = n, np.array(list(pool.map(m.nonlinear, new)))
            elapsed += dt*m.ta
            if restore:
                m.prepare_step(dt)
            if len(state['events']) == 2:
                state['advance_s'] = state['events']['control']['time_s']-state['events']['GW']['time_s']
                state['wall_s'] = time.time()-start
                save(step+1)
                print(json.dumps({'completed': True, 'advance_s': state['advance_s'],
                                  'wall_s': state['wall_s']}), flush=True)
                return
        raise RuntimeError('Both first crossings were not reached')


if __name__ == '__main__':
    main()
