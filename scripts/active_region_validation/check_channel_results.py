"""Check the shared controls, stored traces, probability bounds and AR sequences."""
import json
import numpy as np

from arrival_ensemble import DEST as ENSEMBLE, SMALL, LARGE, sample_geometry, tasks
from input_limit import DEST, vector_tv, phase_mixture_tv, isotropic_tv


def read(path):
    return json.loads(path.read_text())


def check_bounds():
    included = read(DEST/'input_limit.json')
    for eig in [[0., .1], [.0001, .1], [.02, .08], [.053, .053]]:
        np.testing.assert_allclose(vector_tv(eig), phase_mixture_tv(eig, 384, 128),
                                   rtol=0., atol=3.e-8)
    np.testing.assert_allclose(isotropic_tv(included['lambda_iso_1pp']), .01, atol=1.e-10)
    for row in included['cases']:
        lo, hi = row['isotropic_bracket']
        assert lo <= row['input_1pp'] <= hi
        assert row['input_1pp'] > row['seed_1pp']
    avg = included['averages']
    assert avg['observable_lower'] < avg['seed_joint'] < avg['analytic_upper']
    np.testing.assert_allclose(avg['seed_joint'], read(DEST/'orientation.json')['windows'][2]['fine'],
                               rtol=1.e-6, atol=0.)
    print('Radial quadrature, independent isotropic solution and hierarchy OK')


def check_timing():
    peak, mu = sample_geometry(LARGE)
    differences = []
    for first, last, kind in tasks():
        with np.load(ENSEMBLE/f'{kind}_{first}_{last}.npz') as f:
            np.testing.assert_array_equal(f['peak'], peak[first:last])
            np.testing.assert_array_equal(f['mu'], mu[first:last])
            assert f['time_s'].shape == (3, last-first)
            assert np.isfinite(f['time_s']).all()
            if kind == 'joint':
                with np.load(ENSEMBLE/f'arrival_{first}_{last}.npz') as comparison:
                    differences.extend(abs(f['time_s'][0]-comparison['time_s'][0]))
    # The vectorized adaptive ODE has different companion trajectories. Test
    # at 1/1000 of the 2 s output grid, not at bitwise identity.
    print('Matched control differences in s (mean, max)', np.mean(differences), max(differences))
    assert max(differences) < .002 and np.mean(differences) < .00002
    for i in range(SMALL):
        stem = ENSEMBLE/'nonlinear'/f'sample_{i:02d}'
        row = read(stem.with_name(stem.name+'_complete.json'))
        assert row['sample'] == i and row['distance_Mpc'] == [100.]
        assert len(row['reconnection_times_after_match_s']) == 3
        assert all(t > 0 for t in row['reconnection_times_after_match_s'])
        with np.load(stem.with_name(stem.name+'_lightcurves.npz')) as data:
            for name in ['time_s', 'flux_W_m2', 'displacement', 'local_time_s', 'local_flux_Wb']:
                assert np.isfinite(data[name]).all()
            for name in ['time_s', 'local_time_s']:
                assert (np.diff(data[name]) > 0).all()
    stats = read(ENSEMBLE/'summary.json')
    assert stats['max_relative_energy_residual'] < 1.2e-8
    assert max(map(abs, stats['common_control_B1_times_after_match_s'])) < .031
    base = ENSEMBLE/'mechanical'
    noisy = read(base/'summary.json')
    np.testing.assert_allclose(noisy['asd'], read(DEST/'input_limit.json')['averages']['seed_joint'],
                               rtol=1.e-6, atol=0.)
    with np.load(base/'propagation.npz') as data:
        w, t = data['score'], data['time']
        np.testing.assert_allclose(np.cov(w, t <= 23000)[0, 1], noisy['fixed_deadline'][2])
        np.testing.assert_allclose(-np.cov(w, t)[0, 1], noisy['mean_advance'][0])
        assert abs(w.mean()) < 4*w.std()/np.sqrt(len(w))
    print('96 MHD trajectories, arrival controls and noisy likelihood checks OK')


def check_magnetograms():
    full, late = (read(DEST/f'observed_channel_{h}.json') for h in [48, 24])
    assert full['epochs'][-25:] == late['epochs']
    for k, group in full['fold'].items():
        assert group['n'] == 48 and len(group['folds']) == 49
        for a, b in zip(group['folds'][-25:], late['fold'][k]['folds']):
            for field in ('gap_m', 'critical_height_Mm', 'equilibrium_linked_flux_Wb'):
                np.testing.assert_allclose(a[field], b[field])
    key = '36_10_1_0.8'
    np.testing.assert_allclose(full['cases'][key]['v'][-24:], late['cases'][key]['v'])
    assert full['cases'][key]['reverse_missing'] == [0]
    assert len(late['cases'][key]['reverse']) == 24
    assert all('bad_intervals' not in row for row in late['cases'].values())
    print('49 folds per radius and matching 24-hour overlap OK')


if __name__ == '__main__':
    check_bounds()
    check_timing()
    check_magnetograms()
