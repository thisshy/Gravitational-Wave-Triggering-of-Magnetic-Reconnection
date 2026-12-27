"""Shared active-region dynamics and B1 clock for every paired MHD history."""
import json
import numpy as np
from scipy.constants import astronomical_unit
from scipy.integrate import solve_ivp
from common import ROOT


def parameters():
    original = json.loads((ROOT / 'results/coupled_flare_positive_case/summary.json').read_text())
    p = dict(original['reduced_model'])
    p['energy_scale_J'] = original['active_region']['magnetic_free_energy_J']
    p['sheet_flux_scale_Wb'] = (original['sheet']['B_T'] * original['sheet']['a_m']
                                * original['sheet']['guide_length_m'])
    p['observer_area_m2'] = 4 * np.pi * astronomical_unit**2
    return p


def first_time(time, values, threshold):
    indices = np.flatnonzero(values >= threshold)
    if not len(indices):
        return None
    j = int(indices[0])
    if j == 0:
        return float(time[0])
    return float(np.interp(threshold, values[j-1:j+1], time[j-1:j+1]))


def integrate(time, local_flux_Wb, p=None, cadence=1., initial_displacement=None, loading_time_offset=0.):
    """The actual MHD histories use one fixed macro initial state.
    Optional initial states and loading offsets are for the statistical reference.

    Energies in the ODE are nondimensional to apply sensible error tolerances.
    Input flux is interpolated only inside the supplied MHD history.
    """
    p = parameters() if p is None else p
    time = np.asarray(time, float)
    phi = np.atleast_2d(np.asarray(local_flux_Wb, float))
    if len(time) < 2 or phi.shape[1] != len(time) or np.any(np.diff(time) <= 0):
        raise ValueError('Strictly increasing, matching flux/time arrays are required')
    if not np.all(np.isfinite(phi)):
        raise ValueError('Nonfinite MHD flux')
    branches = len(phi)
    tau, damping = p['alfven_time_s'], p['damping']
    cooling = p['xray_cooling_time_s']
    critical = p['critical_f']
    deficit = p['initial_trigger_deficit_Wb']
    coupling = p['trigger_flux_scale_Wb']
    loading = p['background_loading_Wb_s']

    def forcing(t):
        j = int(np.clip(np.searchsorted(time, t, side='right') - 1, 0, len(time)-2))
        weight = (t-time[j])/(time[j+1]-time[j])
        local = phi[:, j] + weight*(phi[:, j+1]-phi[:, j])
        return critical+(local+loading*(t-time[0]+loading_time_offset)-deficit)/coupling

    def rhs(t, state):
        x, v, e, dissipated = state.reshape(4, branches)
        power = damping*v*v/tau
        return np.concatenate((v/tau, (x-x**3+forcing(t)-damping*v)/tau,
                               power-e/cooling, power))

    initial = np.zeros((4, branches))
    initial[0] = p['common_initial_displacement'] if initial_displacement is None else initial_displacement
    output_time = np.r_[np.arange(time[0], time[-1], cadence), time[-1]]
    sol = solve_ivp(rhs, (time[0], time[-1]), initial.ravel(), t_eval=output_time,
                    max_step=5., rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    x, v, e, dissipated = sol.y.reshape(4, branches, -1)
    raw = e * p['energy_scale_J'] * p['goes_band_fraction_of_dissipation'] / (cooling*p['observer_area_m2'])
    accumulated = np.column_stack((np.zeros(branches), np.cumsum(
        .5*(raw[:, 1:]+raw[:, :-1])*np.diff(output_time), axis=1)))
    back = np.maximum(output_time-60., output_time[0])
    lookback_integral = np.array([np.interp(back, output_time, row) for row in accumulated])
    flux = (accumulated-lookback_integral)/np.maximum(output_time-back, 1.)
    f = np.array([forcing(t) for t in output_time]).T
    energy = x**4/4-x*x/2-f*x+v*v/2
    work = -np.sum(.5*(x[:, 1:]+x[:, :-1])*np.diff(f, axis=1), axis=1)
    balance = energy[:, -1]-energy[:, 0]+dissipated[:, -1]-work
    stats = []
    for j in range(branches):
        stats.append(dict(B1_time_s=first_time(output_time, flux[j], 1e-7),
                          eruption_time_s=first_time(output_time, x[j], 0.),
                          fold_time_s=first_time(output_time, f[j], critical),
                          peak_time_s=float(output_time[np.argmax(flux[j])]),
                          peak_flux_W_m2=float(flux[j].max()),
                          dissipated_energy_J=float(dissipated[j, -1]*p['energy_scale_J']),
                          energy_balance_residual_J=float(balance[j]*p['energy_scale_J']),
                          external_work_J=float(work[j]*p['energy_scale_J'])))
    return dict(time_s=output_time, xray_flux_W_m2=flux, displacement=x,
                forcing=f, velocity=v, reservoir=e, branch_statistics=stats)
