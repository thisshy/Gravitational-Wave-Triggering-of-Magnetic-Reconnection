"""B1-event probability bounds for the same 128-mode seed closure as the MHD.

Projection, nonlinear MHD, active-region dynamics and the B1 clock form one
common deterministic map. Total variation therefore bounds its event CDF.
The ASD here is mechanical acceleration noise, not GW strain noise.
"""
import json
import numpy as np
from scipy.special import beta, ndtr
from scipy.optimize import brentq
from common import ROOT, OUT, TF, inputs, write_json
from calculate_general_laws import phase_mixture_tv

DISTANCES = np.array([50., 100., 200., 400., 800.])
DEST = OUT/'flare_distance'


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    gamma_all, sigma_all, c_all, _, _, case = inputs(64)
    gamma, sigma, c = gamma_all[1::2], sigma_all[1::2], c_all[1::2]
    modes = json.loads((ROOT/'results/hot_radiative_modes.json').read_text())[:64]
    coupling = -2*np.array([r['C'][0] for r in modes])*.01/1e8
    kernel = .5*coupling[:, None]*coupling[None, :]*TF
    kernel *= beta((gamma[:, None]+gamma[None, :])*TF/2, .5)
    white = kernel/sigma[:, None]/sigma[None, :]
    reference = 1/np.max(np.diag(white))
    eigenvalues, basis = np.linalg.eigh(white*reference)
    roundoff = float(eigenvalues.min())
    eigenvalues = np.maximum(eigenvalues, 0.)
    vectors = basis.T@(np.column_stack((c.real, -c.imag))/sigma[:, None])
    asd = np.r_[0., np.geomspace(1e-14, 1e-9, 101)]
    tv = np.empty((len(DISTANCES), len(asd)))
    gram_values = np.empty((len(asd), 2))
    for j, a in enumerate(asd):
        g = vectors.T@(vectors/(1+a*a/reference*eigenvalues)[:, None])
        lam = np.maximum(np.linalg.eigvalsh(g), 0.)
        gram_values[j] = lam
        for i, d in enumerate(DISTANCES):
            tv[i, j] = phase_mixture_tv(lam*(100/d)**2)
        if j % 25 == 0:
            print(json.dumps(dict(event='B1_bound', rows_done=j+1, acceleration_ASD=float(a),
                                  probability_ceiling_at_100_Mpc=float(tv[1,j]))), flush=True)
    conditions = []
    def at100(a):
        g = vectors.T@(vectors/(1+a*a/reference*eigenvalues)[:, None])
        return phase_mixture_tv(np.maximum(np.linalg.eigvalsh(g),0.))
    for target in [.1,.05,.01]:
        root = brentq(lambda loga: at100(10**loga)-target, -13, -9, xtol=1e-8)
        conditions.append(dict(target_probability_change=target, maximum_acceleration_ASD=10**root))
    summary = dict(source_mass_Msun=1e9, distances_Mpc=DISTANCES.tolist(),
                   Fourier_harmonics=128, formation_time_s=TF,
                   event='First B1 crossing of trailing 60-s soft X-ray irradiance by a fixed deadline',
                   phase_distribution='Uniform [0,2pi)',
                   background='Additional independent common-channel Gaussian white mechanical acceleration',
                   ASD_units='m s^-2 Hz^-1/2', covariance_eigenvalue_roundoff=roundoff,
                   necessary_conditions_at_100_Mpc=conditions,
                   zero_additional_background_probability_ceiling=tv[:,0].tolist(),
                   scope='Event-independent upper bound applied to the common nonlinear MHD + active-region + B1 map',
                   interpretation='An upper bound on probability change, not the computed probability change',
                   background_status='A model parameter, not a measured solar noise spectrum')
    np.savez_compressed(DEST/'B1_probability_bounds.npz', distance_Mpc=DISTANCES,
                        acceleration_ASD=asd, phase_mixture_tv=tv, gram_eigenvalues_100_Mpc=gram_values)
    write_json(DEST/'B1_probability_bounds_summary.json', summary)


if __name__ == '__main__':
    main()
