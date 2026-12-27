"""Physical scales and correlated timing statistics for the solar manuscript.

Uses the archived, completed nonlinear ensemble without replacing its results.
The population check compares full waveform-induced seed vectors in the same
thermal-noise metric. It does not equate a seed residual with a flare-time error.
"""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.constants import k, m_p, m_e, e, mu_0
from scipy.special import beta
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/universal_response"))
from common import inputs, TF

OUT = ROOT / "results/manuscript_revision_20261013"


def fit_fixed_power(distance, mean, covariance):
    template = (100. / distance) ** 2
    solved_t = np.linalg.solve(covariance, template)
    solved_m = np.linalg.solve(covariance, mean)
    norm = template @ solved_t
    coefficient = template @ solved_m / norm
    residual = mean - coefficient * template
    score = residual @ np.linalg.solve(covariance, residual)
    dof = len(distance) - 1
    return dict(distance_Mpc=distance.tolist(), coefficient_s=float(coefficient),
                sampling_standard_error_s=float(norm ** -.5), chi_square=float(score),
                degrees_of_freedom=dof, plug_in_gaussian_p_value=float(chi2.sf(score, dof)),
                interpretation="Fixed exponent 2 consistency test with estimated shared-distance covariance")


def estimate(nonlinear, reference, ids):
    correction = nonlinear - reference[ids]
    count, large = len(ids), len(reference)
    cov_l = np.cov(reference, rowvar=False, ddof=1)
    cov_c = np.cov(correction, rowvar=False, ddof=1)
    cross = np.cov(np.column_stack((reference[ids], correction)), rowvar=False, ddof=1)[:5, 5:]
    cov = cov_l / large + cov_c / count + (cross + cross.T) / large
    return reference.mean(0) + correction.mean(0), cov


def statistics():
    data = np.load(ROOT / "results/universal_response_20261009/flare_distance/B1_distance_units.npz")
    distance = data["distance_Mpc"]
    nonlinear = data["B1_phase_pair_mean_s"]
    reference = data["statistical_reference_phase_pair_mean_s"]
    ids = np.arange(len(nonlinear))
    mean, cov = estimate(nonlinear, reference, ids)
    if not np.allclose(mean, data["mean_B1_advance_s"], atol=1e-10):
        raise ValueError("Archived means and paired-unit reconstruction differ")
    if not np.allclose(cov, data["estimator_covariance_s2"], atol=1e-10):
        raise ValueError("Archived and reconstructed overlap covariance differ")
    leave_out, leave_fit = [], []
    for index in ids:
        keep = ids[ids != index]
        # Omit this independent unit from both the nonlinear and reference sets.
        ref = np.delete(reference, index, axis=0)
        remapped = keep - (keep > index)
        value, covariance = estimate(nonlinear[keep], ref, remapped)
        leave_out.append(value)
        leave_fit.append(fit_fixed_power(distance[1:], value[1:], covariance[1:, 1:])["coefficient_s"])
    leave_out = np.array(leave_out)
    halves = []
    for indices in [ids[:8], ids[8:]]:
        value, covariance = estimate(nonlinear[indices], reference, indices)
        halves.append(dict(mean_s=value.tolist(), standard_error_s=np.sqrt(np.diag(covariance)).tolist()))
    raw_cov = np.cov(nonlinear, rowvar=False, ddof=1) / len(nonlinear)
    return dict(distance_Mpc=distance.tolist(), mean_s=mean.tolist(),
                standard_error_s=np.sqrt(np.diag(cov)).tolist(),
                variance_reduction_factor=(np.diag(raw_cov) / np.diag(cov)).tolist(),
                nonlinear_reference_correlation=[float(np.corrcoef(nonlinear[:, j], reference[ids, j])[0, 1]) for j in range(5)],
                leave_one_unit_out_min_s=leave_out.min(0).tolist(),
                leave_one_unit_out_max_s=leave_out.max(0).tolist(),
                independent_halves=halves,
                fixed_power_fit_50_800=fit_fixed_power(distance, mean, cov),
                fixed_power_fit_100_800=fit_fixed_power(distance[1:], mean[1:], cov[1:, 1:]),
                leave_one_unit_out_fit_coefficient_range_s=[float(min(leave_fit)), float(max(leave_fit))],
                covariance_condition_number=float(np.linalg.cond(cov)),
                note="Standard errors describe sampling in the fixed model. Sixteen independent nonlinear units determine the nonlinear correction.")


def physical_scales():
    row = json.loads((ROOT / "results/hot_radiative_modes.json").read_text())[9]
    gamma, sigma, seed, _, _, case = inputs(64)
    components = {name: row["diffusion_" + name] / .01 for name in ["ohmic", "heat", "drag", "radiative"]}
    scales = []
    for contrast in [1., 2.]:
        density, temperature = row["rho_kg_m3"] * contrast, row["T_K"] / contrast
        tev = k * temperature / e
        coulomb = row["lnLambda"] - 1.5 * np.log(contrast)
        ne = density / m_p
        di = np.sqrt(m_p / (mu_0 * ne * e ** 2))
        gyro = e * row["B_T"] / m_p
        rhos = np.sqrt(k * temperature / m_p) / gyro
        frequency = 2.91e-6 * (ne / 1e6) * coulomb / tev ** 1.5
        free_path = np.sqrt(2 * k * temperature / m_e) / frequency
        delta = 15.043232017422977
        scales.append(dict(density_contrast=contrast, electron_temperature_K=temperature,
                           ion_inertial_length_m=float(di), electron_inertial_length_m=float(di * np.sqrt(m_e / m_p)),
                           ion_sound_gyroradius_m=float(rhos), ion_thermal_gyroradius_m=float(np.sqrt(2) * rhos),
                           electron_collision_frequency_s=float(frequency), electron_mean_free_path_m=float(free_path),
                           delta_over_rho_s=float(delta / rhos), delta_over_di=float(delta / di),
                           local_inner_k_parallel_lambda_e=float(np.pi * 10 / 1e8 * delta / 1e4 * free_path),
                           gamma_over_nu_e=float(row["gamma_per_s"] / frequency)))
    return dict(mode_number=10, noise_diffusion_phys_s_inverse=components,
                total_noise_diffusion_phys_s_inverse=row["diffusion_D"] / .01,
                frozen_seed_standard_deviation=float(sigma[19]),
                waveform_seed_magnitude=float(abs(seed[19])), seed_to_noise_ratio=float(abs(seed[19]) / sigma[19]),
                formation_p=float(gamma[19] * TF), damping_frequency_s=float(np.pi * 1e6 * np.sqrt(1 + 5 / 3 * .4 / 2) / (1000 * 1e8)),
                scalar_eta_outer_m2_s=row["eta_perp_m2_s"], scalar_eta_center_m2_s=row["eta_center_m2_s"],
                plasma_scales=scales,
                guide_field_note="rho_s is the appropriate guide-field transition scale. These are local ordering checks, not a Hall-MHD validation.")


def population_seed_shape():
    gamma, sigma, archived, _, _, case = inputs(64)
    rows = json.loads((ROOT / "results/hot_radiative_modes.json").read_text())[:64]
    b = np.array([r["C"][0] * .01 for r in rows])
    wave = np.load(ROOT / "results/oscillatory_rate_reference.npz")
    if float(wave["distance_Mpc"]) != 100.:
        raise ValueError("Waveform distance differs from reference")
    time = np.arange(-200000., 200000.1, 50.)
    even_gamma = gamma[1::2]
    logcosh = np.logaddexp(time / TF, -time / TF) - np.log(2.)
    # Integration by parts: m = -b integral W' h_dot, W'=-gamma*tanh*W.
    kernel = b[:, None] * even_gamma[:, None] * np.tanh(time / TF) * np.exp(-even_gamma[:, None] * TF * logcosh)

    def seed(mass, birth):
        query = (time + birth) / (mass / 1e6)
        rate = np.interp(query, wave["time_s"], wave["strain_rate"].real, left=0, right=0)
        rate = rate + 1j * np.interp(query, wave["time_s"], wave["strain_rate"].imag, left=0, right=0)
        return np.trapezoid(kernel * rate, time, axis=1)

    reference = seed(1e9, case["birth_time_relative_peak_s"])
    weights = sigma[1::2]
    whitened = reference / weights
    check = np.linalg.norm((reference - archived[1::2]) / weights) / np.linalg.norm(archived[1::2] / weights)
    grid = json.loads((ROOT / "results/optimistic_smbhb_trigger_rate.json").read_text())["response"]
    comparisons = []
    for index in [24, 25, 26, 28]:
        mass, birth = grid["source_mass_grid_Msun"][index], grid["best_arrival_s"][index]
        target = seed(mass, birth) / weights
        scale = np.vdot(whitened, target) / np.vdot(whitened, whitened)
        residual = np.linalg.norm(target - scale * whitened) / np.linalg.norm(target)
        cosine = np.abs(np.vdot(whitened, target)) / (np.linalg.norm(whitened) * np.linalg.norm(target))
        comparisons.append(dict(detector_mass_Msun=mass, arrival_parameter_s=birth,
                                best_complex_scale=[float(scale.real), float(scale.imag)],
                                whitened_direction_cosine=float(cosine), remaining_modal_shape_fraction=float(residual)))
    return dict(reference_quadrature_relative_difference=float(check), modes_per_parity=64, comparisons=comparisons,
                interpretation="The scalar population template captures a dominant seed direction, with mass-dependent residual. Its conditional rate does not include solar-state occupancy or random geometry.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(statistics=statistics(), physical_scales=physical_scales(), population_seed_shape=population_seed_shape())
    (OUT / "physics_statistics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
