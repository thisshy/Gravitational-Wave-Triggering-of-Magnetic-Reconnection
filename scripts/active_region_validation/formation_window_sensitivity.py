"""Sensitivity to scalar formation time and shape at fixed wave and geometry."""

import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erf

from background_limit import (
    DEST, ROOT, TF, amplitude_limit, inputs, phase_probability, trapezoidal_weights,
)


def accumulated_growth(t, time_scale, shape):
    """Integral of gamma(t)/gamma(infinity) from zero to t, in seconds."""
    x = np.asarray(t) / time_scale
    if shape == "tanh":
        return time_scale * (np.logaddexp(x, -x) - np.log(2))
    # erf(sqrt(pi)/2 * x) has the same slope at x=0 and asymptotes as tanh(x).
    a = np.sqrt(np.pi) / 2
    return time_scale * (x * erf(a * x) + np.expm1(-(a * x)**2) / (a * np.sqrt(np.pi)))


def mode_peak_hz(time, weighted_window):
    """Locate the peak tidal susceptibility of the tenth mode."""
    def susceptibility(frequency):
        omega = 2 * np.pi * frequency
        return omega**2 * abs(np.dot(weighted_window, np.cos(omega * time)))

    grid = np.geomspace(1e-7, 1e-3, 161)
    peak = np.argmax([susceptibility(f) for f in grid])
    if peak in (0, len(grid) - 1):
        raise ValueError("Formation-response maximum lies outside the sampled band")
    optimum = minimize_scalar(lambda f: -susceptibility(f),
                              bounds=(grid[peak - 1], grid[peak + 1]),
                              method="bounded", options={"xatol": 1e-11})
    if not optimum.success:
        raise ArithmeticError("Could not locate the response maximum")
    return float(optimum.x)


def main():
    _, reference_sigma, reference_seed, _, _, case = inputs(64)
    reference_sigma = reference_sigma[1::2]
    reference_seed = reference_seed[1::2]
    rows = json.loads((ROOT / "results/hot_radiative_modes.json").read_text())[:64]
    gamma = np.array([r["gamma_per_s"] for r in rows])
    b = np.array([r["C"][0] * r["a_m"] / r["vA_m_s"] for r in rows])
    diffusion = gamma * np.array([r["effective_seed_std"] for r in rows])**2
    g = -2 * b / 1e8
    with np.load(ROOT / "results/oscillatory_rate_reference.npz") as waveform:
        time = 1e3 * waveform["time_s"]
        rate = waveform["strain_rate"]
    dt = time[1] - time[0]
    acceleration = (rate[:-4] - 8 * rate[1:-3] + 8 * rate[3:-1] - rate[4:]) / (12 * dt)
    source_time = time[2:-2] - case["birth_time_relative_peak_s"]

    results = []
    for shape, time_scale in [("tanh", TF / 2), ("tanh", TF), ("tanh", 2 * TF), ("erf", TF)]:
        duration = 32 / gamma.min() + 8 * time_scale
        sample_time = np.arange(0, duration + 60, 60.)
        integration = trapezoidal_weights(sample_time)
        window = np.exp(-gamma[:, None] * accumulated_growth(sample_time, time_scale, shape))
        sigma = np.sqrt(4 * diffusion * ((window**2) @ integration))
        use = abs(source_time) <= duration
        wave_time = source_time[use]
        source_window = np.exp(-gamma[:, None] * accumulated_growth(wave_time, time_scale, shape))
        seed = b * np.trapezoid(source_window * acceleration[use], wave_time, axis=1)

        white_factor = (g / sigma)[:, None] * window * np.sqrt(integration)
        signal = np.column_stack([seed.real, -seed.imag]) / sigma[:, None]
        probability = phase_probability(white_factor, signal)
        limit = amplitude_limit(probability) if probability(0.) > .01 else None

        if (shape, time_scale) == ("tanh", TF):
            sigma_error = np.max(abs(sigma / reference_sigma - 1))
            seed_error = np.linalg.norm((seed - reference_seed) / sigma) / np.linalg.norm(reference_seed / sigma)
            if sigma_error > 1e-6 or seed_error > 1e-3 or not 3.62e-11 < limit < 3.65e-11:
                raise ArithmeticError(f"Reference mismatch: sigma={sigma_error}, seed={seed_error}, ASD={limit}")

        results.append(dict(
            shape=shape, formation_time_s=time_scale,
            mode10_peak_frequency_Hz=mode_peak_hz(sample_time, window[9] * integration),
            mode10_seed_over_noise=float(abs(seed[9]) / sigma[9]), thermal_only_TV=float(probability(0.)),
            white_ASD_limit_for_1pp=limit,
        ))
    result = dict(
        source_mass_Msun=1e9, distance_Mpc=100.,
        formation_time_relative_to_wave_peak_s=case["birth_time_relative_peak_s"],
        reference_whitened_seed_relative_error=float(seed_error), cases=results,
    )
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "formation_window_sensitivity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
