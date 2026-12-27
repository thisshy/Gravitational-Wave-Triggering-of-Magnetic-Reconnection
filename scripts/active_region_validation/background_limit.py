"""Apply the frozen-seed probability bound to specified velocity spectra."""

from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import beta, gammaln, loggamma

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "universal_response"))
from common import TF, inputs
from calculate_general_laws import phase_mixture_tv

DEST = ROOT / "results" / "active_region_validation"
FREQUENCY = np.geomspace(1e-10, 0.1, 6001)


def trapezoidal_weights(grid):
    widths = np.diff(grid)
    return np.r_[widths[0] / 2, (widths[:-1] + widths[1:]) / 2, widths[-1] / 2]


class FrozenSeedFilter:
    """Same 64 tide-coupled modes and thermal seeds as the B1 manuscript."""

    def __init__(self, frequency):
        self.frequency = frequency
        gamma, sigma, c, _, _, _ = inputs(64)
        self.gamma, self.sigma, self.c = gamma[1::2], sigma[1::2], c[1::2]
        rows = json.loads((ROOT / "results" / "hot_radiative_modes.json").read_text())[:64]
        self.g = -2 * 0.01 / 1e8 * np.array([r["C"][0] for r in rows])
        self.p = self.gamma * TF
        p = self.p[:, None]
        z = np.pi * frequency * TF
        self.integral = TF * np.exp((p - 1) * np.log(2) - gammaln(p)
                                    + 2 * loggamma(p / 2 + 1j * z).real)
        self.white_reference = 0.5 * self.g**2 * TF * beta(self.p, 0.5)
        self.signal = np.column_stack([self.c.real, -self.c.imag]) / self.sigma[:, None]

    def acceleration_factor(self, psd, integration_weights):
        amplitude = np.sqrt(psd * integration_weights)
        return (self.g / self.sigma)[:, None] * self.integral * amplitude

    def probability(self, factor):
        return phase_probability(factor, self.signal)


def phase_probability(factor, whitened_signal):
    """Phase-mixed TV as a function of the added background amplitude."""
    modes = len(whitened_signal)
    basis, singular, _ = np.linalg.svd(factor, full_matrices=factor.shape[1] < modes)
    singular = np.pad(singular, (0, modes - len(singular)))
    signal = basis.T @ whitened_signal

    def at_amplitude(amplitude):
        gram = signal.T @ (signal / (1 + (amplitude * singular)**2)[:, None])
        return phase_mixture_tv(np.linalg.eigvalsh(gram))

    return at_amplitude


def velocity_psd(f, tau_s, shape):
    """One-sided spectrum at 1 m/s rms. Tau is the e-folding time."""
    if shape == "Gaussian":
        return np.sqrt(np.pi) * 2 * tau_s * np.exp(-(np.pi * f * tau_s)**2)
    omega_tau = 2 * np.pi * f * tau_s
    return 4 * tau_s / (1 + omega_tau**2)


def amplitude_limit(probability, min_log=-16, max_log=2):
    target = 0.01
    return float(10**brentq(lambda log_u: probability(10**log_u) - target,
                            min_log, max_log, xtol=1e-7))


def affine_spatial_rms(half_length_Mm, correlation_Mm):
    """Rms projection of a 1 m/s local field with exponential spatial covariance."""
    s = np.linspace(-1, 1, 1001)
    weights = 1.5 * s * trapezoidal_weights(s)
    correlation = np.exp(-abs(s[:, None] - s) * half_length_Mm / correlation_Mm)
    return float(np.sqrt(weights @ correlation @ weights))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    f = FREQUENCY
    integration = trapezoidal_weights(f)
    receiver = FrozenSeedFilter(f)

    white = receiver.acceleration_factor(np.ones_like(f), integration)
    numerical = np.sum(white**2, axis=1) * receiver.sigma**2
    relative_error = np.max(abs(numerical / receiver.white_reference - 1))
    white_limit = amplitude_limit(receiver.probability(white))
    if relative_error > 1e-4 or not 3.62e-11 < white_limit < 3.65e-11:
        raise ArithmeticError("Frequency integration did not reproduce the analytic white-noise limit")

    # A conditional photospheric scale, separate from the coronal forcing.
    # Welsch et al. (2012) discuss
    # supergranular scales of order 10 Mm and a few hundred m/s.
    ph_rms_m_s = 100.
    ph_half_length_Mm = 30.
    coherence_Mm = [1., 5., 10.]
    ph_affine = {str(length): ph_rms_m_s * affine_spatial_rms(ph_half_length_Mm, length)
                 for length in coherence_Mm}
    rows = []
    for shape in ["Lorentzian", "Gaussian"]:
        for hours in [1., 6., 24.]:
            vel = velocity_psd(f, 3600 * hours, shape)
            acceleration = (2 * np.pi * f)**2 * vel
            factor = receiver.acceleration_factor(acceleration, integration)
            probability = receiver.probability(factor)
            limit = amplitude_limit(probability)
            equivalent_asd = (
                receiver.sigma[9] * np.linalg.norm(factor[9]) / np.sqrt(receiver.white_reference[9])
            )
            rows.append(dict(
                velocity_correlation=shape, tau_h=hours, maximum_effective_velocity_m_per_s=limit,
                equivalent_mode10_white_ASD_at_limit=float(equivalent_asd * limit),
                tv_at_ten_times_velocity_limit=float(probability(10 * limit)),
                maximum_transfer_from_surface={k: limit / u for k, u in ph_affine.items()},
            ))
    result = dict(white_ASD_limit=white_limit, integration_max_relative_error=float(relative_error),
                  photospheric_local_rms_m_per_s=ph_rms_m_s,
                  photospheric_strip_half_length_Mm=ph_half_length_Mm,
                  modeled_surface_affine_rms_m_per_s=ph_affine, cases=rows)
    (DEST / "background_velocity_bounds.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
