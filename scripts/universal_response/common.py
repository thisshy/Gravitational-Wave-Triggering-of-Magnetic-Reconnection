"""Shared inputs for general response calculations in the existing sheet."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.special import beta

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "results" / "universal_response_20261009"
FIG = ROOT / "figures" / "universal_response_20261009"
TF = 10000.0


def inputs(count=200):
    even = json.loads((ROOT / "results/hot_radiative_modes.json").read_text())[:count]
    odd = json.loads((ROOT / "results/hot_complementary_parity.json").read_text())[:count]
    rows = [r for pair in zip(odd, even) for r in pair]
    gamma = np.array([r["gamma_per_s"] for r in rows])
    sigma = np.array([r["effective_seed_std"] for r in rows])
    sigma *= np.sqrt(2 * gamma * TF * beta(gamma * TF, .5))
    history = json.loads((ROOT / "results/hot_smooth_formation.json").read_text())
    case = next(r for r in history["rows"] if r["formation_time_s"] == TF)
    data = np.load(ROOT / "results/hot_smooth_formation_T10000.npz")
    grid = data["birth_time_s"]
    birth = case["birth_time_relative_peak_s"]
    j = np.searchsorted(grid, birth) - 1
    weight = (birth - grid[j]) / (grid[j + 1] - grid[j])
    c = (1 - weight) * data["complex_rescaled_seed"][:count, j]
    c += weight * data["complex_rescaled_seed"][:count, j + 1]
    complex_seed = np.zeros(2 * count, complex)
    complex_seed[1::2] = c
    phase = np.repeat((-1.) ** np.arange(1, count + 1), 2)
    threshold = np.array([r["flux_threshold"] for r in rows])
    return gamma, sigma, complex_seed, phase, threshold, case


def noise_draws(samples, count=200):
    # Reuse the established noise ensemble, including its 200-mode row width.
    ze = np.random.default_rng(240924).standard_normal((samples, 200))[:, :count]
    zo = np.random.default_rng(240925).standard_normal((samples, 200))[:, :count]
    z = np.empty((samples, 2 * count))
    z[:, 1::2] = ze
    z[:, 0::2] = zo
    return z


def existing_phases(samples):
    return np.load(ROOT / "results/interior_phase_average.npz")["phase_rad"][:samples]


def setup_outputs():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def first_crossing(time_s, width, threshold):
    """Interpolate the first threshold crossing, allowing later nonmonotonicity."""
    hits = np.flatnonzero(np.asarray(width) >= threshold)
    if not len(hits):
        raise ValueError(f"Threshold {threshold} was not reached")
    j = int(hits[0])
    if j == 0:
        return float(time_s[0])
    return float(np.interp(threshold, width[j-1:j+1], time_s[j-1:j+1]))
