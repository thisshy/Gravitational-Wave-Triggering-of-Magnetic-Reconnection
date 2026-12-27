"""Continue the predetermined epsilon=-1 pair and compare magnetic-energy release clocks."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time

import numpy as np
from scipy.sparse import eye
from scipy.constants import k as K_B, h as PLANCK, c as LIGHT, astronomical_unit
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nonlinear_sheet import NonlinearSheet
from radiative_loss import colgan_loss
from thermal_seeding import MP
from run_full_parity_nonlinear import islands, step_pair
from run_tearing_sector_nonlinear import tearing_projection


def main():
    start = time.time()
    m = NonlinearSheet(N=1201, harmonics=128, n_y=.5)
    stem = ROOT / "results" / "selected_energy_release"
    stem.mkdir(exist_ok=True)
    source = ROOT / "results" / "nonlinear_interior_reversed" / "sample_00"
    history = json.loads(source.with_suffix(".json").read_text())
    checkpoint = np.load(str(source) + "_final.npz")
    amplitudes = np.load(str(source) + "_initial.npz")["central_amplitudes"]
    reference = np.load(ROOT / "results" / "full_parity_nonlinear_initial.npz")
    fields = reference["q"][0, 1:] / reference["q"][0, 1:, 0, m.nx // 2, None, None]
    initial = np.zeros_like(checkpoint["q"])
    initial[:, 1:] = amplitudes[:, 1:, None, None] * fields
    initial = tearing_projection(initial)
    q = checkpoint["q"].copy()
    elapsed = float(checkpoint["time_s"])
    lref = float(np.load(str(source) + "_initial.npz")["eigenvalues"][19])
    delta = history["metadata"]["reference_inner_width_m"] / m.result["a_m"]
    fullx = np.r_[-20 / m.k, m.x, 20 / m.k]
    volume = .5 * (fullx[2:] - fullx[:-2])
    equilibrium = -np.logaddexp(fullx, -fullx) + np.log(2.)
    current0 = -np.diff(np.diff(equilibrium) / np.diff(fullx)) / volume
    weight = np.r_[1., np.full(m.harmonics, .5)]
    wave = np.arange(m.harmonics + 1) * m.k
    scale = (m.result["rho_kg_m3"] * m.result["vA_m_s"] ** 2
             * m.result["a_m"] * 2e8 * 1e8)
    physical_volume = volume * m.result["a_m"] * 2e8 * 1e8
    radiation_scale = scale / m.ta
    temperature0 = m.result["T_K"] / m.rho
    electron_density0 = m.result["rho_kg_m3"] * m.rho / MP
    photon_lo = PLANCK * LIGHT / (8e-10)
    photon_hi = PLANCK * LIGHT / (1e-10)
    band0 = np.exp(-photon_lo / (K_B * temperature0)) - np.exp(-photon_hi / (K_B * temperature0))
    # Optically thin, pure-H 1--8 Angstrom free-free energy continuum, with fixed Gaunt factor 1.2.
    freefree0 = (6.8e-51 * K_B / PLANCK * 1.2 * electron_density0**2
                 * np.sqrt(temperature0) * band0)
    irradiance_weight = physical_volume / (4 * np.pi * astronomical_unit**2)

    def radiative_observables(state):
        field = m.to_real(state)
        pressure = field[:, 5, :]
        density_perturbation = field[:, 6, :]
        log_density = np.log1p(density_perturbation / m.rho)
        log_temperature = np.log1p(pressure / m.p) - log_density
        temperature = temperature0 * np.exp(log_temperature)
        cooling, _ = colgan_loss(temperature)
        radiative_change = m.rad / m.gm * np.expm1(
            2 * log_density + np.log(cooling / m.cooling))
        radiative_power = float(np.sum(volume * np.mean(radiative_change, axis=0))
                                * radiation_scale)
        band = np.exp(-photon_lo / (K_B * temperature)) - np.exp(-photon_hi / (K_B * temperature))
        log_freefree_ratio = (2 * log_density + .5 * log_temperature
                             + np.log(band / band0))
        freefree_excess = float(np.sum(irradiance_weight * np.mean(
            freefree0 * np.expm1(log_freefree_ratio), axis=0)))
        return radiative_power, freefree_excess

    def magnetic_energy(state):
        current = -(m.dxx @ state[:, 0, :].T).T + wave[:, None] ** 2 * state[:, 0, :]
        return float((np.sum(volume * (current0 * state[0, 0] + m.Z * state[0, 4]))
                      + .5 * np.sum(weight[:, None] * volume
                                      * (state[:, 0] * current + state[:, 4] ** 2))) * scale)

    initial_energy = [magnetic_energy(branch) for branch in initial]
    rows = []
    thresholds_J = [1e10, 2e10, 3e10]

    def record():
        energies = [magnetic_energy(branch) for branch in q]
        widths = [islands(m, branch, delta, True) for branch in q]
        emission = [radiative_observables(branch) for branch in q]
        rows.append(dict(time_s=elapsed, branches=[
            dict(name=name, magnetic_energy_J=energy,
                 released_magnetic_energy_J=initial_energy[i] - energy,
                 flux_halfwidth_over_delta10=width["flux_halfwidth_over_delta10"],
                 O_point_y_over_H=width["O_point_y_over_H"],
                 excess_bolometric_radiative_power_W=emission[i][0],
                 excess_thermal_freefree_1_8A_irradiance_W_m2=emission[i][1])
            for i, (name, energy, width) in enumerate(zip(["control", "GW"], energies, widths))]))
        return energies

    def save(dt, old):
        output = dict(source="Predetermined sample 0; epsilon=-1; common microscopic noise",
                      energy_definition="Full-domain magnetic-energy change relative to each branch at nonlinear matching; coherent guide length 1e8 m",
                      initial_magnetic_energy_J=dict(zip(["control", "GW"], initial_energy)),
                      thresholds_J=thresholds_J,
                      original_reconnection_advance_s=1432.034,
                      rows=rows)
        (stem / "history.json").write_text(json.dumps(output, indent=2))
        np.savez_compressed(stem / "checkpoint.npz", q=q, old=old, time_s=elapsed, dt=dt)

    record()
    dt = .001 / lref
    with ThreadPoolExecutor(max_workers=2) as pool:
        n = np.array(list(pool.map(m.nonlinear, q)))
        # One genuine IMEX-Euler restart step: the original checkpoint did not save q(t-dt).
        identity = eye(7 * m.nx, format="csc")
        lu = [splu(identity - dt * operator) for operator in m.L]
        next_q = np.empty_like(q)
        for j, factor in enumerate(lu):
            next_q[:, j] = factor.solve((q[:, j] + dt * n[:, j]).reshape(2, -1).T).T.reshape(2, 7, m.nx)
        del lu
        next_q = tearing_projection(next_q)
        old, q = q, next_q
        oldn, n = n, np.array(list(pool.map(m.nonlinear, q)))
        elapsed += dt * m.ta
        m.prepare_step(dt)
        stage = 0
        for step in range(1, 16001):
            if step % 20 == 0:
                record()
                released = [branch["released_magnetic_energy_J"] for branch in rows[-1]["branches"]]
                widths = [branch["flux_halfwidth_over_delta10"] for branch in rows[-1]["branches"]]
                if step % 200 == 0:
                    save(dt, old)
                    print(json.dumps(dict(step=step, wall_s=time.time() - start,
                                          time_s=elapsed, released_GJ=[v / 1e9 for v in released],
                                          widths=widths)), flush=True)
                if min(released) >= thresholds_J[-1]:
                    break
                if max(widths) > 1.2 and stage == 0:
                    target = .0005 / lref
                    m.prepare_step(target, ratio=target / dt)
                    dt = target
                    stage = 1
            next_q = tearing_projection(step_pair(m, q, old, n, oldn))
            old, q = q, next_q
            oldn, n = n, np.array(list(pool.map(m.nonlinear, q)))
            elapsed += dt * m.ta
            if m.step_ratio != 1.:
                m.prepare_step(dt)
        if step % 20 != 0:
            record()
        save(dt, old)
    print(json.dumps(dict(completed_steps=step, wall_s=time.time() - start,
                          last=rows[-1])), flush=True)


if __name__ == "__main__":
    main()
