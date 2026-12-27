"""Table S2 and the illustrative high-frequency LISA extrapolations.

Pass the original arXiv:2510.18695v2 PDF as the positional argument.
Frequencies are in Hz except for band limits and ringdown fits in microhertz.
"""

import argparse

import numpy as np
import pymupdf
from scipy.fft import next_fast_len, rfft, rfftfreq
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit
from scipy.special import expit


def residual(page, scenario):
    """Read the dashed total GWB in the muAres panel of Fig. 3 or 4."""
    labels = page.get_text()
    paths = page.get_drawings()
    if len(paths) <= 308 or not all(s in labels for s in
                                    ("muAres", "Total GWB", "MBHB " + scenario)):
        raise ValueError("Unexpected foreground figure or seed population")
    frame, line = paths[156], paths[308]
    box, segments = frame["rect"], line["items"]
    if not (frame["items"][0][0] == "re" and box.contains(line["rect"])
            and line["rect"].width > 0.95 * box.width
            and line["color"] == (0, 0, 0) and len(line["dashes"].split()) >= 4
            and all(s[0] == "l" for s in segments)):
        raise ValueError("Unexpected PDF geometry for the dashed residual")
    x, y = np.array([segments[0][1]] + [s[2] for s in segments]).T
    log_f = -6 + 6 * (x - box.x0) / box.width
    log_h = -16 - 8 * (y - box.y0) / box.height
    if not np.all(np.diff(log_f) > 0) or log_f[0] > np.log10(1.1e-6) or log_f[-1] < -4:
        raise ValueError("Foreground trace does not span the integration band")
    return log_f, log_h


def planck(n):
    x = np.linspace(0, 1, n)
    with np.errstate(divide="ignore"):
        return expit(1 / (1 - x) - 1 / x)


def power_spectrum():
    import lal
    import lalsimulation as ls

    # Generate at 10^6 solar masses and scale time and strain at fixed distance.
    mass = 1e6 * lal.MTSUN_SI
    m = 5e5 * lal.MSUN_SI
    hp, hx = ls.SimInspiralChooseTDWaveform(
        m, m, 0, 0, 0, 0, 0, 0, 100e6 * lal.PC_SI, 0, 0, 0, 0, 0,
        mass / 32, .002 / mass, .002 / mass, lal.CreateDict(), ls.IMRPhenomT)
    dt = mass * 1000 / 32
    n = hp.data.length
    window = np.ones(n)
    window[:n // 10] = planck(n // 10)
    window[-60 * 32:] = planck(60 * 32)[::-1]
    size = next_fast_len(n, real=True)
    f = rfftfreq(size, dt)
    p = sum(abs(rfft(h.data.data * window, size))**2 for h in (hp, hx))
    return f, p * (dt * 1000)**2


def noise(f, detector):
    """One-sided sky-averaged PSD of a single two-channel constellation."""
    omega = 2 * np.pi * f
    if detector == "muAres":  # Perego et al., Eq. (1), Table I
        acc = 5.13e-53 * (1 + (2e-6 / f)**2)
        return 10 / 3 * (acc / omega**4 + 1.7e-44) * (1 + (f / 1.5e-4)**2)
    if detector == "LISA":  # Robson et al., Eq. (13)
        arm = 2.5e9
        optical = (15e-12)**2 * (1 + (.002 / f)**4)
        acc = (3e-15)**2 * (1 + (.0004 / f)**2) * (1 + (f / .008)**4)
        fg = 0
    elif detector == "eASTROD-GW":  # Wang et al., Eqs. (15), (16), (23)
        arm = 2.6e11
        optical = (1040e-12)**2 * (1 + (.0002 / f)**4)
        acc = (3e-15)**2 * (1 + (.0001 / f)**2)
        coeff = [-180.460, -145.710, -56.2753, -9.80524, -.64482]
        fg = 10**np.polynomial.polynomial.polyval(np.log10(f), coeff)
    else:
        raise ValueError(detector)
    x = omega * arm / 299792458
    link = optical + 2 * (1 + np.cos(x)**2) * acc / omega**4
    return 10 * (1 + .6 * x**2) * link / (3 * arm**2) + fg


def tail(model):
    """Extrapolate the smooth amplitude outside the calibrated model range."""
    import lal
    import lalsimulation as ls

    m = 5e5 * lal.MSUN_SI
    hp, hx = ls.SimInspiralChooseFDWaveform(
        m, m, 0, 0, 0, 0, 0, 0, 100e6 * lal.PC_SI, 0, 0, 0, 0, 0,
        1e-6, .001, .04, .001, lal.CreateDict(), getattr(ls, model))
    # Mass rescaling in frequency space adds a second factor of 1000.
    x = np.arange(19000, 39001)
    amp = np.hypot(abs(hp.data.data[x]), abs(hx.data.data[x])) * 1e6

    def log_amp(u, c, center, width, decay, alpha):
        offset = u - center
        return c - alpha * np.log(u) - np.log(offset**2 + width**2) - decay * offset

    params, _ = curve_fit(log_amp, x / 1000, np.log(amp), p0=(-12, 18, 4, .2, 1))
    u = np.linspace(100, 300, 20001)
    f = u * 1e-6
    return np.sqrt(4 * trapezoid(np.exp(2 * log_amp(u, *params)) / noise(f, "LISA"), f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", help="Perego et al., arXiv:2510.18695v2")
    args = parser.parse_args()
    with pymupdf.open(args.pdf) as doc:
        if "2510.18695v2" not in doc[0].get_text():
            parser.error("Expected the original arXiv:2510.18695v2 PDF")
        traces = {"HS": residual(doc[7], "HS"), "LS": residual(doc[8], "LS")}
    freq, power = power_spectrum()
    print("Detector   Foreground  f_min [uHz]   RMS SNR for f_max = 30, 40, 60 uHz")
    for detector, fg, low in [
        ("LISA", "-", 20), ("LISA", "-", 10), ("muAres", "-", 1.1),
        ("muAres", "HS", 1.1), ("muAres", "LS", 1.1), ("eASTROD-GW", "Galactic", 10)
    ]:
        values = []
        for high in (30, 40, 60):
            a, b = low * 1e-6, high * 1e-6
            f = np.r_[a, freq[(freq > a) & (freq < b)], b]
            psd = noise(f, detector)
            if fg in traces:
                psd += 10**(2 * np.interp(np.log10(f), *traces[fg])) / f
            values.append(np.sqrt(4 * trapezoid(np.interp(f, freq, power) / psd, f)))
        print(f"{detector:11}{fg:12}{low:8g}", *(f"{v:15.9g}" for v in values))
    print("Illustrative LISA RMS SNR, 100-300 uHz (extrapolated)")
    for model in ("IMRPhenomD", "IMRPhenomXAS"):
        print(model, f"{tail(model):.6g}")


if __name__ == "__main__":
    main()
