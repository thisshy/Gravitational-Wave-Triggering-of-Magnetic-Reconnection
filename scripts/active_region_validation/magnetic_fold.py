"""Straight-current fold constrained by the potential field over the core PIL."""

import numpy as np
from scipy.constants import mu_0
from scipy.optimize import brentq
from scipy.signal.windows import tukey


class PotentialStrappingField:
    """Half-space potential field averaged along a finite segment of the PIL."""

    def __init__(self, shape, dx, center_xy_px, tangent, half_length_m, pad_factor=2):
        ny, nx = shape
        n = pad_factor * max(shape)
        self.shape = (n, n)
        oy, ox = (n - ny) // 2, (n - nx) // 2
        self.sl = (slice(oy, oy + ny), slice(ox, ox + nx))
        self.window = tukey(ny, 0.15)[:, None] * tukey(nx, 0.15)[None, :]

        # Real-space weights for a line average with bilinear sampling.
        s = np.linspace(-half_length_m, half_length_m, 129) / dx
        x, y = np.asarray(center_xy_px)[:, None] + tangent[:, None] * s
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        if ix.min() < 0 or ix.max() >= nx - 1 or iy.min() < 0 or iy.max() >= ny - 1:
            raise ValueError("Current-channel segment extends outside the magnetogram")
        fx, fy = x - ix, y - iy
        mask = np.zeros(self.shape)
        weights = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
        for (dx_px, dy_px), weight in zip(((0, 0), (1, 0), (0, 1), (1, 1)), weights):
            np.add.at(mask, (oy + iy + dy_px, ox + ix + dx_px), weight / len(s))

        # A square uniform FFT grid lets us group identical radial wave numbers.
        k_index = np.rint(np.fft.fftfreq(n) * n).astype(np.int32)
        kx, ky = k_index[None, :], k_index[:, None]
        shell_index = kx**2 + ky**2
        shell, self.shell_map = np.unique(shell_index, return_inverse=True)
        self.shell_map = self.shell_map.ravel()
        radius = np.sqrt(shell)
        self.k = 2 * np.pi * radius[1:] / (dx * n)
        normal = np.array([-tangent[1], tangent[0]])
        dot = normal[0] * kx + normal[1] * ky
        denominator = np.sqrt(shell_index)
        denominator[0, 0] = 1
        self.spectral_weight = -1j * dot / denominator * np.fft.fft2(mask).conj() / n**2

    def coefficients(self, bz_tesla):
        padded = np.zeros(self.shape)
        padded[self.sl] = np.where(np.isfinite(bz_tesla), bz_tesla, 0.) * self.window
        weighted = (np.fft.fft2(padded) * self.spectral_weight).real
        amplitudes = np.bincount(self.shell_map, weights=weighted.ravel())[1:]
        return amplitudes if self.field(amplitudes, 10e6) > 0 else -amplitudes

    def field(self, amplitudes, height_m):
        return np.dot(amplitudes, np.exp(-self.k * height_m))

    def field_gradient(self, amplitudes, height_m):
        return -np.dot(self.k * amplitudes, np.exp(-self.k * height_m))

    def integrated_field(self, amplitudes, height_m):
        return np.dot(amplitudes, -np.expm1(-self.k * height_m) / self.k)

    def fold(self, amplitudes, rope_radius_m, channel_length_m, delta_flux_Wb):
        """First stable-branch termination with fixed radius and linked flux."""

        def flux_slope(height):
            field = self.field(amplitudes, height)
            gradient = self.field_gradient(amplitudes, height)
            log_geometry = np.log(2 * height / rope_radius_m)
            return field + 2 * log_geometry * (field + height * gradient)

        heights = np.geomspace(4 * rope_radius_m, 85e6, 65)
        slope = np.array([flux_slope(h) for h in heights])
        candidates = np.flatnonzero((slope[:-1] > 0) & (slope[1:] < 0))
        if len(candidates) == 0:
            return None
        index = candidates[0]
        hc = brentq(flux_slope, heights[index], heights[index + 1], xtol=0.01)
        field = self.field(amplitudes, hc)
        if field <= 0:
            return None

        current_A = 4 * np.pi * hc * field / mu_0
        inductance_H = mu_0 * channel_length_m * np.log(2 * hc / rope_radius_m) / (2 * np.pi)
        self_flux_Wb = inductance_H * current_A
        fold_flux_Wb = self_flux_Wb - channel_length_m * self.integrated_field(amplitudes, hc)
        delta_current_A = delta_flux_Wb / inductance_H
        force_per_length = current_A * field
        delta_force_per_length = (field * delta_current_A
                                  + mu_0 * delta_current_A**2 / (4 * np.pi * hc))
        ratio = delta_flux_Wb / self_flux_Wb
        return dict(
            channel_length_Mm=channel_length_m / 1e6, rope_radius_Mm=rope_radius_m / 1e6,
            critical_height_Mm=hc / 1e6, external_field_G=field * 1e4,
            decay_index=-hc * self.field_gradient(amplitudes, hc) / field, current_A=current_A,
            inductance_H=inductance_H, self_flux_Wb=self_flux_Wb, equilibrium_linked_flux_Wb=fold_flux_Wb,
            force_per_length_N_per_m=force_per_length, incremental_force_N_per_m=delta_force_per_length,
            fractional_current_change=ratio, fractional_force_change=ratio * (1 + ratio),
        )
