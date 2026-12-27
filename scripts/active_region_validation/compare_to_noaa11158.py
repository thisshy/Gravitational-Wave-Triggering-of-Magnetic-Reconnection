"""Use preflare AR 11158 magnetograms to constrain a current-channel fold."""

import argparse
import json
from pathlib import Path

from astropy.io import fits
import numpy as np
from scipy.ndimage import gaussian_filter

from fetch_noaa11158 import COMPARISON, DATA, REFERENCE
from magnetic_fold import PotentialStrappingField

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "results" / "active_region_validation"
DX_M = 364e3  # Nominal projected size of the 0.03-degree cells.


def vertical_field(time):
    filename = f"{time:%Y%m%d_%H%M%S}_TAI_Bz.fits"
    data, header = fits.getdata(DATA / "magnetic" / filename, header=True)
    if header["BUNIT"] != "Mx/cm^2" or not np.isclose(header["CDELT1"], 0.03):
        raise ValueError(f"Unexpected magnetic-field units or grid in {filename}")
    return np.asarray(data, dtype=float), str(header["T_OBS"])


def fit_pil(bz_gauss, anchor_xy, crop_radius_Mm=17):
    """Fit the strong-gradient segment of the central PIL in a fixed aperture."""
    y, x = np.indices(bz_gauss.shape, dtype=float)
    dx, dy = x - anchor_xy[0], y - anchor_xy[1]
    cropped = np.hypot(dx, dy) < crop_radius_Mm * 1e6 / DX_M
    smooth = gaussian_filter(np.where(np.isfinite(bz_gauss), bz_gauss, 0), 3)
    gy, gx = np.gradient(smooth)
    loc = cropped & (abs(smooth) < 85)
    points = np.column_stack([x[loc], y[loc]])
    weights = gx[loc]**2 + gy[loc]**2
    center = np.average(points, axis=0, weights=weights)
    positions = points - center
    covariance = positions.T @ (positions * weights[:, None]) / weights.sum()
    _, basis = np.linalg.eigh(covariance)
    tangent = basis[:, -1]
    if tangent[0] < 0:
        tangent = -tangent
    return center, tangent


def active_region_fold(bz, earlier_bz, center, tangent):
    with np.load(ROOT / "results" / "coupled_flare_positive_case" / "lightcurves.npz") as reference:
        difference = reference["local_flux_GW_Wb"] - reference["local_flux_control_Wb"]
        peak_index = np.argmax(abs(difference))
        delta_flux_Wb = float(abs(difference[peak_index]))
        time_of_max_s = float(reference["local_time_s"][peak_index])

    cases = []
    outside_thin_range = []
    nominal_case = None
    for length_Mm in (24, 36, 48):
        length = length_Mm * 1e6
        field = PotentialStrappingField(bz.shape, DX_M, center, tangent, length / 2)
        amplitudes = field.coefficients(bz * 1e-4)
        for radius_Mm in (1, 2, 3):
            case = field.fold(amplitudes, radius_Mm * 1e6, length, delta_flux_Wb)
            if case is not None and (length_Mm, radius_Mm) == (36, 2):
                nominal_case = case
                hc = case["critical_height_Mm"] * 1e6
                if earlier_bz is not None:
                    previous = field.coefficients(earlier_bz * 1e-4)
                    field_previous = field.field(previous, hc) * 1e4
                    case["earlier_fixed_height_field_G"] = field_previous
                    case["relative_field_change_at_fixed_height"] = (
                        (case["external_field_G"] - field_previous) / case["external_field_G"]
                    )
                    earlier_fold = field.fold(previous, radius_Mm * 1e6, length, delta_flux_Wb)
                    if earlier_fold is None:
                        raise ValueError("No supported fold in the earlier magnetogram")
                    case["earlier_critical_height_Mm"] = earlier_fold["critical_height_Mm"]
                    case["earlier_equilibrium_linked_flux_Wb"] = earlier_fold["equilibrium_linked_flux_Wb"]
                    case["critical_linked_flux_change_Wb"] = (
                        case["equilibrium_linked_flux_Wb"] - earlier_fold["equilibrium_linked_flux_Wb"]
                    )
            if case is None:
                outside_thin_range.append(dict(channel_length_Mm=length_Mm, rope_radius_Mm=radius_Mm))
            else:
                cases.append(case)
    if nominal_case is None:
        raise ValueError("No supported fold near the nominal current-channel geometry")

    return dict(delta_flux_Wb=delta_flux_Wb, time_of_max_model_flux_s=time_of_max_s,
                nominal=nominal_case, cases=cases, outside_thin_range=outside_thin_range,
                largest_loading_rate_Wb_per_s_for_60s_shift=delta_flux_Wb / 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=float, nargs=2, default=(362., 344.), metavar=("X", "Y"),
                        help="Core PIL aperture center in zero-indexed map pixels")
    parser.add_argument("--reference-only", action="store_true",
                        help="Use only the later magnetogram and omit the field drift comparison")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    bz, header_time = vertical_field(REFERENCE)
    earlier_bz, earlier_time = (None, None) if args.reference_only else vertical_field(COMPARISON)
    center, tangent = fit_pil(bz, args.anchor)

    results = dict(anchor_xy_px=args.anchor, center_xy_px=center.tolist(), tangent_xy=tangent.tolist(),
                   nominal_spacing_m=DX_M, reference_TAI=header_time, comparison_TAI=earlier_time,
                   fold=active_region_fold(bz, earlier_bz, center, tangent))
    file = DEST / "AR11158_fold.json"
    file.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
