#!/usr/bin/env bash
# Run from any directory. Each stage reads the preceding stages' local outputs.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
workers=${WORKERS:-2}
a=active_region_validation
u=universal_response
f=figure_previews
o=observability_20261017
run() {
  local script=$1
  shift
  echo "Running $script $*"
  python -u "scripts/$script.py" "$@"
}

source_wave() {
  run report_source_scale
}
bounds() {
  source_wave
  run run_hot_radiative_modes
  run run_complementary_parity
  run run_smooth_formation
  run "$a/input_limit"
  run "$a/orientation"
  run "$a/formation_window_sensitivity"
  run "$a/background_limit"
  run "$a/plot_channel_results"
}
sensitivity() {
  for grid in 2401 3601; do
    run "$a/sensitivity_modes" --grid "$grid" --workers "$workers"
  done
  run "$a/seed_sensitivity" --workers "$workers"
}
reconnection() {
  run run_paired_timing
  run run_full_parity_timing
  run run_full_parity_nonlinear --initial-only
  run run_spatial_paired_timing
  run run_spatial_paired_timing --interior-only
  run analyze_spatial_paired_timing --interior-only
  run analyze_waveform_kernel
  run run_interior_phase_average
  run run_tearing_sector_nonlinear
  for sign in 1 -1; do
    run run_matched_linear_ensemble --interior-only --source-scale "$sign"
    run run_nonlinear_ensemble --interior-only --source-scale "$sign" --indices {0..15} --workers "$workers"
    run analyze_nonlinear_ensemble --interior-only --source-scale "$sign"
  done
  run analyze_nonlinear_polarity
  run run_selected_energy_release
  run analyze_selected_energy_release
  run coupled_flare_positive_case
  run "$f/capture_onset_snapshots"
  run "$f/make_prl_previews" --figures 1,3,4
  run "$f/make_prl_paper_figures" --figures 1,2,3,4,6,7
}
flares() {
  run "$u/run_flare_distance" --samples 16 --workers "$workers" --threads 2
  run "$u/run_flare_fold_reference"
  run "$u/run_flare_xray_reference" --samples 20000
  run "$u/calculate_flare_sensitivity"
  run "$u/calculate_flare_bounds"
  run "$u/check_flare_time_step"
  run "$u/build_flare_results"
  run "$a/arrival_ensemble" reference --workers "$workers"
  run "$a/arrival_ensemble" mhd --workers "$workers"
  run "$a/arrival_ensemble" summary
  run "$a/noisy_reference" --workers "$workers"
  run "$a/plot_channel_results"
}
catalogs() {
  run fetch_inputs catalogs
  run estimate_optimistic_smbhb_trigger_rate
  run estimate_optimistic_smbhb_one_minute
  run "$f/make_prl_paper_figures" --figures 8
  run "$a/seed_population"
}
observations() {
  run fetch_inputs goes
  run "$o/goes_timing"
  run "$o/physical_noise"
  run "$o/plot_observability"
  if [[ ${HMI_LOCAL:-0} != 1 ]]; then
    run "$a/fetch_series" --hours 48
  fi
  run "$a/compare_to_noaa11158"
  for hours in 48 24; do run "$a/observed_channel" --hours "$hours"; done
  run "$a/plot_channel_results"
  run "$a/check_channel_results"
}
figures() {
  run manuscript_revision/audit_physics_statistics
  run manuscript_revision/plot_revised_main_figures
  run "$a/plot_channel_results"
}
usage() {
  echo "Usage: bash reproduce.sh {source|bounds|sensitivity|reconnection|flares|catalogs|observations|figures|all}"
  echo "       bash reproduce.sh detectors /path/to/2510.18695v2.pdf"
}
mkdir -p results figures cache data
case ${1:-help} in
  help|-h|--help) usage ;;
  source) source_wave ;;
  bounds|sensitivity|reconnection|flares|catalogs|observations|figures) "$1" ;;
  detectors) run detectors/reference_snr "${2:?Pass the original arXiv:2510.18695v2 PDF}" ;;
  all) bounds; sensitivity; reconnection; flares; catalogs; observations; figures ;;
  *) usage >&2; exit 2 ;;
esac
