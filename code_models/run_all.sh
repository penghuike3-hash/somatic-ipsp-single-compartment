#!/bin/bash
# Runs everything in order (several hours on two cores). Usage: bash run_all.sh INPUTS CACHE TABLES
# Needs Python 3 with numpy, scipy, pandas, matplotlib and neuron 9.0, and gcc. See README.md for the inputs.
set -e
cd "$(dirname "$0")"; mkdir -p "$2" "$3"; export INPUTS=$(realpath "$1") CACHE=$(realpath "$2") OUT=$(realpath "$3")
gcc -O3 -march=native -shared -fPIC -o hold.so hold.c -lm
(cd mod && nrnivmodl)
run() { echo "$*  $(date +%T)"; python3 "$@"; }
for job in 00_check_solver 01_locations "01_locations 0.1" "01_locations 4" 02b_ws2003 02c_hcn 03_parameters 03b_trials 03d_decay_needed 03e_recorded_kinetics 03h_shape_rules "03h_shape_rules 4" \
  04_neuron_check 05_ceiling 05b_exact 05c_onset_spread 02d_driving_force 08_cable 10_triples 10b_rise 10c_waveform_pairs 02e_hcn_rates 02f_soma_hold 12_extra_checks 14_example_cell 15_text_numbers 16_sampling_check \
  06d_frequencies_in_noise 06e_heldout_kinetics "06e_heldout_kinetics 4" 06h_swap_control; do
  set -- $job; run "$1.py" ${2:-}
done
# Bound-based test. The critical value is the largest of both calibrations
TRIPLE=0.06,0.14 run 06_noise.py calibrate
TRIPLE=0.2,0.2 run 06_noise.py calibrate
run 06g_recorded_in_noise.py
TRIPLE=0.06,0.14 run 06_noise.py neurons
run 13_intervals.py
EXAMPLE="$CACHE/example.npz" run 09_figures.py "$OUT" "$OUT/../figures"
