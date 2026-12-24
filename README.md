# When can two somatic inhibitory potentials exclude a single compartment?

Code and numerical results for the article "When can two somatic inhibitory potentials exclude a single compartment? Limits set by synaptic kinetics, release timing and noise".

Article authors: Kairong Chen, Penghui Ke, Yang Song.

Two inhibitory potentials recorded at the soma often differ in shape. This code asks when that difference is large enough to rule out a single passive compartment. It contains

* models of 206 reconstructed mouse cortical neurons and a tree solver in C, checked against NEURON,
* the contrast of Laplace transforms at three equally spaced rates and its bounds,
* a calibrated test for noisy recordings,
* the analysis of averaged inhibitory potentials from the Allen Synaptic Physiology dataset.

| Folder | Contents |
|---|---|
| `code_inputs` | How the model parameters, conductances and noise segments were made from the public data |
| `code_models` | Neuron models, contrast, bounds, noise tests, Figs. 1-6 |
| `code_recordings` | Analysis of the recorded potentials, Fig. 7 |
| `tables_models`, `tables_recordings` | All numerical results of the article as CSV files |
| `inputs` | Fitted parameters of the 206 cells, lists of cells and sweeps; the inputs that you add go here |

## Installation

Linux with gcc and Python 3.13. The results were computed with the package versions in `requirements.txt`.

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Quick start: Figs. 2-6 without further data

    cd code_models
    python3 09_figures.py ../tables_models ../figures distance meaning voltage rules noise

This takes less than a minute and needs only the tables in this repository.

## Inputs and how they were made

The original data belong to others and are not redistributed here. The scripts in `code_inputs` make everything that `code_models` needs from the public sources:

    cd code_inputs
    python3 recordings.py swc ../inputs            # reconstructions: inputs/swc/<cell>.swc
    python3 recordings.py traces ../inputs         # inputs/steps.npz and inputs/noise.npz
    python3 conductances.py article.xml supplement.docx ../inputs/conductances.csv
    INPUTS=../inputs python3 fit_cells.py ../inputs/steps.npz ../inputs/cells_refit.csv     # optional, one minute

`cell_list.csv` lists the 206 cells with the file numbers of the [Allen Cell Types Database](https://celltypes.brain-map.org), `current_steps.csv` the 1,070 sweeps with number, onset and amplitude.

**Conductances** (`conductances.csv`, columns `key,r,d1,d2,w1,w2`). One row for each of the ten connections of [Hoffmann et al. (2015)](https://doi.org/10.1093/cercor/bhv039). Each conductance is `w1 * f(t) + w2 * exp(-t / d2)`, where `f` is the difference of exponentials with rise time `r` and decay time `d1`, scaled to a peak of 1. `r`, `d1` and `d2` (ms) are in Table 2 of the article, the weights `w1` and `w2` (nS) in Supplementary Table 1. Their sum equals the published peak conductance to within 0.02 nS (rounding). The code uses a rise time of 1e-9 ms for the second component. Two kinds of input occur in the simulations: the average of the ten waveforms (peak 0.76 nS per contact), and single waveforms with their own published peaks (0.13-1.15 nS per contact, mean 0.77 nS). Tables and figures call both "0.77 nS". `x4` and `x0.1` multiply these values. The function is `template` in `cells.py`.

**Background noise** (`noise.npz`, one array per cell, segments x 200 bins of 0.5 ms, mV). Every sweep with a hyperpolarizing current step gives one segment: the 100 ms from 1.6 s after the onset of the step, which lasts 1 s. No current was injected in that window. Each segment is expressed relative to the mean of the 2 ms before it, with hyperpolarization positive. The mean over the m segments of the cell is subtracted and the rest multiplied by sqrt(m / (m - 1)), so that the variance is unbiased. There are 2 to 12 segments per cell. `06_noise.py` draws from these segments with replacement. The Gaussian noise model and `05_ceiling.py` use a covariance that is estimated from them and shrunk towards the average over all cells.

**Model parameters** (`cells.csv`, included). For each cell, all sweeps with the stimulus "Long Square", a duration above 0.8 s and an amplitude below -1 pA were averaged in 1 ms bins from the onset of the step. The sweep closest to 50 pA was held out. The others were fitted together by least squares, with weight 3 for the first 100 ms.

| Column | Meaning | How it was obtained |
|---|---|---|
| `stretch` | factor for the depth coordinates | `estimated_shrinkage_factor` in Supplementary Dataset 3 of [Gouwens et al. (2019)](https://doi.org/10.1038/s41593-019-0417-0), 1 for the four cells without a value |
| `cm` | specific capacitance, uF/cm2 | fitted within 0.8-1.1 |
| `h` | proximal HCN density, mS/cm2 | fitted within 0-0.20 |
| `leak` | leak conductance divided by the membrane capacitance at 1 uF/cm2, 1/ms | fitted within 1e-5 to 4 |
| `fit_tau`, `record_tau` | membrane time constant in the model and in the recording, ms | exponential from 10 % to 100 % of the peak of the held-out sweep |
| `passive_leak` | leak rate of the passive compartment, 1/ms | inverse time constant of one exponential fitted to the same sweeps with the same weights |

All other parameters have one value for all cells: axial resistivity 100 Ohm cm, twice the membrane area on dendrites for spines, M-type conductance 0.0675 mS/cm2, HCN reversal -45 mV, M reversal -85 mV (`base.py`, `hold.c`).

**What was checked.** `fit_cells.py` gives the values in `cells.csv` for all 206 cells (largest difference 1e-8 in `cm`, `h`, `leak` and `passive_leak`, 0.01 ms in the time constants). The windows, units and signs in `recordings.py` were tested with synthetic recordings. The database itself was read with an earlier version of this script. `r`, `d1`, `d2` and the peak conductances were compared with Table 2 of the article.

For the recorded potentials, download `synphys_r2.1_small.sqlite`, release 2.1 of the [Allen Synaptic Physiology dataset](https://portal.brain-map.org/connectivity/synaptic-physiology).

## Full computation

    cd code_models
    bash run_all.sh ../inputs ../cache ../tables_new           # several hours on two cores, about 1 GB of cache
    cd ../code_recordings
    bash run_all.sh ../inputs/synphys_r2.1_small.sqlite ../tables_new_recordings ../figures ../tables_new

`run_all.sh` lists the scripts in order. Each script starts with a description of what it computes.

## Limits on the spread R

`10_triples.py` computes the 5 % limit once for each set of rates, from all cells, both paths and all 90 pairs of waveforms together, and saves it in `triples.csv`. The mixture limit is `mixture_limit` in `base.py`. All other scripts take both limits from `limits` in `cells.py` and compare them with `above`, the recording analysis reads `triples.csv`. Neither limit is typed into a script.

## Where the numbers in the article come from

| Item | Table | Script |
|---|---|---|
| Check against NEURON | `neuron_check` | `04_neuron_check.py` |
| Fig. 1 | `example_traces`, `example_ratio` | `14_example_cell.py` |
| Fig. 2 | `locations_summary`, `locations_summary_x0.1`, `cable_by_pair`, `cable_summary`, `triples_distance` | `01_locations.py`, `08_cable.py`, `10_triples.py` |
| Fig. 3 | `ratio_needed_by_cell`, `exact_by_cell`, `onset_spread`, `triples_onset` | `03d_decay_needed.py`, `05b_exact.py`, `05c_onset_spread.py`, `10_triples.py` |
| Fig. 4 | `ws2003_slopes`, `hcn_summary`, `hcn_rates` | `02b_ws2003.py`, `02c_hcn.py`, `02e_hcn_rates.py` |
| Fig. 5, Table 1 | `swap_control`, `rise`, `intervals`, `triples`, `shape_rules` | `06h_swap_control.py`, `10b_rise.py`, `13_intervals.py`, `10_triples.py`, `03h_shape_rules.py` |
| Fig. 6, Table 1 | `recorded_in_noise`, `noise_power_summary_slow`, `ceiling_summary` | `06g_recorded_in_noise.py`, `06_noise.py`, `05_ceiling.py` |
| False exclusion for each pair of waveforms | `waveform_pairs`, `waveform_pairs_summary` | `10c_waveform_pairs.py` |
| Current at the soma alone | `soma_hold` | `02f_soma_hold.py` |
| Fig. 7 | `synapses`, `same_cell_pairs`, `repeatability`, `real_auc` | `20_real_pairs.py`, `22_real_summary.py`, `23_figure.py` |
| Choice of rates | `frequency_detection_heldout` | `06d_frequencies_in_noise.py` |
| Tables S1-S8 | `parameters_summary`, `leave_one_conductance_out`, `by_layer`, `extra_checks`, `heldout_kinetics*`, `sst_minus_pv`, `pairs_excluding_one_compartment`, `noise_calibration_*` | `03_parameters.py`, `12_extra_checks.py`, `13_intervals.py`, `06e_heldout_kinetics.py`, `20_real_pairs.py`, `06_noise.py` |
| Other numbers in the text | `text_numbers`, `driving_force`, `real_spread`, `sampling_check` | `15_text_numbers.py`, `02d_driving_force.py`, `22_real_summary.py`, `16_sampling_check.py` |

In file names and columns, "manuscript setting" is the standard setting, "manuscript triple" stands for the slow rates, `x4` for 3.1 nS per contact, and "conductance" or "recorded" for the ten published waveforms.

## License and citation

The code is released under the MIT License (`LICENSE`). `inputs/cells.csv` and the tables contain values derived from data of the Allen Institute and come with the conditions in `DATA_TERMS.md`. To cite this repository, see `CITATION.cff`.
