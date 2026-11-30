# delays v3
The pipeline was developed during my first author work "Time domain astrophysics with transient sources. 
Delay estimate via Cross Correlation Function techniques". If you are using this pipeline for
scientific purposes please cite my work as:
@article{Leone_2025,
   title={Time domain astrophysics with transient sources: Delay estimate via Cross Correlation Function techniques},
   volume={701},
   ISSN={1432-0746},
   url={http://dx.doi.org/10.1051/0004-6361/202453054},
   DOI={10.1051/0004-6361/202453054},
   journal={Astronomy &amp; Astrophysics},
   publisher={EDP Sciences},
   author={Leone, W. and Burderi, L. and di Salvo, T. and Anitra, A. and Sanna, A. and Riggio, 
   A. and Iaria, R. and Fiore, F. and Longo, F. and Ďuríšková, M. and Tsvetkova, A. and Maraventano, C. and Miceli, C.},
   year={2025},
   month=Sept, pages={A50} }

Time lags and variability time scales from photon event files of high-energy
instruments (Fermi/GBM and LAT, INTEGRAL, Insight-HXMT, XMM-Newton, NICER, NuSTAR, ...),
for transients (GRBs) and persistent sources. It reads FITS event files directly and
estimates lags between energy bands, or auto-correlations of a single band, with adaptive
N-photon light curves, the cross-correlation function (CCF), a Gaussian fit of the CCF peak
and Monte Carlo errors (MDP/DP). It replaces the earlier scripts
`fits_data_estractor_v1.py`, `Monte_carlo_correlator_v2.py` and `ToAs_autocab.py`, with the
same method.

* **[Tutorial](TUTORIAL.md)**: a complete analysis on the example data, step by step.
* **[Manual](manual/main.pdf)**: method, every option, output files (LaTeX source in
  `manual/main.tex`).
* **License**: [MIT](LICENSE).

## Requirements

Python 3 with numpy, scipy, astropy and matplotlib; scikit-learn for `--fit learned` and
pandas only to retrain the learned model. Nothing to install: run the scripts from the root
of the repository.

```bash
pip install -r requirements.txt
python3 run_delays.py --help
```

## What it does

| `--mode`      | result                                                           |
|---------------|------------------------------------------------------------------|
| `simple`      | one lag between two fixed bands (`--band-a`, `--band-b`)         |
| `energy`      | lag of each band (`--bands`) relative to a reference             |
| `time`        | lag between two bands as a function of time (`--tstep` and/or GTIs) |
| `energy-time` | both: lag(E, t), with a 2D map                                   |
| `autocorr`    | formerly `ToAs_autocab`: a single band (`--band-a`) split at every iteration into two disjoint halves correlated with each other; lag ~ 0 and variability |

**Variability: only when A and B are the same band** (auto-correlation, spatial delays),
unless asked with `--variability`. Between different bands the CCF width mixes the shapes of
two different light curves, so by default only the lag is computed. When variability is
estimated, every Monte Carlo realization saves both the lag (centre μ of the Gaussian fitted
to the CCF) and its width σ_CCF, from the same fit and in the same window, as in the old
`_autodelay` / `_variability` files; the minimal variability time scale of the light curves
(`minimal_time_scale`, columns `t_var_a`/`t_var_b`) is saved too.

σ_CCF is kept only where it is measurable: between one grid step (`res`) and the fit
half-width. Narrower, the Gaussian is a single point; wider, only the top of the peak is
inside the window and the width is unconstrained. The fraction kept is `var_frac_resolved`;
below 50% the run prints a warning. The MC distributions of lags and σ_CCF use all the
(resolved) realizations: no interval is selected by default. A main population is
selected only when one bin of the histogram of all values (full range, Sturges binning)
holds more counts than all the other bins together: that bin is then plotted with finer
bins (inset with all values) and the values outside it, if at least 10%, are reported as
a secondary population (`mc2_*`, `var2_*`: median, 16-84% range, fraction).
Since the σ_CCF distribution is asymmetric, it is fitted (maximum likelihood) with an
asymmetric two-piece Gaussian and quoted as peak with lower and upper 1σ errors
(`var_peak`, `var_err_lo`, `var_err_hi`; summary columns `sigma_CCF`, `err_lo`, `err_hi`);
`var_mean`/`var_sigma` keep the plain mean and standard deviation.

**Fit window** (`--fit`):

* `auto`: 50 (MDP) / 100 (DP) pilot runs, centre = mean of the CCF maxima, half-width
  = 2σ of their distribution. Fine for the lag; for bright sources it is narrower than the
  peak and σ_CCF is not reliable.
* `ml`: machine-learning recognition of the main peak (`delays/peakml.py`). The mean CCF of
  the pilot runs is smoothed (automatic scale or `--ccf-smooth`), the broad envelope is
  removed, and a Gaussian mixture (EM, number of components chosen by BIC) separates the main
  peak from the side lobes. The peak is the highest component containing the median of the
  pilot maxima; the window extends to the first local minimum (between 2σ and 4σ of the
  component). **Default when A and B are the same band** (autocorrelation, spatial delays).
* `manual`: **interactive**. For each analysis a plot opens with the light curves, mean CCF,
  smoothed curve and the peak proposed by ML; then you type the centre and fit width
  (Enter = proposed value). Without a display the plot is saved in `manual_preview/`.
* `maximum`: lag of the CCF maximum, no fit.
* `learned` (auto-correlations only): N photons/bin, CCF resolution and fit width predicted
  by gradient-boosting models trained on ~160 GRB auto-correlations tuned by hand
  (`delays/learned.py`, model in `delays/models/learned_fit.pkl`). `--nbin` / `--res` given
  on the command line take precedence. In grouped (per-GRB) cross-validation the predicted
  fit width is within a factor 2 of the hand-chosen one in 62% of the analyses and within a
  factor 3 in 83% (current ML window: 14% and 26%); N is within a factor 2 in 64%; the
  resolution hits the hand-chosen power of ten in 65% (never off by more than one).
* In auto-correlations the window is always centred on 0, in every mode.

Retraining (`ml_train/`): `build_index.py` collects the hand-tuned `*_MDP_autodelay*.txt`
analyses (no `no_sim_split`, no `archive`/`old_version`), `build_dataset.py` computes the
features from the saved photon lists (the two `splitted..._t0=abs` halves, which are in the
time system of the FITS files, while some full lists are shifted by +0.5 s; a random 50% of
the photons for the `0.5n...` analyses, made with half of the photons), `train.py` cross-validates and saves the model.

**Spatial delays** = `simple` or `time` with `--files-a` and `--files-b` (two detectors) and
the same band: you get lag and variability.

| `--source`    | windows                                                           |
|---------------|-------------------------------------------------------------------|
| `transient`   | core `[--tstart, --tstop]` (e.g. T90), light curve on `[Tstart − T, Tstop + T]`; with `--tstep` each sub-window has its own T before and after (`--pad-factor`, default 1). If the data do not cover the padding, the missing part is filled with simulated background. |
| `persistent`  | correlation **only within the GTIs** common to both series (optionally restricted to `[--tstart, --tstop]` and split into `--tstep` chunks). With `--gti-bkg`, simulated background is added T before and T after each window. |

With several windows (GTIs or Tstep) you always get the lag per window **and** the weighted
mean (1/σ²) with χ², useful for the `simple` and `energy` modes on persistent sources.

**Sign convention** (as in `explain_delay`): `lag > 0` means band A lags behind B.

## Example data

`examples/` contains three GRBs from the hand-analysed library, one per instrument, with
event files trimmed around the burst (27 MB): GRB 110112A (INTEGRAL/IBAS), GRB 140508A
(Fermi/GBM) and GRB 210112A (Insight-HXMT/HE). Each has a JSON configuration with the
parameters of the hand-made analysis and `reference.json` lists the hand-made choices and
results. See `examples/README.md` and the manual for the equivalent full commands.
The [tutorial](TUTORIAL.md) also uses them for a lag between two energy bands, an
injected-lag test (`examples/run_injection_test.py`), a time-resolved lag and a 2D
lag map (energy × time) on the HXMT burst.

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json --fit learned --outdir products_v3/examples/GRB140508A
python3 examples/run_examples.py --fit learned
```

## Instruments

Recognised from `TELESCOP`/`INSTRUME`: Fermi GBM (PHA + EBOUNDS), LAT and LLE (ENERGY in MeV),
XMM-Newton, NICER, NuSTAR, Swift/XRT, Insight-HXMT, IXPE, eROSITA, Suzaku/XIS, Chandra,
INTEGRAL/IBAS, HERMES, and any file with an `ENERGY` column or `PI/PHA` + `EBOUNDS`.
For other instruments: `--pi-gain`/`--pi-offset` or `--energy-column`.
The HXMT ME/LE calibrations in `delays/io.py` are nominal and need to be verified.

* several files per series are merged (e.g. several NaI): `--files-a n3.fit n4.fit`;
* files from different missions are brought to the same time system via `MJDREF`;
* `t0` = `TRIGTIME` (searched in A and B), otherwise the start of the first GTI, or `--t0`;
* `--t0-file F`: takes `TRIGTIME` from another file (e.g. the GBM one for an HXMT burst) and
  converts it to A's time system via `MJDREF`;
* transients without `--tstart/--tstop`: the T90 is read from `GRB_params_data.txt`
  (a file with this name next to the data or in the cwd, otherwise the Fermi/GBM burst
  catalogue shipped in `delays/data/`; or `--t90-catalog`),
  for the GRB named in the `OBJECT` keyword or in `bnYYMMDDfff` of the file name (or `--grb`);
* regions: `--region RA,DEC,R` (degrees, LAT/LLE), `--region-xy X,Y,R` (pixels); applied
  only to files that have those columns;
* XMM: if `STDGTIxx` extensions are present, the one of the CCD containing the source is used;
* `.txt` files with one column of ToAs are still accepted.

## Examples

```bash
# GRB, single GBM lag, T90 from the catalogue
python run_delays.py --files-a fits_data/glg_tte_n1_bn090902462_v00.fit \
  --grb 090902462 \
  --mode simple --band-a 100-900keV --band-b 8-50keV

# GRB, lag-energy spectrum relative to the complement
python run_delays.py --files-a fits_data/glg_tte_n1_bn090902462_v00.fit \
  --grb 090902462 \
  --mode energy --bands 8-20 20-50 50-100 100-300 300-900 --jobs 6

# GRB, LAT vs GBM, time-resolved
python run_delays.py --files-a fits_data/FERMI_LAT_bn090902_nLAT_EV.fits \
  --files-b fits_data/glg_tte_n1_bn090902462_v00.fit --region 264.94,27.32,10 \
  --tstart 0 --tstop 25 --tstep 5 --mode time --band-a 100-100000MeV --band-b 8-900keV

# Autocorrelation (formerly ToAs_autocab), time-resolved variability
python run_delays.py --files-a fits_data/glg_tte_n1_bn090902462_v00.fit \
  --mode autocorr --band-a 8-900keV --tstart 0 --tstop 25 --tstep 5

# Spatial delays: two detectors, same band
python run_delays.py --files-a n3.fit --files-b n4.fit --tstart 0 --tstop 10 \
  --band-a 8-900keV --band-b 8-900keV

# Persistent XMM: lag-energy within the GTIs
python run_delays.py --files-a pn.evt --source persistent --mode energy \
  --bands 0.3-0.7 0.7-1.2 1.2-2 2-4 4-10 --region-xy 25000,25000,600 --res 5 --max-lag 1500

# Persistent: lag(E, t) in 9 ks chunks within the GTIs, with background before/after
python run_delays.py --files-a pn.evt --source persistent --mode energy-time \
  --bands 0.3-0.6 1-1.5 1.5-2.5 3-10 --ref-band 0.6-1keV --tstep 9000 --gti-bkg --res 5
```

Options can also be put in a JSON file (`--config run.json`, keys with `_`).

## Output (`--outdir`, default `products_v3/<file>_<mode>/`)

* `lags.csv`: one row per (window, band) with lag, error, lag on the data, N photons,
  N/bin, resolution, procedure, fit window, variability scales, ...;
* `summary.txt`: final lag and σ_CCF per band pair (weighted mean if several windows) and
  minimal variability scale;
* `mc_lags/*_delay.txt` and `mc_lags/*_variability.txt`: Monte Carlo distributions of lag and
  σ_CCF (with original-style headers);
* `pairs/*.pdf`: light curves, CCF with fit window, MC histograms of lag and σ_CCF for each
  analysis (automatic up to 30 analyses, `--plots all` to force it);
* `lag_vs_time.pdf`, `variability_vs_time.pdf`, `lag_vs_energy*.pdf`,
  `variability_vs_energy.pdf`, `lag_map_time_energy.pdf`;
* `run_info.json`: all options used, to reproduce the run.

## Method choices worth knowing

* **Light curve**: `delays/lightcurve.py` reproduces `rate_evaluation` exactly
  (checked on 300 random cases in `tests/test_equivalence.py`). The tail correction is
  applied only to transients: on a GTI segment it would alter real data.
* **CCF** (`--ccf`): `classic` is the original CCF (circular FFT, no mean subtraction,
  |CCF|). `pearson` subtracts the mean, uses zero-padding and normalises to Pearson.
  With `auto`, `classic` is used for transients and `pearson` for persistent sources: for a
  persistent source the non-mean-subtracted CCF has a triangular baseline centred at 0 that
  pulls the fit towards zero lag (in synthetic tests: 45 s instead of 222 s).
  For GRBs too, `pearson` is more robust when the band is weak relative to the background
  (GRB 090902B, 300–900 keV: `classic` −1.31 ± 0.13 s, `pearson` −0.012 ± 0.011 s;
  in the other bands the two agree within 1σ).
* **DP simulation**: same Poisson process as `SUBTOA`, but vectorised (much faster).
* **Defaults**: N/bin = min(10, ceil(n/10)) as before; `res` = window duration / 4096
  (never below the instrument's `TIMEDEL`); `max_lag` = core duration; 1000 simulations.
* **Not ported**: QG delay computation and band selection from QG folders, coherence,
  hardness ratio and the `lc` mode (light curves from `.dat` files): to be reintegrated
  if needed.

## Tests

```bash
python tests/test_equivalence.py              # light curve = original, CCF sign, simulation
python tests/make_synthetic.py /tmp/synth     # synthetic FITS with known lags
```
