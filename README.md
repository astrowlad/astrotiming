<p align="center">
  <img src="logo.jpg" alt="AstroTiming Logo" width="300">
</p>

<h1 align="center">AstroTiming</h1>

<p align="center">
  Time-Domain Astrophysics Toolkit
</p>

# delays v3

## Scientific Citation and Collaboration

If you use astrotiming, its algorithms, or any part of its
methodology in your scientific research, please acknowledge
its use and cite the associated scientific publications
listed in the CITATION.cff file.

Researchers using this pipeline are also encouraged to
contact the author for potential scientific collaborations.
I would be happy to contribute to the data analysis,
methodological implementation, and scientific interpretation
of the results obtained with the pipeline, with the
possibility of participating as a co-author in the resulting
scientific publications, where appropriate.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24785143.svg)](https://doi.org/10.5281/zenodo.24785143)

Time lags and variability time scales from photon event files of high-energy instruments
(Fermi/GBM and LAT, INTEGRAL, Insight-HXMT, XMM-Newton, NICER, NuSTAR, Swift/XRT, ...), for
gamma-ray bursts and persistent sources.

The package reads FITS event files directly, builds adaptive light curves (N photons per bin),
cross-correlates them (CCF), fits a Gaussian to the CCF peak and gets the errors from Monte Carlo
realizations. It measures

* the **lag** between two energy bands, as a function of energy and/or time;
* the **auto-calibration** of one band: its photons are split at random into two independent
  halves, which are cross-correlated. The lag must be zero; the width of the CCF peak, σ_CCF, is
  the variability time scale; and whether a common peak appears at all tells **whether a burst or
  a structure is really present in the data** (see below);
* the **burst window and T90** with a Poisson trigger on the adaptive light curve
  (`run_trigger.py`).

Where to go next:

| | |
|---|---|
| **[Tutorial](TUTORIAL.md)** | a complete analysis on the example data, step by step: start here |
| **[Manual](manual/Manual.pdf)** | the method, every option, every output file (source `manual/main.tex`) |
| **[Examples](examples/README.md)** | the four bursts shipped with the package and their hand-made analyses |
| **[License](LICENSE)** | MIT; how to cite: [CITATION.cff](CITATION.cff), DOI [10.5281/zenodo.24785143](https://doi.org/10.5281/zenodo.24785143) (all versions; each release has its own DOI on Zenodo) |

## Install

Python 3 with numpy, scipy, astropy, matplotlib and scikit-learn (pandas only to retrain the
learned models). Nothing to build: the scripts are run from the root of the repository.

```bash
git clone <repository-url> delays
cd delays
pip install -r requirements.txt
```

## Quick start (about 3 minutes, on the data in `examples/`)

1. Auto-calibration of a short GRB (GRB 090510A, Fermi/GBM): N photons per bin, CCF resolution and
   fit window are chosen by the model trained on short bursts analysed by hand.

   ```bash
   python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --fit learned --seed 1 --outdir products_v3/quickstart/GRB090510A
   ```

   Open `products_v3/quickstart/GRB090510A/report.txt` (counts, background, S/N, lag, σ_CCF) and
   the diagnostic plot in `pairs/`.

2. Spectral lag between a hard and a soft band of a long GRB (GRB 140508A):

   ```bash
   python3 run_delays.py --config examples/configs/GRB140508A_GBM.json --mode simple --band-a 100-1000keV --band-b 10-50keV --nbin 60 --res 0.001 --seed 1 --outdir products_v3/quickstart/GRB140508A_lag
   ```

   `lag > 0` means that band A arrives after band B: here the hard photons arrive about 0.1 s
   first.

3. Find the burst and its T90 without any catalogue:

   ```bash
   python3 run_trigger.py --files examples/data/GRB090510A_GBM/glg_tte_n6_bn090510016_v00_trim.fits --band 50-300keV --sigma 3 --yes --outdir products_v3/quickstart/trigger
   ```

Every command prints what it does and where it writes. `python3 run_delays.py --help` lists every
option with its default.

## What you can do

| task | how | tutorial |
|---|---|---|
| auto-calibration (variability, σ_CCF) of a burst | `--mode autocorr --band-a 10-1000keV` | [2](TUTORIAL.md#2-a-first-run-grb-140508a-fermigbm) |
| check whether a burst / structure is real | the same, on the burst and on background | [6](TUTORIAL.md#6-is-the-structure-real-the-auto-calibration-test) |
| lag between two bands | `--mode simple --band-a … --band-b …` | [9](TUTORIAL.md#9-lag-between-two-energy-bands) |
| lag–energy spectrum | `--mode energy --bands …` (reference: the complement) | [12](TUTORIAL.md#12-lagenergy-spectrum-and-2d-lag-map-insight-hxmt) |
| lag vs time, 2D map lag(E, t) | `--mode time` / `energy-time` with `--tstep` | [11](TUTORIAL.md#11-time-resolved-lag-insight-hxmt), [12](TUTORIAL.md#12-lagenergy-spectrum-and-2d-lag-map-insight-hxmt) |
| choose N, fit window, core window by hand on a live preview | `--nbin manual --fit manual --tstart manual --tstop manual` | [5](TUTORIAL.md#5-choosing-the-parameters-by-hand) |
| let a model choose them (short and long GRBs) | `--fit learned` | [2](TUTORIAL.md#2-a-first-run-grb-140508a-fermigbm), [4](TUTORIAL.md#4-a-short-grb-grb-090510a) |
| test the method on a known delay | `tests/inject_delay.py`, `examples/run_injection_test.py` | [10](TUTORIAL.md#10-injected-lags-does-the-package-recover-a-known-delay) |
| find the burst and its T90 | `run_trigger.py`, or `--t90-source trigger` in `run_delays.py` | [13](TUTORIAL.md#13-finding-the-burst-run_triggerpy) |
| many bursts in one go | `run_batch.py FOLDER [options]` | [14](TUTORIAL.md#14-many-bursts-run_batchpy) |
| two detectors / two instruments | `--files-a … --files-b …` | [manual](manual/Manual.pdf) |
| persistent sources (GTIs, XMM, NICER, ...) | `--source persistent` | [15](TUTORIAL.md#15-your-own-data), [manual](manual/Manual.pdf) |

## Is the structure real? The auto-calibration test

In an auto-calibration the photons of one band are split at random into two disjoint halves at
every Monte Carlo realization. The two halves are independent Poisson samples of the same light
curve: they share its time structure but not its noise. Their CCF therefore has a peak at zero lag
**only if a common structure (a burst, a pulse) is present**; background alone gives a CCF whose
"peak" is indistinguishable from its fluctuations. The run shows it directly:

| | burst present | background only |
|---|---|---|
| mean CCF of the halves (plot, 2nd panel) | one clear central peak | no peak above the fluctuations |
| Monte Carlo lags | concentrated: lag error ≪ fit half-width / √3 | spread over the whole fit window: lag error ≈ fit half-width / √3 (uniform) |
| Monte Carlo σ_CCF | narrow distribution (spread ~10%) | broad, across the whole measurable range (spread ≳ 50%) |
| valid realizations | all | some without a peak inside the window |

On GRB 090510A (example data, N = 10, fit half-width 0.05 s) the burst gives a lag error of
0.0027 s (0.09 × 0.05/√3) and a σ_CCF spread of 10%; an interval of background of the same
duration, 20 s before the trigger, gives 0.022 s (0.78 × 0.05/√3), a spread of 55%, and 8% of
the realizations without a peak in the window. The same test applied to a
sub-window (`--tstart/--tstop`, or `--tstep`) tells whether a single pulse is real. Tutorial,
[section 6](TUTORIAL.md#6-is-the-structure-real-the-auto-calibration-test).

## How the results are summarised

* **Lag**: the Monte Carlo lags are fitted with a **symmetric Gaussian**; if the
  Kolmogorov–Smirnov test accepts it (p > `--ks-p`, default 0.01), lag = its centre and error =
  its σ. Otherwise the dominant histogram bin, or all values, give mean ± standard deviation.
* **σ_CCF**: its distribution is asymmetric (bounded below), so the same rule is applied with an
  **asymmetric (two-piece) Gaussian**: peak with lower and upper errors. `--sigma-dist logsplit`
  fits it in log σ (long right tails), `splitconst` adds a constant for realizations whose fit did
  not follow the peak.
* σ_CCF is kept only where it is measurable, between one CCF step and the fit half-width
  (`var_frac_resolved` = fraction kept).
* The report says which estimator was used and the KS p-value; the diagnostic plot shows both
  histograms with the fitted curves.

## Inputs

* **Instruments** recognised from `TELESCOP`/`INSTRUME`: Fermi GBM (PHA + EBOUNDS), LAT and LLE,
  XMM-Newton, NICER, NuSTAR, Swift/XRT, Insight-HXMT, IXPE, eROSITA, Suzaku/XIS, Chandra,
  INTEGRAL/IBAS, HERMES, GRID, and any file with an `ENERGY` column or `PI/PHA` + `EBOUNDS`
  (`--pi-gain`/`--pi-offset` or `--energy-column` otherwise). Binned light curves (FITS `TIME` +
  `COUNTS`/`RATE`, or ASCII with `--binned`) are turned into pseudo-photons.
* **Several files** per series are merged: `--files-a n3.fits n4.fits n7.fits` (several NaI).
* **t0** = `TRIGTIME` of the files, or `--t0` (MET or UTC date), or `--t0-file` (trigger of another
  instrument, converted via `MJDREF`).
* **Core window** of a transient: `--tstart/--tstop` (s from t0); without them, the T90 of the
  Fermi/GBM catalogue shipped in `delays/data/` (GRB named in the header or in `bnYYMMDDfff` of the
  file name), or the T90 measured by the trigger (`--t90-source trigger`), or chosen by hand
  (`--tstart manual --tstop manual`). The light curve covers `[tstart − f·T, tstop + f·T]`
  (`--pad-factor f`).
* Options can be stored in a JSON file (`--config run.json`); command-line options take
  precedence. Paths in the file are relative to the file.

## Outputs

Without `--outdir`: `products_v3/<data folder>/<object>/<mode>_<bands>/` (`--tag` keeps variants).

| file | content |
|---|---|
| `report.txt`, `report.json` | counts in the core, background (linear fit), net counts and S/N; lag and σ_CCF with the estimator used |
| `report_lightcurve.png` | light curve with core, background intervals and fit |
| `summary.txt` | final lag and σ_CCF (weighted mean over windows), minimum variability time scale |
| `lags.csv` | every number, one row per window and band pair |
| `mc_lags/*_delay.txt`, `*_variability.txt` | the Monte Carlo lags and σ_CCF values |
| `pairs/*.pdf` | diagnostic plot: light curves, CCF and fit window, Monte Carlo histograms |
| `lag_vs_time.pdf`, `lag_vs_energy*.pdf`, `lag_map_time_energy.pdf` | when there are several windows / bands |
| `manual_preview/*.png` | the previews of the manual choices |
| `run_info.json` | every option used, to reproduce the run |

`run_batch.py` adds `batch_summary.csv` (one row per burst) and `batch_log.txt`.

## Tests

```bash
python3 -m pytest tests/
```

`test_equivalence.py` (light curves, CCF sign, simulation), `test_trigger.py` (Poisson intervals,
false-alarm rate, injected burst), `test_binned.py`, `test_grid_io.py` and `test_xmm_io.py` (input formats: binned curves, GRID, XMM energies and flare GTIs).
`tests/make_synthetic.py` writes synthetic event files with known lags.

## Method in one paragraph

Adaptive light curves with N photons per bin (rate = N/Δt), sampled on a uniform grid of step
`--res`; CCF of the two series (`classic` for transients, `pearson` with mean subtraction for
persistent sources); Gaussian fitted to the CCF peak inside a fit window (`--fit`: `ml` peak
recognition, `auto` from pilot realizations, `manual`, `learned`, `maximum`); errors from
`--nsim` Monte Carlo realizations (MDP: random disjoint halves of the photons; DP: photons
simulated from the light curves). Transients: core window plus padding filled with simulated
background where data are missing; persistent sources: GTIs. Details and references in the
[manual](manual/Manual.pdf); trigger statistics from Leone et al. 2025, A&A (arXiv:2506.04014).

@article{Leone_2025,
   title={Time domain astrophysics with transient sources: Delay estimate via Cross Correlation Function techniques},
   volume={701},
   ISSN={1432-0746},
   url={http://dx.doi.org/10.1051/0004-6361/202453054},
   DOI={10.1051/0004-6361/202453054},
   journal={Astronomy &amp; Astrophysics},
