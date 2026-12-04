# Tutorial

A complete tour of the package on the example data shipped in `examples/`: four gamma-ray bursts
seen by Fermi/GBM, INTEGRAL/IBAS and Insight-HXMT/HE. Every command is run from the root of the
repository and works as written; the numbers quoted are those obtained with `--seed 1`.
The method and every option are described in the [manual](manual/Manual.pdf).

1. [Setup](#1-setup)
2. [A first run: GRB 140508A (Fermi/GBM)](#2-a-first-run-grb-140508a-fermigbm)
3. [Reading the results](#3-reading-the-results)
4. [A short GRB: GRB 090510A](#4-a-short-grb-grb-090510a)
5. [Choosing the parameters by hand](#5-choosing-the-parameters-by-hand)
6. [Is the structure real? The auto-calibration test](#6-is-the-structure-real-the-auto-calibration-test)
7. [Other instruments: INTEGRAL and Insight-HXMT](#7-other-instruments-integral-and-insight-hxmt)
8. [How the Monte Carlo distributions are summarised](#8-how-the-monte-carlo-distributions-are-summarised)
9. [Lag between two energy bands](#9-lag-between-two-energy-bands)
10. [Injected lags: does the package recover a known delay?](#10-injected-lags-does-the-package-recover-a-known-delay)
11. [Time-resolved lag (Insight-HXMT)](#11-time-resolved-lag-insight-hxmt)
12. [Lag–energy spectrum and 2D lag map (Insight-HXMT)](#12-lagenergy-spectrum-and-2d-lag-map-insight-hxmt)
13. [Finding the burst: run_trigger.py](#13-finding-the-burst-run_triggerpy)
14. [Many bursts: run_batch.py](#14-many-bursts-run_batchpy)
15. [Your own data](#15-your-own-data)

---

## 1. Setup

```bash
git clone <repository-url> delays
cd delays
pip install -r requirements.txt
python3 run_delays.py --help
```

Python 3 with numpy, scipy, astropy, matplotlib and scikit-learn; pandas only to retrain the
learned models. Nothing has to be installed: the scripts are run from the root of the repository.

| script | what it does |
|---|---|
| `run_delays.py` | one analysis: lags, auto-calibration, variability |
| `run_batch.py` | the same analysis on every burst of a folder, one table at the end |
| `run_trigger.py` | burst detection, burst window and T90 |

## 2. A first run: GRB 140508A (Fermi/GBM)

GRB 140508A is a long burst (T90 = 47 s) with three bright episodes, seen here by one NaI
detector (n10). The analysis is an **auto-calibration** (`--mode autocorr`): at every Monte Carlo
realization the photons of one band are split at random into two disjoint halves, and the two
halves are cross-correlated. They are independent Poisson samples of the same light curve, so the
lag must be compatible with zero (a check of the method) and the width of the CCF peak, σ_CCF,
measures the variability time scale of the burst.

The parameters of the run (files, t0, T90, band, padding) are in a JSON file:

```json
{
  "files-a": ["../data/GRB140508A_GBM/glg_tte_n10_bn140508128_v00_trim.fit"],
  "t0": 421211037.598066,
  "tstart": 2.0,
  "tstop": 49.0,
  "pad-factor": 1.5,
  "mode": "autocorr",
  "band-a": "10-1000keV"
}
```

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json --fit learned --seed 1 --outdir products_v3/examples/GRB140508A
```

* `--fit learned`: the number of photons per bin N, the CCF resolution and the half-width of the
  fit window are chosen by a model trained on GRBs analysed by hand. There are two models, one
  for long and one for short bursts, chosen from the catalogue T90 (`--learned-model` forces one);
* `--seed 1` makes the run exactly reproducible;
* 1000 Monte Carlo realizations by default (`--nsim`).

The run takes one to three minutes. The terminal shows the parameters chosen and the result:

```
    learned parameters: N = 60 ph/bin, res = 0.001 s, fit width = 0.1838 s
  10keV-1MeV vs 10keV-1MeV:  tau = -0.000643333 +- 0.00932 s   compatible with zero
      variability sigma_CCF = 0.153489 -0.0154 +0.0161 s   (minimum time scale of the curves: 0.009896 s)
```

* **tau**: the lag and its error, from the Monte Carlo lags (section 8);
* **sigma_CCF**: the width of the CCF peak with lower and upper errors;
* **minimum time scale**: the shortest variability time scale of the adaptive light curves.

## 3. Reading the results

The output folder contains:

| file | content |
|---|---|
| `report.txt` | counts in the core, background (linear fit on both sides), net counts and S/N; lag and σ_CCF with the estimator used |
| `report_lightcurve.png` | light curve with the core and the background intervals |
| `summary.txt` | final lag, σ_CCF with errors, minimum time scale |
| `lags.csv` | every number of the analysis, one row per window and band pair |
| `mc_lags/*_delay.txt`, `mc_lags/*_variability.txt` | the 1000 Monte Carlo lags and σ_CCF values |
| `pairs/*.pdf` | the diagnostic plot |
| `run_info.json` | every option used, to reproduce the run |

`report.txt` for this burst:

```
core window [2, 49] s, duration 47 s
  counts in the core: 87644   gross rate 1864.8 cts/s
  background (linear fit, 50564 events in [-23, 0], [51, 74]): 1092.6 +- 4.9 cts/s in the core
  NET (background-subtracted): 36291 +- 374 counts,  rate 772.14 +- 7.96 cts/s,  S/N 97
    lag = -0.00064333 -0.00932 +0.00932 s  (data -0.0017702, MC median -0.00054928, n_MC 1000, procedure MDP)
    MC lag distribution: Gaussian fit of ALL values accepted (KS p = 0.96)
    sigma_CCF = 0.15349 -0.0154 +0.0161 s (fit; mean 0.15409 std 0.0157, median 0.15345, resolved 75%)
    MC sigma_CCF distribution: KS p of the asymmetric Gaussian fit of all values = 0.0339  (accepted)
```

The diagnostic plot (`pairs/*.pdf`):

![Diagnostic plot of GRB 140508A](docs/figures/GRB140508A_diagnostic.png)

From top to bottom:

1. **Light curves** of the two halves (N photons per bin). The grey band is the core of the
   analysis (the T90); on each side 1.5 T90 of padding are kept.
2. **Mean CCF** of the two halves over the full lag range. The side peaks are the correlations
   between different episodes of the burst; only the central peak is used. The dashed line is the
   lag measured on the data.
3. **Zoom on the fit window** (green band) with the Gaussian fitted to the CCF peak (red): its
   centre is the lag, its σ is σ_CCF. In an auto-calibration the window is centred on zero.
4. **Monte Carlo lags**, one per realization, with the Gaussian that gives tau and its error.
5. **Monte Carlo σ_CCF** with the asymmetric Gaussian that gives the peak and the errors. σ_CCF
   is kept only where it is measurable, between one CCF step and the fit half-width: here 75% of
   the realizations.

Things to check: the fit window contains the central peak and not the side peaks; the lag
histogram is single-peaked; the σ_CCF distribution does not pile up at the edge of the fit window
(if it does, the window is too narrow for the peak).

## 4. A short GRB: GRB 090510A

GRB 090510A (T90 = 0.96 s, NaI n6). Its catalogue T90 is below 2 s, so `--fit learned` uses the
model trained on short bursts:

```bash
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --fit learned --seed 1 --outdir products_v3/examples/GRB090510A
```

```
    learned parameters: N = 10 ph/bin, res = 0.001 s, fit width = 0.05661 s
  10keV-900keV vs 10keV-900keV:  tau = -1.19352e-05 +- 0.00284 s   compatible with zero
      variability sigma_CCF = 0.0196329 -0.000702 +0.000309 s
```

The analysis made by hand used N = 10, res = 0.001 s and a fit half-width of 0.05 s, and gives the
same σ_CCF:

```bash
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --nbin 10 --res 0.001 --fit manual --fit-width 0.05 --seed 1 --outdir products_v3/examples/GRB090510A_hand
```

```
  10keV-900keV vs 10keV-900keV:  tau = -1.13441e-05 +- 0.00274 s   compatible with zero
      variability sigma_CCF = 0.0198555 -0.00202 +0.00202 s
```

`--fit manual --fit-width W` uses the width W without asking anything.

![Diagnostic plot of GRB 090510A](docs/figures/GRB090510A_diagnostic.png)

## 5. Choosing the parameters by hand

The learned model is a help, not a replacement. Any parameter given as `manual` is chosen on a
live preview, one analysis at a time:

```bash
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --tstart manual --tstop manual --nbin manual --fit manual --res 0.001 --seed 1 --outdir products_v3/examples/GRB090510A_manual
```

1. **Core window** (`--tstart/--tstop manual`): a figure opens with the light curve, the
   catalogue T90 (dashed), the current core (orange) and its padding. Answer `yes` to accept it
   or `not` to type T start and T stop (Enter keeps the value shown); the figure is redrawn after
   every value.

   ![Choice of the core window](docs/figures/manual_core_window.png)

2. **N, resolution, fit window** (`--nbin manual`, `--res manual`, `--fit manual`,
   `--sigma-width manual`): the same figure shows the light curves of the two halves and the mean
   CCF of 100 realizations with the fit window and the Gaussian. `not` asks every manual
   parameter again; each value entered updates the figure at once; `yes` accepts and runs.

   ![Preview of N and fit window](docs/figures/manual_preview.png)

Every step is also saved as an image in `manual_preview/` of the output folder (the only output
without a display). With `--manual-params FILE` the choices are saved to `FILE` and read back
from it the next time, without questions; `--manual-only` stops after the choices. In a batch
(section 14) all the choices are made first, one burst at a time, then the analyses run by
themselves.

Other automatic choices of the fit window: `--fit ml` (machine-learning recognition of the
central peak, the default when the two bands are the same), `--fit auto` (from the maxima of
pilot realizations, the default between different bands), `--fit maximum` (no fit).

The same analysis with every option on the command line gives identical results to section 2:

```bash
python3 run_delays.py --files-a examples/data/GRB140508A_GBM/glg_tte_n10_bn140508128_v00_trim.fit --t0 421211037.598066 --tstart 2 --tstop 49 --pad-factor 1.5 --mode autocorr --band-a 10-1000keV --nbin 60 --res 0.001 --fit manual --fit-width 0.1838 --nsim 1000 --seed 1 --outdir products_v3/examples/GRB140508A_full
```

| option | meaning |
|---|---|
| `--files-a` | event file(s); several files (e.g. several NaI) are merged |
| `--t0` | time reference, in the time system of the file (here the GBM trigger, MET) |
| `--tstart`, `--tstop` | core of the analysis in seconds from t0, typically the T90 |
| `--pad-factor` | light curve on [tstart − f·T, tstop + f·T], T = tstop − tstart |
| `--mode autocorr` | auto-calibration: one band split into two independent halves |
| `--band-a` | energy band |
| `--nbin` | photons per bin of the adaptive light curves |
| `--res` | sampling step of the CCF (s) |
| `--fit manual --fit-width` | Gaussian fitted within ± fit width of the centre (0 here) |
| `--nsim`, `--seed` | Monte Carlo realizations, random seed |

If `--tstart/--tstop` are not given, the T90 is read from the Fermi/GBM catalogue shipped in
`delays/data/`, for the GRB named in the file header or in `bnYYMMDDfff` of the file name.

## 6. Is the structure real? The auto-calibration test

The two halves of an auto-calibration share the time structure of the light curve but not its
Poisson noise. Their CCF has a peak at zero lag only if a **common structure** is present: a
burst, a pulse, any real variability. With background alone the CCF "peak" is just one of its
fluctuations. Running the same analysis on the burst and on background therefore tells whether
the burst, or a structure inside it, is really in the data.

GRB 090510A, same parameters, on the burst and on 0.96 s of background 20 s before the trigger:

```bash
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --nbin 10 --res 0.001 --fit manual --fit-width 0.05 --seed 1 --outdir products_v3/examples/presence_burst
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --tstart=-20.048 --tstop=-19.088 --nbin 10 --res 0.001 --fit manual --fit-width 0.05 --seed 1 --outdir products_v3/examples/presence_background
```

With a fit half-width w = 0.05 s (lags uniform in the window would have a standard deviation
w/√3 = 0.029 s):

| | burst | background only |
|---|---|---|
| net counts in the window (`report.txt`) | 1249 ± 48 (S/N 26) | 20 ± 34 (S/N 0.6) |
| valid realizations, lag / σ_CCF | 1000 / 1000 | 918 / 747 |
| lag error | 0.0027 s = 0.09 w/√3 | 0.022 s = 0.78 w/√3 |
| spread of σ_CCF (std/mean) | 0.10 | 0.55 |

| burst | background only |
|---|---|
| ![burst](docs/figures/presence_burst.png) | ![background](docs/figures/presence_background.png) |

* **Mean CCF** (second panel): on the burst one central peak rising from about 0.6 to 1; on
  background the whole CCF stays between 0.980 and 0.988 and the central "peak" is no higher than
  the wiggles around it.
* **Monte Carlo lags**: on the burst they are concentrated around zero; on background they spread
  over the whole fit window. If the lags were uniform in a window of half-width w, their standard
  deviation would be w/√3: an error close to w/√3 means that the lag is not constrained at all.
* **Monte Carlo σ_CCF**: narrow on the burst, spread over the whole measurable range on background.
* **Valid realizations**: on background some realizations have no peak inside the fit window.

The same test applied to a part of a burst (`--tstart/--tstop` around one pulse, or `--tstep` to
scan the burst in slices) tells whether that pulse is real, and the S/N in `report.txt` gives the
excess of counts above the background in the same window.

## 7. Other instruments: INTEGRAL and Insight-HXMT

The instrument is recognised from the FITS headers; nothing changes in the commands.

**GRB 110112A, INTEGRAL/IBAS.** A faint single pulse. IBAS times are in days (IJD,
`TIMEUNIT = 'd'`) and are converted to seconds; t0 is the GBM trigger converted to TT, in
IJD × 86400 s.

```bash
python3 run_delays.py --config examples/configs/GRB110112A_INTEGRAL.json --fit learned --seed 1 --outdir products_v3/examples/GRB110112A
```

Result: tau = −0.0006 ± 0.025 s, σ_CCF = 0.087 (−0.009/+0.043) s (N = 75, fit half-width 0.18 s).

![Diagnostic plot of GRB 110112A](docs/figures/GRB110112A_diagnostic.png)

**GRB 210112A, Insight-HXMT/HE.** A broad hump on a high background. `--min-dt 1e-6` (in the
configuration file) drops the HE events closer than 1 µs to the previous one.

```bash
python3 run_delays.py --config examples/configs/GRB210112A_HXMT.json --fit learned --seed 1 --outdir products_v3/examples/GRB210112A
```

Result: tau = −0.0001 ± 0.009 s, σ_CCF = 0.018 (−0.002/+0.014) s (N = 250, fit half-width 0.062 s).

![Diagnostic plot of GRB 210112A](docs/figures/GRB210112A_diagnostic.png)

All the examples together, with a table against the analyses made by hand
(`examples/reference.json`):

```bash
python3 examples/run_examples.py --fit learned
```

## 8. How the Monte Carlo distributions are summarised

Each realization gives one lag and one σ_CCF. Their distributions are summarised with the same
rule:

1. a Gaussian is fitted to **all** the values: **symmetric for the lags**, **asymmetric**
   (two-piece, peak with lower and upper errors) **for σ_CCF**, whose distribution is bounded
   below;
2. if the Kolmogorov–Smirnov test accepts the fit (p > `--ks-p`, default 0.01), the fit is used;
3. otherwise, if one histogram bin holds more values than all the others together, that bin is
   the main population (mean ± standard deviation; the rest is reported as a secondary
   population); if not, mean ± standard deviation of all values.

`report.txt` says which case applied and the KS p-value. For σ_CCF, `--sigma-dist logsplit` fits
the asymmetric Gaussian to log σ_CCF (better for long right tails), `--sigma-dist splitconst`
adds a constant for the realizations whose fit did not follow the peak.

## 9. Lag between two energy bands

The spectral lag between a hard and a soft band of the same detector. Between different bands
σ_CCF is not computed by default (the CCF width would mix two different light curves;
`--variability` forces it). The configuration file of section 2 is reused; the options on the
command line replace or extend it:

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json --mode simple --band-a 100-1000keV --band-b 10-50keV --nbin 60 --res 0.001 --fit manual --center-fit -0.075 --fit-width 0.2 --seed 1 --outdir products_v3/examples/GRB140508A_two_bands
```

```
  100keV-1MeV vs 10keV-50keV:  tau = -0.102509 +- 0.0139 s   A arrives first (B lags)
```

Sign convention: `lag > 0` means that band A lags behind band B. Here the lag is negative: the
hard photons (100–1000 keV) arrive about 0.1 s before the soft ones (10–50 keV), the usual
hard-to-soft evolution of GRB pulses.

![Lag between two bands of GRB 140508A](docs/figures/GRB140508A_two_bands.png)

The fit window is set by hand (centre −0.075 s, half-width 0.2 s) so that the Gaussian covers the
whole top of the CCF peak. Without `--fit` the window is chosen automatically (`--fit auto`:
centre = mean of the CCF maxima of 50 pilot realizations, half-width = twice their spread):

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json --mode simple --band-a 100-1000keV --band-b 10-50keV --nbin 60 --res 0.001 --seed 1 --outdir products_v3/examples/GRB140508A_two_bands_auto
```

Here the automatic window is narrower (half-width 0.055 s) and gives −0.089 ± 0.023 s,
consistent but with a larger error. Without `--res` the CCF step would be the window duration / 4096 (0.05 s here),
too coarse for a lag of 0.1 s.

## 10. Injected lags: does the package recover a known delay?

`tests/inject_delay.py` adds a known delay to every photon of one band of an event file, leaving
everything else (other bands, GTIs, headers) unchanged:

```bash
python3 tests/inject_delay.py examples/data/GRB140508A_GBM/glg_tte_n10_bn140508128_v00_trim.fit products_v3/GRB140508A_inj0.2s.fit --band 100-1000keV --delay 0.2
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json --files-a products_v3/GRB140508A_inj0.2s.fit --mode simple --band-a 100-1000keV --band-b 10-50keV --nbin 60 --res 0.001 --seed 1 --outdir products_v3/examples/GRB140508A_inj0.2s
```

The measured lag is the intrinsic lag of the burst plus the injected one; the automatic fit
window follows the displaced peak. `examples/run_injection_test.py` repeats this for several
delays, runs the analyses in parallel (a few minutes) and compares recovered and injected delays:

```bash
python3 examples/run_injection_test.py
```

```
                       measured lag [s]    recovered [s]  injected [s]  diff/err
original             -0.0893 +- 0.0229
injected 0.05 s      -0.0385 +- 0.0229          +0.0508        0.0500     +0.03
injected 0.1 s       +0.0107 +- 0.0224          +0.0999        0.1000     -0.00
injected 0.2 s       +0.1110 +- 0.0226          +0.2003        0.2000     +0.01
injected 0.5 s       +0.4125 +- 0.0215          +0.5018        0.5000     +0.08
```

![Recovered vs injected delay](docs/figures/injection_test.png)

All the injected delays are recovered well within their 1σ error (±0.023 s): no bias over a
factor 10 in delay. `--delays`, `--band-a`, `--band-b` and `--nsim` change the test;
`tests/make_synthetic.py` builds fully synthetic event files with known lags, for a persistent
source too.

## 11. Time-resolved lag (Insight-HXMT)

`--mode time` cuts the core into slices of `--tstep` seconds and measures the lag in each one;
every slice gets its own padding of `pad-factor × tstep` on both sides. GRB 210112A in three 6 s
slices, 100–250 keV against 20–50 keV:

```bash
python3 run_delays.py --config examples/configs/GRB210112A_HXMT.json --mode time --band-a 100-250keV --band-b 20-50keV --tstep 6 --nbin 250 --res 0.001 --jobs 3 --seed 1 --outdir products_v3/examples/GRB210112A_time
```

```
  w000 [147,153] 100keV-250keV vs 20keV-50keV: tau = 0.022058 +- 0.0403 s
  w001 [153,159] 100keV-250keV vs 20keV-50keV: tau = -0.00123 +- 0.0453 s
  w002 [159,165] 100keV-250keV vs 20keV-50keV: tau = 0.0075712 +- 0.0375 s
  100keV-250keV vs 20keV-50keV:  tau = 0.0101354 +- 0.0235 s   (weighted mean of 3 windows, chi2/dof = 0.2/2)
```

![Lag vs time, GRB 210112A](docs/figures/GRB210112A_lag_vs_time.png)

`summary.txt` gives the weighted mean (1/σ²) with its χ²: a χ²/dof well above 1 would mean that
the lag changes during the burst. Here all the lags are compatible with zero. `--jobs 3` runs the
three slices in parallel.

## 12. Lag–energy spectrum and 2D lag map (Insight-HXMT)

`--mode energy` measures the lag of each band in `--bands` against a reference, by default the
complement (all the photons of `--ref-range` outside that band); `--mode energy-time` does it in
every time slice and draws the 2D map lag(E, t):

```bash
python3 run_delays.py --config examples/configs/GRB210112A_HXMT.json --mode energy-time --bands 20-50 50-100 100-250 --ref-range 20-250keV --tstep 6 --nbin 250 --res 0.001 --jobs 8 --seed 1 --outdir products_v3/examples/GRB210112A_map
```

Nine analyses (3 bands × 3 slices). Weighted means over the three slices:

```
  20keV-50keV   vs complement:  tau = -0.0030 +- 0.0161 s   chi2/dof = 0.1/2
  50keV-100keV  vs complement:  tau = -0.0185 +- 0.0152 s   chi2/dof = 0.3/2
  100keV-250keV vs complement:  tau = +0.0352 +- 0.0176 s   chi2/dof = 0.1/2
```

![2D lag map, GRB 210112A](docs/figures/GRB210112A_lag_map.png)

![Lag vs energy in each slice, GRB 210112A](docs/figures/GRB210112A_lag_vs_energy.png)

Time on the x axis, energy on the y axis, lag as colour (red: the band lags behind the
reference, blue: it leads). The outputs are `lag_map_time_energy.pdf`,
`lag_vs_energy_per_window.pdf`, `lag_vs_time.pdf` and `lags.csv`, one row per band and slice.

## 13. Finding the burst: run_trigger.py

`run_trigger.py` decides whether, and when, a transient is present, with the same adaptive light
curves and the Poisson statistics of Leone et al. 2025 (A&A, arXiv:2506.04014): background fit,
choice of N, significant rate points, histogram of the significant points against the
false-alarm threshold, burst windows, T90 from the background-subtracted cumulative counts.

```bash
python3 run_trigger.py --files examples/data/GRB090510A_GBM/glg_tte_n6_bn090510016_v00_trim.fits --band 50-300keV --sigma 3 --outdir products_v3/trigger
```

Without `--yes` the scan over N is printed and the recommended N (here 15) is proposed: press
Enter to accept it or type another one. Result: one window [−0.02, 0.86] s and
T90 = 0.86 ± 0.05 s (catalogue 0.96 s). For short bursts a hard band (50–300 keV) has less
background than 10–900 keV.

![Trigger on GRB 090510A](docs/figures/trigger_GRB090510A.png)

Top: adaptive light curve with its 3σ band, background and significant points; middle: zoom on
the window; bottom left: histogram of the significant points with the false-alarm threshold;
bottom right: the scan over N (circles: the N that detect the burst). `--N` imposes N, `--sigma`
changes the significance, `--t90-frac 0.5` gives T50, `--bkg-intervals=a:b,c:d` fixes the
background intervals. Outputs: the plot, `_windows.txt` (windows and T90) and `_lc.txt` (the
light curve).

The trigger can also give the core window of `run_delays.py` instead of the catalogue T90:

```bash
python3 run_delays.py --files-a examples/data/GRB090510A_GBM/glg_tte_n6_bn090510016_v00_trim.fits --mode autocorr --band-a 10-900keV --t90-source trigger --trigger-band 50-300keV --fit learned --seed 1 --outdir products_v3/examples/GRB090510A_trigger
```

```
[delays] trigger: T90 = 0.8574 +- 0.051 s, start -0.009756 +- 0.048 s, stop 0.8476 +- 0.024 s
[delays] core window [-0.009756, 0.847636] s (trigger)
  10keV-900keV vs 10keV-900keV:  tau = -2.59908e-05 +- 0.0027 s   compatible with zero
      variability sigma_CCF = 0.0189731 -0.000738 +0.000738 s
```

## 14. Many bursts: run_batch.py

`run_batch.py FOLDER [options]` runs `run_delays.py` on every sub-folder of `FOLDER` that contains
event files (one sub-folder per burst; all the event files of a sub-folder are merged, e.g.
several NaI) and collects one table. Every option that is not a batch option is passed to
`run_delays.py`.

```bash
python3 run_batch.py examples/data --only GRB140508A_GBM GRB090510A_GBM --mode autocorr --band-a 10-900keV --fit learned --jobs 2
```

```
  GRB090510A_GBM: ok
  GRB140508A_GBM: ok
[batch] 2/2 bursts analysed
[batch] -> products_v3/data/_batch_mode-autocorr-band-a-10-900keV-fit-learned/batch_summary.csv, batch_log.txt
```

* `batch_summary.csv`: one row per burst with every number of the report (counts, background,
  S/N, lag, σ_CCF, estimators, KS p-values, parameters used);
* `batch_log.txt` and `logs/<burst>.log`: status and full output of every run;
* `--jobs N` bursts in parallel; `--only` some bursts; `--collect-only` rebuilds the table.

With manual parameters (`--nbin manual`, `--fit manual`, `--tstart manual`, ...) the batch first
asks them one burst at a time in the terminal, with the live preview of section 5, and saves them
in `manual_params/<burst>.json`; then all the analyses run in parallel. Ctrl+C and the same
command resume from the first burst without a choice; deleting a burst's file makes the batch ask
it again.

## 15. Your own data

Fermi/GBM bursts: the TTE files are in the HEASARC archive,
`https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/bursts/<year>/<bnYYMMDDfff>/current/`
(`glg_tte_<detector>_<bn>_v<NN>.fit`). With the burst name in the file name, t0 (`TRIGTIME`) and
T90 (catalogue shipped in `delays/data/`) are found automatically:

```bash
# auto-calibration of one NaI
python3 run_delays.py --files-a glg_tte_n1_bn090902462_v00.fit --mode autocorr --band-a 10-1000keV --fit learned

# several NaI merged, lag-energy spectrum against the complement
python3 run_delays.py --files-a glg_tte_n0_bn090902462_v00.fit glg_tte_n1_bn090902462_v00.fit --mode energy --bands 8-20 20-50 50-100 100-300 300-900 --jobs 6

# a persistent source (e.g. XMM-Newton): lags only within the GTIs
python3 run_delays.py --files-a pn.evt --source persistent --mode energy --bands 0.3-0.7 0.7-1.2 1.2-2 2-4 4-10 --region-xy 25000,25000,600 --res 5
```

(These three use your own files: replace the names.) Supported instruments, time systems, two
detectors (`--files-b`), persistent sources and every option are described in the
[manual](manual/Manual.pdf).
