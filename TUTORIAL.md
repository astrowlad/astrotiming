# Tutorial

This tutorial walks through a complete analysis on the example data shipped in `examples/`:
three gamma-ray bursts, one per instrument (Fermi/GBM, INTEGRAL/IBAS, Insight-HXMT/HE).
Every command is run from the root of the repository. The full description of the method
and of every option is in the [manual](manual/main.pdf).

1. [Setup](#1-setup)
2. [A first run: GRB 140508A (Fermi/GBM)](#2-a-first-run-grb-140508a-fermigbm)
3. [Reading the diagnostic plot](#3-reading-the-diagnostic-plot)
4. [The same run with every option written out](#4-the-same-run-with-every-option-written-out)
5. [Choosing the parameters by hand](#5-choosing-the-parameters-by-hand)
6. [Other instruments: INTEGRAL and Insight-HXMT](#6-other-instruments-integral-and-insight-hxmt)
7. [Lag between two energy bands](#7-lag-between-two-energy-bands)
8. [Injected lags: does the package recover a known delay?](#8-injected-lags-does-the-package-recover-a-known-delay)
9. [Time-resolved lag (Insight-HXMT)](#9-time-resolved-lag-insight-hxmt)
10. [Lag–energy spectrum and 2D lag map (Insight-HXMT)](#10-lagenergy-spectrum-and-2d-lag-map-insight-hxmt)
11. [Your own data](#11-your-own-data)

---

## 1. Setup

```bash
git clone <repository-url> delays
cd delays
pip install -r requirements.txt
python3 run_delays.py --help
```

Python 3 with numpy, scipy, astropy and matplotlib is enough for every analysis;
scikit-learn is needed only for `--fit learned`, pandas only to retrain its model.
Nothing has to be installed: `run_delays.py` is the only entry point.

## 2. A first run: GRB 140508A (Fermi/GBM)

GRB 140508A is a long burst (T90 = 47 s) with three bright pulses, seen here by a single
NaI detector (n10). The event file in `examples/data/GRB140508A_GBM/` is the original TTE
file cut in time around the burst; every header keyword is kept.

The analysis is an **auto-correlation**: the photons of one band are split at random, at
every Monte Carlo realization, into two disjoint halves, and the two halves are
cross-correlated. The lag must be compatible with zero, and the width of the CCF peak,
σ_CCF, measures the variability time scale of the burst. The parameters of the analysis
(t0, T90, band, padding) are in a JSON file:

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

Paths in a configuration file are relative to the file itself, so the command works from
any folder:

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json \
    --fit learned --seed 1 --outdir products_v3/examples/GRB140508A
```

* `--fit learned` lets a model trained on about 160 GRBs analysed by hand choose the
  number of photons per bin N, the resolution of the CCF and the width of the fit window
  (section 5 shows how to choose them yourself);
* `--seed 1` makes the run exactly reproducible;
* the number of Monte Carlo realizations is 1000 by default (`--nsim`).

The run takes a little more than a minute. The terminal shows the progress and the
parameters chosen, then the result:

```
    learned parameters: N = 60 ph/bin, res = 0.001 s, fit width = 0.1409 s
  ...
  10keV-1MeV vs 10keV-1MeV:  tau = -0.000738 +- 0.00917 s   compatible with zero
      variability sigma_CCF = 0.1152 -0.0162 +0.0135 s   (minimum time scale of the curves: 0.009896 s)
```

* **tau** is the lag with its error, the standard deviation of the 1000 Monte Carlo lags.
  For an auto-correlation it has to be compatible with zero: it is a check of the method.
* **sigma_CCF** is the width of the CCF peak, the peak of its Monte Carlo distribution with
  asymmetric 1σ errors (the distribution is fitted with a two-piece Gaussian).
* the **minimum time scale** is the shortest variability time scale of the light curves.

The output folder contains:

| file | content |
|---|---|
| `summary.txt` | final lag, σ_CCF with errors, minimum time scale |
| `lags.csv` | every number of the analysis, one row per window and band pair |
| `mc_lags/*_delay.txt`, `mc_lags/*_variability.txt` | the 1000 Monte Carlo lags and σ_CCF values |
| `pairs/*.pdf` | the diagnostic plot (next section) |
| `run_info.json` | every option used, to reproduce the run |

## 3. Reading the diagnostic plot

![Diagnostic plot of GRB 140508A](docs/figures/GRB140508A_diagnostic.png)

From top to bottom:

1. **Light curves** of the two halves (N photons per bin, adaptive binning). The grey band
   is the core of the analysis (the T90); on each side 1.5 T90 of padding are kept.
2. **Mean CCF** of the disjoint halves over the full lag range. The side peaks at ±21 s and
   ±34 s are the correlations between different pulses of the burst; the analysis uses the
   central peak only. The dashed line is the lag measured on the data.
3. **Zoom on the fit window** (green band): the Gaussian fitted to the CCF peak (red).
   Its centre is the lag; its σ is σ_CCF. In an auto-correlation the window is always
   centred on zero.
4. **Monte Carlo lags**: one lag per realization. The error on tau is the standard
   deviation of this distribution. All the realizations are used unless one bin of the
   histogram holds more counts than all the others together.
5. **Monte Carlo σ_CCF** with the two-piece Gaussian fit (green) that gives the peak and the
   asymmetric errors. σ_CCF is kept only where it is measurable, between one CCF step and
   the fit half-width: here 699 of the 1000 realizations.

Things to check: the fit window must contain the central peak and not the side peaks; the
lag histogram must be single-peaked; the σ_CCF distribution must not pile up at the edge of
the fit window (if it does, the window is too narrow for the peak).

## 4. The same run with every option written out

A configuration file is only a shortcut. The same analysis, with every option on the
command line and the parameters chosen by `--fit learned` written out, gives identical
results:

```bash
python3 run_delays.py \
    --files-a examples/data/GRB140508A_GBM/glg_tte_n10_bn140508128_v00_trim.fit \
    --t0 421211037.598066 --tstart 2 --tstop 49 --pad-factor 1.5 \
    --mode autocorr --band-a 10-1000keV \
    --nbin 60 --res 0.001 --fit manual --fit-width 0.1409 \
    --nsim 1000 --seed 1 --outdir products_v3/examples/GRB140508A_full
```

| option | meaning |
|---|---|
| `--files-a` | event file(s); several files (e.g. several NaI) are merged |
| `--t0` | time reference, in the time system of the file (here the GBM trigger, MET) |
| `--tstart`, `--tstop` | core of the analysis in seconds from t0, typically the T90 |
| `--pad-factor` | light curve on [tstart − f·T, tstop + f·T], T = tstop − tstart |
| `--mode autocorr` | one band split into two disjoint halves at every realization |
| `--band-a` | energy band |
| `--nbin` | photons per bin of the adaptive light curves |
| `--res` | sampling step of the CCF (s) |
| `--fit manual --fit-width` | Gaussian fitted within ± fit width of the centre (0 for auto-correlations) |
| `--nsim` | Monte Carlo realizations |
| `--seed` | random seed |

The fit width must be written with the four significant digits printed by
`--fit learned` to reproduce the run exactly. Any option can also be added to a
configuration-file run: options on the command line take precedence over the file.

If T90 is not given, it is read from the Fermi/GBM burst catalogue shipped in
`delays/data/` for the GRB named in the file header or file name.

## 5. Choosing the parameters by hand

`--fit learned` is a help, not a replacement: in cross-validation its fit width is within a
factor 2 of the hand-chosen one in about 60% of the bursts. To choose the parameters
yourself, use the interactive mode:

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json \
    --nbin 100 --res 0.001 --fit manual --seed 1 \
    --outdir products_v3/examples/GRB140508A_manual
```

For every analysis a window opens with the light curves, the mean CCF and the peak
proposed by the machine-learning peak finder; then the terminal asks for the fit width
(press Enter to accept the proposed value). In an auto-correlation the centre is fixed at
zero. Without a display the plot is saved in `manual_preview/` inside the output folder.

Other automatic choices of the fit window are `--fit ml` (machine-learning recognition of
the central peak, the default when the two bands are the same) and `--fit auto`.

The hand-made analysis of this burst used N = 100, res = 0.001 s and a fit width of
0.25 s; `examples/reference.json` lists the hand-made choices and results for the three
bursts, and

```bash
python3 examples/run_examples.py --fit learned --seed 1
```

runs the three examples and prints a table against them.

## 6. Other instruments: INTEGRAL and Insight-HXMT

The instrument is recognised from the FITS headers; nothing changes in the commands.

**GRB 110112A, INTEGRAL/IBAS.** A faint burst, a single pulse of about one second. IBAS
times are in days (IJD, `TIMEUNIT = 'd'`) and are converted to seconds; t0 is the GBM
trigger (2011-01-12 22:24:55.290 UTC) converted to TT, in IJD × 86400 s.

```bash
python3 run_delays.py --config examples/configs/GRB110112A_INTEGRAL.json \
    --fit learned --seed 1 --outdir products_v3/examples/GRB110112A
```

![Diagnostic plot of GRB 110112A](docs/figures/GRB110112A_diagnostic.png)

The pulse stands out just above the background; the CCF has a single clean peak and the
lag distribution is single-peaked. Result: tau = 0.00004 ± 0.019 s,
σ_CCF = 0.050 (−0.008/+0.030) s.

**GRB 210112A, Insight-HXMT/HE.** A long, bright burst. `--min-dt 1e-6` (in the
configuration file) drops the HE events closer than 1 µs to the previous one.

```bash
python3 run_delays.py --config examples/configs/GRB210112A_HXMT.json \
    --fit learned --seed 1 --outdir products_v3/examples/GRB210112A
```

![Diagnostic plot of GRB 210112A](docs/figures/GRB210112A_diagnostic.png)

Result: tau = −0.0002 ± 0.010 s, σ_CCF = 0.019 (−0.002/+0.015) s.

The full commands for these two bursts are in the manual, section "Example data".

## 7. Lag between two energy bands

The spectral lag between a hard and a soft band of the same detector. Between different
bands σ_CCF is not computed by default: the CCF width would mix the shapes of two different
light curves (`--variability` forces it). The configuration file of section 2 is reused;
the options on the command line replace or extend it:

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json \
    --mode simple --band-a 100-1000keV --band-b 10-50keV \
    --nbin 60 --res 0.001 --fit manual --center-fit -0.075 --fit-width 0.2 \
    --seed 1 --outdir products_v3/examples/GRB140508A_two_bands
```

```
  100keV-1MeV vs 10keV-50keV:  tau = -0.1025 +- 0.0139 s   A arrives first (B lags)
```

Sign convention: `lag > 0` means that band A lags behind band B. Here the lag is negative:
the hard photons (100–1000 keV) arrive about 100 ms before the soft ones (10–50 keV), the
usual hard-to-soft evolution of GRB pulses.

![Lag between two bands of GRB 140508A](docs/figures/GRB140508A_two_bands.png)

The fit window is set by hand: centre −0.075 s, half-width 0.2 s, so that the Gaussian
covers the whole top of the CCF peak (third panel). In a terminal `--fit manual` first shows
the light curves and the CCF and proposes these values (Enter accepts them). Without
`--fit` the window is chosen automatically (`--fit auto`, the default for different bands:
centre = mean of the CCF maxima of 50 pilot realizations, half-width = twice their spread);
here it is narrower (0.055 s) and gives −0.089 ± 0.023 s, consistent but with a larger
error. Note also the resolution: without `--res` the step of the CCF is the window
duration / 4096, here 0.05 s, too coarse for a lag of 0.1 s.

## 8. Injected lags: does the package recover a known delay?

`tests/inject_delay.py` adds a known delay to every photon of one band of an event file,
leaving everything else (other bands, GTIs, headers) unchanged:

```bash
python3 tests/inject_delay.py \
    examples/data/GRB140508A_GBM/glg_tte_n10_bn140508128_v00_trim.fit \
    products_v3/GRB140508A_inj0.2s.fit --band 100-1000keV --delay 0.2

python3 run_delays.py --config examples/configs/GRB140508A_GBM.json \
    --files-a products_v3/GRB140508A_inj0.2s.fit \
    --mode simple --band-a 100-1000keV --band-b 10-50keV \
    --nbin 60 --res 0.001 --seed 1 --outdir products_v3/examples/GRB140508A_inj0.2s
```

The measured lag is the intrinsic lag of the burst plus the injected one. Since the
injected delay moves the CCF peak, the test uses the automatic fit window (`--fit auto`),
which follows the peak: the intrinsic lag is then −0.089 ± 0.023 s (section 7). `examples/run_injection_test.py` repeats this for several delays, runs all the
analyses in parallel (about two minutes) and compares recovered and injected delays:

```bash
python3 examples/run_injection_test.py            # delays 0.05 0.1 0.2 0.5 s
```

```
                       measured lag [s]    recovered [s]  injected [s]  diff/err
original           -0.0893 +- 0.0229
injected 0.05 s    -0.0385 +- 0.0230          +0.0508        0.0500     +0.03
injected 0.1 s     +0.0107 +- 0.0224          +0.0999        0.1000     -0.00
injected 0.2 s     +0.1110 +- 0.0226          +0.2003        0.2000     +0.01
injected 0.5 s     +0.4125 +- 0.0215          +0.5018        0.5000     +0.08
```

![Recovered vs injected delay](docs/figures/injection_test.png)

All the injected delays are recovered well within their 1σ error (±0.023 s): the lag
measurement has no bias over a factor 10 in delay. `--delays`, `--band-a`, `--band-b` and
`--nsim` change the test; `tests/make_synthetic.py` builds fully synthetic event files with
known lags, for a persistent source too.

## 9. Time-resolved lag (Insight-HXMT)

`--mode time` cuts the T90 into slices of `--tstep` seconds and measures the lag in each
one; every slice gets its own padding of `pad-factor × tstep` on both sides. GRB 210112A
(Insight-HXMT/HE) in three 6 s slices, 100–250 keV against 20–50 keV:

```bash
python3 run_delays.py --config examples/configs/GRB210112A_HXMT.json \
    --mode time --band-a 100-250keV --band-b 20-50keV --tstep 6 \
    --nbin 250 --res 0.001 --jobs 3 --seed 1 --outdir products_v3/examples/GRB210112A_time
```

```
  w000 [147,153] 100keV-250keV vs 20keV-50keV: tau =  0.0221 +- 0.0403 s
  w001 [153,159] 100keV-250keV vs 20keV-50keV: tau = -0.0012 +- 0.0454 s
  w002 [159,165] 100keV-250keV vs 20keV-50keV: tau =  0.0076 +- 0.0375 s
  100keV-250keV vs 20keV-50keV:  tau = 0.0101 +- 0.0235 s   (weighted mean of 3 windows, chi2/dof = 0.2/2)
```

![Lag vs time, GRB 210112A](docs/figures/GRB210112A_lag_vs_time.png)

The top panel shows the light curves of the two bands with the slices, the bottom panel the
lag of each slice. `summary.txt` gives the weighted mean (1/σ²) with its χ²: a χ²/dof well
above 1 would mean that the lag changes during the burst. Here the burst is a broad hump
only about 20% above the high HE background, and all the lags are compatible with zero.
`--jobs 3` runs the three slices in parallel.

## 10. Lag–energy spectrum and 2D lag map (Insight-HXMT)

`--mode energy` measures the lag of each band in `--bands` against a reference, by default
the complement (all the photons of `--ref-range` outside that band); `--mode energy-time`
does it in every time slice and draws the 2D map lag(E, t):

```bash
python3 run_delays.py --config examples/configs/GRB210112A_HXMT.json \
    --mode energy-time --bands 20-50 50-100 100-250 --ref-range 20-250keV --tstep 6 \
    --nbin 250 --res 0.001 --jobs 8 --seed 1 --outdir products_v3/examples/GRB210112A_map
```

Nine analyses (3 bands × 3 slices) run in parallel in less than a minute. Weighted means
over the three slices:

```
  20keV-50keV   vs complement:  tau = -0.0030 +- 0.0161 s   chi2/dof = 0.1/2
  50keV-100keV  vs complement:  tau = -0.0185 +- 0.0152 s   chi2/dof = 0.3/2
  100keV-250keV vs complement:  tau = +0.0352 +- 0.0176 s   chi2/dof = 0.1/2
```

![2D lag map, GRB 210112A](docs/figures/GRB210112A_lag_map.png)

![Lag vs energy in each slice, GRB 210112A](docs/figures/GRB210112A_lag_vs_energy.png)

The map has time on the x axis, energy on the y axis and the lag as colour (red: the band
lags behind the reference, blue: it leads). The second figure shows the same numbers as
lag–energy spectra, one per slice. The outputs are `lag_map_time_energy.pdf`,
`lag_vs_energy_per_window.pdf`, `lag_vs_time.pdf` and `lags.csv`, one row per band and slice.
For this burst, dominated by the background, the lags are at the 1–2σ level.

## 11. Your own data

```bash
# a GBM burst, T90 read from the catalogue
python3 run_delays.py --files-a glg_tte_n1_bn090902462_v00.fit \
    --mode autocorr --band-a 10-1000keV --fit learned

# a persistent source (e.g. XMM-Newton): lags only within the GTIs
python3 run_delays.py --files-a pn.evt --source persistent --mode energy \
    --bands 0.3-0.7 0.7-1.2 1.2-2 2-4 4-10 --region-xy 25000,25000,600 --res 5
```

Supported instruments, time systems, persistent sources, the light-curve algorithm, the
Monte Carlo procedures and every option are described in the [manual](manual/main.pdf).
