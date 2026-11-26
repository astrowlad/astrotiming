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
7. [Lags between energy bands](#7-lags-between-energy-bands)
8. [Your own data](#8-your-own-data)

---

## 1. Setup

```bash
git clone <[repository-url](https://github.com/astrowlad/astrotiming)> delays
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

## 7. Lags between energy bands

The same data can be used for spectral lags. Here the variability is not computed by
default: between different bands the CCF width mixes the shapes of two different light
curves (`--variability` forces it).

One lag between a hard and a soft band (`lag > 0`: band A lags behind band B):

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json \
    --mode simple --band-a 150-1000keV --band-b 10-50keV --seed 1 \
    --outdir products_v3/examples/GRB140508A_simple
```

Lag–energy spectrum, each band against the rest of the spectrum (the complement):

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json \
    --mode energy --bands 10-30 30-70 70-150 150-1000 --jobs 4 --seed 1 \
    --outdir products_v3/examples/GRB140508A_energy
```

Lag as a function of time, in 10 s slices of the T90:

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json \
    --mode time --band-a 150-1000keV --band-b 10-50keV --tstep 10 --seed 1 \
    --outdir products_v3/examples/GRB140508A_time
```

These runs write `lag_vs_energy*.pdf` and `lag_vs_time.pdf` next to the per-analysis
plots, and the weighted mean of the lags with its χ² in `summary.txt`.

## 8. Your own data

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
