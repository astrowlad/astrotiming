# Example GRBs

Four bursts from the GRB libraries analysed by hand, with the event files trimmed in time
around the burst (28 MB in total):

| name | instrument | T90 [s] | notes |
|---|---|---|---|
| GRB110112A_INTEGRAL | INTEGRAL/IBAS | 6.6 | faint, single pulse, clean CCF peak; times in IJD (days), t0 = GBM trigger |
| GRB140508A_GBM | Fermi/GBM, n10 | 47 | long, single NaI |
| GRB210112A_HXMT | Insight-HXMT/HE | 18 | long, bright |
| GRB090510A_GBM | Fermi/GBM, n6 | 0.96 | short, single NaI; kept over ±60 s (enough for `run_trigger.py`) |

* `data/<name>/`: trimmed FITS event files (all HDUs and keywords of the original files are
  kept; event rows outside the kept interval are removed and GTIs clipped; a HISTORY card
  records the cut).
* `configs/<name>.json`: the analysis of the hand-made study (t0, T90, band, padding of 1.5 T90
  on each side, auto-correlation). Any option can be added or overridden on the command line.
* `reference.json`: the parameters chosen by hand (N photons/bin, CCF resolution, fit width)
  and the results (median Monte Carlo sigma_CCF, standard deviation of the MC lags).
* `make_examples.py`: rebuilds `data/`, `configs/` and `reference.json` from the library.
* `run_examples.py`: runs all of them and prints a table against the hand-made analysis.
* `run_injection_test.py`: injected-lag test on GRB 140508A: known delays (0.05-0.5 s)
  are added to the 100-1000 keV photons and recovered against 10-50 keV.

Run one example (from the repository root):

```bash
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json --fit learned --seed 1 --outdir products_v3/examples/GRB140508A
```

The same analysis with every option on the command line (N, resolution and fit width are
the ones chosen by `--fit learned`; identical results with the same `--seed`):

```bash
python3 run_delays.py --files-a examples/data/GRB140508A_GBM/glg_tte_n10_bn140508128_v00_trim.fit \
    --t0 421211037.598066 --tstart 2 --tstop 49 --pad-factor 1.5 --mode autocorr --band-a 10-1000keV \
    --nbin 60 --res 0.001 --fit manual --fit-width 0.1409 --nsim 1000 --seed 1 --outdir products_v3/examples/GRB140508A
```

Short burst GRB 090510A, with the parameters chosen by hand (the learned model of this
release is trained on long bursts and underestimates sigma_CCF of short ones):

```bash
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --nbin 10 --res 0.001 \
    --fit manual --fit-width 0.05 --seed 1 --outdir products_v3/examples/GRB090510A
```

Run all of them and compare with the hand-made analyses:

```bash
python3 examples/run_examples.py --fit learned
```

The full commands for the other bursts are in the manual (section "Example data").

Injected-lag test (about two minutes, analyses in parallel):

```bash
python3 examples/run_injection_test.py
```

Lag between two bands, time-resolved lag and 2D lag map: see the tutorial (`TUTORIAL.md`,
sections 7-10).
Other choices of the fit window: `--fit ml`, `--fit auto`, `--fit manual` (interactive).
