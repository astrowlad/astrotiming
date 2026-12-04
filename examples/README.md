# Example GRBs

Four bursts analysed by hand, with the original event files trimmed in time around the burst
(28 MB in total). Every command below is run from the root of the repository.

| name | instrument | T90 [s] | notes |
|---|---|---|---|
| GRB140508A_GBM | Fermi/GBM, n10 | 47 | long, three bright episodes, single NaI |
| GRB090510A_GBM | Fermi/GBM, n6 | 0.96 | short, single NaI; kept over ±60 s (background for `run_trigger.py` and for the auto-calibration test) |
| GRB210112A_HXMT | Insight-HXMT/HE | 18 | long, broad hump on a high background |
| GRB110112A_INTEGRAL | INTEGRAL/IBAS | 6.6 | faint, single pulse; times in IJD (days), t0 = GBM trigger |

* `data/<name>/`: trimmed FITS event files. All HDUs and keywords of the original files are
  kept; event rows outside the kept interval are removed and GTIs clipped; a HISTORY card
  records the cut.
* `configs/<name>.json`: t0, T90, band, padding (1.5 T90 on each side) and mode
  (auto-calibration) of the hand-made analysis. Any option can be added or overridden on the
  command line; paths in the file are relative to the file.
* `reference.json`: the parameters chosen by hand (N photons/bin, CCF resolution, fit width) and
  the hand-made results (median Monte Carlo σ_CCF, standard deviation of the Monte Carlo lags).
* `run_examples.py`: runs all of them and prints a table against the hand-made analyses.
* `run_injection_test.py`: injected-lag test on GRB 140508A (known delays of 0.05–0.5 s added to
  the 100–1000 keV photons, recovered against 10–50 keV).
* `make_examples.py`: how `data/`, `configs/` and `reference.json` were built from the original
  files (it needs the original, untrimmed files).

## One burst

```bash
# long GRB: N, resolution and fit width from the model trained on long bursts
python3 run_delays.py --config examples/configs/GRB140508A_GBM.json --fit learned --seed 1 --outdir products_v3/examples/GRB140508A

# short GRB: --fit learned picks the model trained on short bursts (catalogue T90 < 2 s)
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --fit learned --seed 1 --outdir products_v3/examples/GRB090510A

# the same short GRB with the parameters chosen by hand
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --nbin 10 --res 0.001 --fit manual --fit-width 0.05 --seed 1 --outdir products_v3/examples/GRB090510A_hand
```

The same analysis with every option written out (the values printed as `learned parameters`
by the first command; identical results with the same `--seed`):

```bash
python3 run_delays.py --files-a examples/data/GRB140508A_GBM/glg_tte_n10_bn140508128_v00_trim.fit --t0 421211037.598066 --tstart 2 --tstop 49 --pad-factor 1.5 --mode autocorr --band-a 10-1000keV --nbin 60 --res 0.001 --fit manual --fit-width 0.1838 --nsim 1000 --seed 1 --outdir products_v3/examples/GRB140508A_full
```

## Is the burst really there?

The auto-calibration on the burst and on an interval of background of the same duration
(20 s before the trigger), with the same parameters:

```bash
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --nbin 10 --res 0.001 --fit manual --fit-width 0.05 --seed 1 --outdir products_v3/examples/presence_burst
python3 run_delays.py --config examples/configs/GRB090510A_GBM.json --tstart=-20.048 --tstop=-19.088 --nbin 10 --res 0.001 --fit manual --fit-width 0.05 --seed 1 --outdir products_v3/examples/presence_background
```

How to read the two results: tutorial, section 6.

## All of them

```bash
# every example, table against the hand-made analyses
python3 examples/run_examples.py --fit learned

# the two GBM bursts as a batch (one sub-folder per burst; table in products_v3/data/_batch_*)
python3 run_batch.py examples/data --only GRB140508A_GBM GRB090510A_GBM --mode autocorr --band-a 10-900keV --fit learned --jobs 2

# injected-lag test (about two minutes, analyses in parallel)
python3 examples/run_injection_test.py
```

Lag between two bands, injected lags, time-resolved lag, 2D lag map, trigger and batch: see the
[tutorial](../TUTORIAL.md). Full commands for every burst: manual, section "Example data".
