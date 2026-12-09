# Leaky Audits

Does data leakage distort fairness and predictive-multiplicity audits? Each audit is
scored against a pristine holdout no pipeline touches; the leakage effect is the
paired difference in audit error between a leaky and a clean pipeline.

## Run

```bash
pip install -r requirements.txt
python leaky_audits.py --dataset compas --mode random   --seeds 30   # ~4 min on 2 cores
python leaky_audits.py --dataset compas --mode temporal --seeds 30
python export_acs.py          # needs census.gov access; move the two .csv.gz files into data/
python leaky_audits.py --dataset income     --mode temporal --seeds 30   # ~25 min on 2 cores
python leaky_audits.py --dataset employment --mode temporal --seeds 30   # ~30 min
python analyze.py --fig fig_main results/compas_random.csv results/income_temporal.csv results/employment_temporal.csv
python analyze.py --fig fig_compas_temporal results/compas_temporal.csv
```

`analyze.py` writes `results/summary_<fig>.txt` (every number in the report),
`results/*_effects.csv`, `results/*_flips.csv` and `results/<fig>.pdf`.
Report Figure 1 = `fig_main`, Figure 2 = `fig_compas_temporal`.

## Files

- `leaky_audits.py` – splits, four leakage mechanisms (L1.2 target encoding, L1.4 duplicates,
  L2 label proxy, L3.1 temporal) x 3 severities, 40-model pool, fairness/multiplicity metrics,
  ExponentiatedGradient comparison.
- `analyze.py` – paired bootstrap CIs, noise floor, flips, figure.
- `export_acs.py` – one-off ACS export via folktables.
- `run_pilot.py` – superseded phase-1 pilot (kept for the record; its audit error compares two
  different models and should not be used).

COMPAS is restricted to screenings before 2014-04-01: later rows in the public file have a
0.84 recidivism rate (vs ~0.38) because they are mostly people who reoffended within the
shorter follow-up.

`results_unfiltered_compas/` – earlier COMPAS run without the date filter (source of the 24 pp clean temporal accuracy error quoted in the report).
