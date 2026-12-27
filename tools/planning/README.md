# Planning reference samples

These scripts reproduce the exploratory sample planning analyses for Sentinel-1
water and burned-area maps. They use anonymous counts and event summaries from
[ObsFlood_Sampling_Data.zip](https://github.com/SamuelZHC/obsflood/releases/tag/sampling-data-2026-12-27)
or `ObsFlood_Reproducibility_Materials.zip`. They run on CPU without image files or
model weights. They do not reproduce the original model training or turn these
analyses into prespecified tests.

## Commands

Use Python 3.11 or newer with NumPy and SciPy. Drawing figures also requires
Matplotlib and the Liberation Sans font. One tested environment used Python
3.12.16, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. Run from this script
directory (either `tools/planning/` or `planning_20261227/` in the attachment).
The archive path must contain `development_followup/`. Set the two paths first.

```bash
ARCHIVE=/path/to/ObsFlood_Sampling_Data
OUT=/path/to/new_output
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -B planning.py --archive "$ARCHIVE" --out "$OUT/results" --jobs 4
python -B diagnostics.py --archive "$ARCHIVE" --out "$OUT/diagnostics" \
    --results "$OUT/results"
python -B tables.py --diagnostics "$OUT/diagnostics" --results "$OUT/results" --out "$OUT/latex" \
    --heldout "$ARCHIVE/development_followup/tables/heldout_precision.csv"
python -B figures.py --results "$OUT/results" --out "$OUT/figures" \
    --heldout "$ARCHIVE/reviewer_outputs/figure8_s20"
```

To recompute only the diagnostics, omit `--results` from the diagnostics command. The
default is `$ARCHIVE/planning_20261227/results`. Results and diagnostics require
new output directories. Keep all outputs outside the input archive. For tables
and figures use fresh directories to avoid replacing existing files.

## Outputs and interpretation

`planning.py` uses only development counts and cutpoints. It checks its
enumeration against 544 stored results for equal allocation, then writes event
and summary CSVs and an environment record. `tables.py` produces the LaTeX
bodies for Tables 2–3, Tables S21–S25 and the worked examples. `figures.py` draws
Figures 3–5. Figure 3 uses stored summaries and a historical input folder name.
Figure 5c pools surveys from 41 development floods to distinguish coverage
among all surveys from coverage among those meeting the stopping criterion.

`diagnostics.py` writes seven CSVs. All are post hoc. Each event contributes
equal weight within its analysis group. A is the reference area, N the number of
valid pixels, P the sum of probabilities and H the binary mapped area. All areas
in these definitions use pixel units.

| File | What is evaluated |
|---|---|
| `planner_comparison.csv` | Recheck fold predictions in Table S24 and count errors exceeding a factor of two. Targets and predictions are clipped to 25–6400. The formula with the event's own accuracies is an oracle comparison. |
| `budget_check.csv` | Evaluate single-draw width, coverage and joint success at budgets rounded up from fold predictions. Use the Wilson-type interval with 30% assigned to mapped hazard. The common budget is the exponentiated median log need in the other folds. The matched comparator spends the P/N curve's exact total within each omitted fold of each hazard, dividing it evenly across events, with one remainder point each in ascending anonymous-key order. |
| `matched_difference.csv` | P/N minus matched probability of meeting the reference-relative width target in percentage points. The two designs share a total within each fold, though totals may differ within share groups. Percentile intervals resample whole linked groups within the row 2,000 times with fixed curves and budgets. |
| `stopping_comparison.csv` | Compare the width test using the current sample estimate with a retrospective test using A. Surveys start at 50 and double up to 1,600. Both fixed 30% and low/middle/high 30/30/50% designs are evaluated for both interval forms. The two zero-area fires enter operational summaries. Reference-relative metrics are blank when their denominator includes a zero-area event. |
| `low_group.csv` | Pool the 2,000 surveys per low-share flood, varying only false positives. Conditional coverage divides the sum of joint coverage-and-stop frequencies by the sum of stopping-criterion frequencies. |
| `binary_groups.csv` | Count empty mapped strata and assignment changes if P/N cutpoints were applied to H/N. A map with H = 0 has only the background stratum and cannot use the H/N power curve. |
| `equal_budget_comparison.csv` | Fit a separate equal-allocation P/N curve on development events, then compare its budget classification with archived held-out event medians at 50 and 100 points. The original 30% curve is inapplicable here. |

The fixed-budget criterion is half-width at most 20% of A. The stopping rule
uses 20% of the current estimate instead. Coverage always refers to inclusion
of A, even for surveys that reach the cap before meeting the criterion.

Only the last diagnostic uses held-out summaries. Its 95% intervals resample
whole linked groups 2,000 times, holding the fitted curve fixed. Undefined
ratios are excluded from percentiles and counted separately. Intervals for
ratios observed at 0% or 100% are omitted to avoid degenerate bounds.
Neither check validates new budgets, allocations or stopping rules externally.
