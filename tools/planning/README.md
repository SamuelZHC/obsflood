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
3.12.16, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. Run from this
repository's `tools/planning/` directory with the scripts kept together.
Set `ARCHIVE` to the extracted directory containing `development_followup/`.
The scripts recognise both [directory layouts](../../docs/REPRODUCIBILITY.md#manuscript-attachment).
Use a separate extraction for each archive.

```bash
ARCHIVE=/path/to/ObsFlood_Sampling_Data
OUT=/path/to/new_output
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -B planning.py --archive "$ARCHIVE" --out "$OUT/results" --jobs 4
python -B diagnostics.py --archive "$ARCHIVE" --out "$OUT/diagnostics" \
    --results "$OUT/results"
python -B budget_grid.py --archive "$ARCHIVE" --results "$OUT/results" --out "$OUT/grid" --jobs 4
python -B tables.py --grid "$OUT/grid" --diagnostics "$OUT/diagnostics" --results "$OUT/results" --out "$OUT/latex" \
    --heldout "$ARCHIVE/development_followup/tables/heldout_precision.csv"
python -B figures.py --results "$OUT/results" --out "$OUT/figures" \
    --heldout "$ARCHIVE/reviewer_outputs/figure8_s20"
```

The original release describes four commands and contains seven diagnostic files.
The workflow above generates nine diagnostics, including the two allocation files
for Table 3, and adds `budget_grid.py` for Table S32. To use stored results, omit
`--results` from `diagnostics.py` or `budget_grid.py`. They read `planning/results/`
or `planning_20261227/results/` under `ARCHIVE`. Results and diagnostics require
new output directories. Keep all outputs outside the input archive. For tables
and figures use fresh directories to avoid replacing existing files.

## Outputs and interpretation

`planning.py` uses only development counts and cutpoints. It checks its
enumeration against 544 stored results for equal allocation, then writes event
and summary CSVs and an environment record. `tables.py` produces the LaTeX
bodies for Tables 2–3, Tables S21–S25 and S30–S32, and the worked examples. `figures.py` draws
Figures 3–5. Figure 3 uses stored summaries and a historical input folder name.
Figure 5c pools surveys from 41 development floods to distinguish coverage
among all surveys from coverage among those meeting the stopping criterion.

`diagnostics.py` writes nine CSVs. All are post hoc. Each event contributes
equal weight within its analysis group. A is the reference area, N the number of
valid pixels, P the sum of probabilities and H the binary mapped area. All areas
in these definitions use pixel units.

| File | What is evaluated |
|---|---|
| `allocation_events.csv` | Out-of-fold predicted needs, assigned point counts and exact design probabilities by anonymous development event and rule. |
| `allocation_summary.csv` | Table 3 and the allocation sensitivity analyses. The square-root rule uses the continuous prediction before rounding. Paired differences use even division as the reference, with linked-group percentile intervals conditional on the fitted budgets. Priority and price rules can leave points unused under the same cap. Reference-informed and doubled predictions have no paired comparison. |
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
These checks do not validate new budgets, allocations or stopping rules externally.

## Across-event allocation

At baseline, the cap for each omitted fold is the sum of its upward-rounded
predicted needs. Each prediction targets the median relative half-width.
The square-root rule uses the prediction before rounding. The alternative
powers are 0.25 and 0.75. These rules spend the cap using bounded weights and
largest remainders. The priority rules first give each event 25 points and
top up affordable events in order of predicted need, using factors 1.5, 2,
2.5 or 3. The price rules use a smoothed distribution of log residuals in
the fitting folds, with bandwidths 0.10, 0.25 and 0.50 or a nested fit at
0.25. This is a proxy for a median requirement, with no optimality guarantee.

In the allocation files, a suffix such as `@0.5` multiplies the fold cap
and compares against even division at that cap. The cap is rounded and
bounded by 25–6,400 points per event. `P/N` at other caps uses bounded
weights proportional to continuous need. `double` caps individual doubled
predictions without redistributing points. `matched_fold_total` states
whether the event budgets sum to the respective even total in every fold.
All group contrasts use that same overall design, so group totals can differ.
The nested variant estimates residuals by leaving each fitting fold out in
turn. No rule uses the evaluation fold's reference counts except `reference`,
which is a retrospective check only. The intervals condition on fixed
schedules and do not adjust for testing several rules.

### More budget levels

Run `budget_grid.py` to compare even and square-root allocations using only
development stratum counts and the planning results. It accepts a fresh output
directory and runs without first running `diagnostics.py`.
Within each fold we multiply the total by the integer percentage before dividing
by 100 and round to the nearest point, breaking exact ties to even. Omit `--results` to
use the archived planning results. Set `--jobs 1` for a single worker.

- `grid/budget_grid.csv` gives both policies at 30 multiples for each hazard.
  Table S31 already covers five levels, so Table S32 shows only the other 25.
- `grid/flood_detail.csv` checks 51 flood budgets from 0.50 to 1.00 in steps of
  0.01. It shares 11 levels with the first file. The table generator checks
  the common rows for agreement.

The quantity compared is mean single-survey attainment. Differences are
square root minus even in percentage points. Columns `lo_pp` and `hi_pp`
are pointwise percentile limits from 2,000 resamples of linked groups.
For `grid_lo_pp` and `grid_hi_pp`, keep each resample common across all
51 flood levels, centre the contrast at each level, and take the 95th
percentile of the largest absolute deviation across levels as the band
radius. This exploratory band is conditional on the fitted curves and
allocations. It covers only that grid. It excludes selection of rules,
refitting and transfer to other data.
