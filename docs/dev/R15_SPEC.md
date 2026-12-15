# Round 15: contract

Written on 2026-11-20, after the confirmation read of round 14. Round 15 closes what a submission of the main study
(line B) still lacks. It adds stages to the round-12 package and run (`obsflood/r12`, run `r12_full`). It reads no
protected label, changes no verdict of rounds 12 to 14 and has no gate: every check is reported.

## 1. What is added and why

| Stage | Check | Purpose |
|---|---|---|
| `noise` | R9 | Rounds 13 and 14 take the label of a drawn reference point as correct. This stage measures what wrong reference labels do to the two label-assisted intervals that the confirmation read confirmed |
| `dropout` | R10 | Monte-Carlo dropout was named as a missing baseline in round 12 (the base network has no dropout layer). It is trained and reported |
| `wilson` | R11 | The interval called "stratified Wilson" in round 14 was written from memory. Checked against the literature it is a variant. The published forms are computed next to it |
| `posthoc` | E1, exploratory | The label-free interval failed check C1 on the sealed flood events. This stage breaks that result down; it is exploratory and changes nothing |
| `figures` | none | The figures of the study, drawn from the tables of the stages in one format |

## 2. Stage `noise` (R9)

Tested development events of the primary scope of each hazard, design of round 13 (two strata by the hard map, equal
allocation), budgets 50 and 100, 200 draws per event. The label of a drawn point is changed with probability e in
{0, 2, 5, 10} %, in three ways: symmetric (any label is flipped), omission (a hazard label becomes background),
commission (a background label becomes hazard). The same points and uniform numbers serve every rate. Intervals:
stratified Wilson (the variant of round 14) and the difference estimator calibrated across events, whose bounds
come from calibration events drawn with correct labels (they carry complete labels; only the tested event's points
are an interpreter's). Coverage is judged against the labelled area.

Reported: coverage with its bootstrap interval over linked groups, median half-width, median error of the estimate.

## 3. Stage `dropout` (R10)

For the primary scope of each hazard, one network per outer fold with the architecture, inputs, recipe, folds and
training seed of the base stage, and channel dropout of rate 0.2 on the output of every decoder block. A tested
event is predicted by the network that never saw its fold, 20 times with dropout on. Interval: mean -+ t sd
sqrt(1 + 1 / T) over the passes of the summed hazard probability, as for the ensembles of round 12. The
probabilities are those of the network as trained (no cut, no temperature). Reported: coverage, median relative
width, event IoU with dropout off next to that of the base stage.

Not done: a stochastic segmentation network (it needs its own training recipe); it stays named as missing.

## 4. Stage `posthoc` (E1, exploratory)

Reads the stored rows of the confirmation read, the chip metadata of the two confirmation sets and the event tables
of the development events; opens no label and fits nothing. For check C1: coverage by dataset, label source, outer
fold, tercile of the predicted share and presence of hazard in the labels; the direction of the misses; the units
with a miss and the coverage with each unit left out; quantiles of the signed score against those of the
development events. Outputs are counts and means; no event, cluster or tile name is written.

Whatever this stage shows was looked for after the result was known. It may be reported as an exploratory
description. No interval changed on its account may be called confirmed by these events, and the verdict of C1
(fail) stands.

## 5. Stage `wilson` (R11)

| Form | Definition |
|---|---|
| limits at the bound (this study; the interval of R7, C2 and R9) | bounds = sum of W_h x Wilson limit of stratum h at a critical value g; g solves g = z sqrt(sum W_h^2 v_h) / sum W_h sqrt(v_h) with v_h at the limit itself, separately for each bound |
| Yan and Su (2010) | the same sum with one g for both bounds, in closed form, v_h = phat_h (1 - phat_h) / n_h at the sample proportions; g = z when no stratum has a sample variance (the formula is then 0 / 0) |
| summed stratum bounds ("sumstrat") | the same sum with g the Normal quantile of a fixed stratum level, the proposal of Stehman and Xing (2022, equations 13 and 14). They work at a nominal 95 % and take the strata at 85 % or 90 %; here, at a nominal 90 %, the stratum levels with the same ratio of critical values (77.3 % and 83.2 %) and 80 % |

Sources: Yan and Su (2010) was read in restatements only (the function `prop_strat_wilson` of the R package `tern`,
a statistical analysis plan and a conference text that give its equations), which agree with each other; the
article itself could not be obtained. Stehman and Xing (2022) was read in full on 2026-11-20, after this contract
was first written and before the stage ran with the stratum levels above (they replaced 70, 80 and 90 %, chosen
before the article was read).

All forms on the draws of R7 (same generator key), tested development events of the primary scopes, budgets of R7.
Reported like R7, with the share of draws in which no stratum has a sample variance.

## 6. Stage `figures`

Draws from the CSV files of the other stages and computes nothing. Widths 90, 140 or 190 mm; a sans-serif face at
8 pt (7 pt ticks and legends); a colour-blind-safe palette in which series also differ by marker or line style;
panels lettered; no title inside the artwork. Each figure as PDF (vector), PNG and TIFF at 600 dpi, with its numbers
in a CSV file of the same name. A figure whose tables are absent is left out and named.

| File | Content | Tables |
|---|---|---|
| `fig_ladder` | coverage against median relative width of every interval, both hazards | `intervals/ladder.csv`, `dropout/summary.csv` |
| `fig_levels` | measured coverage against the nominal level | `intervals/coverage_by_level.csv` |
| `fig_events` | the two-sided interval of every development event with its labelled area, in km2 | `intervals/events.csv` |
| `fig_points` | coverage and half-width against reference points per event | `design/seed_means.csv` |
| `fig_wilson` | the forms of the stratified Wilson interval | `wilson/summary.csv` |
| `fig_noise` | coverage under wrong reference labels | `noise/summary.csv` |
| `fig_confirmation` | the confirmation read next to the development events | `confirm/summary.csv` and the development tables |
| `fig_scaling` | predicted and observed spread of the log-area score by unit | `budget/scaling.csv` |
| `fig_workflow` | a diagram of the design (no data) | none |
| `fig_map` | the centres of the development and of the unseen events; coordinates rounded to 0.1 degree in the CSV file, no name; a land outline when a GeoJSON file of one is given | the designs, the metadata of the confirmation chip sets |

## 7. Changes

None.
