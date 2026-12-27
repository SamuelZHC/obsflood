# Interpreting the ObsFlood paper results

The manuscript *Planning reference samples for area estimates from Sentinel-1 flood and burned-area maps* is by Ningsheng Liao, Haocheng Zhao, Bo Peng and Mi Zhu. The software citation and manuscript authorship are recorded separately in [CITATION.cff](../CITATION.cff).

## Which results were prespecified?

| Check | Quantity | What happened |
| --- | --- | --- |
| C1, primary | Share of held-out events covered without additional points | 52/64 floods and 38/42 fires. Floods missed the 82% minimum, so C1 failed. |
| C2 | Mean of event-level coverage over 200 draws at each budget | At 50 and 100 points, Wilson-type and calibrated difference intervals averaged 91–94% across the tested combinations. Both passed the screen. |
| C3 | Mean fraction of the reference hazard missed by the outer extent map | The screen passed with means of 8.1% for floods and 7.6% for burned area. Individual events can have higher losses. |

The nominal level is 90%. Passing the protocol screen does not establish equivalence to that level. The cross-fitting and refitting of calibration parameters limit the direct application of exchangeability arguments. The workflow reports empirical coverage.

## Reading the interval names

- The held-out row named `design-based Normal` uses residuals from the difference estimator. The direct stratified-proportion Wald interval appears in development comparisons.
- Wilson denotes the limit-variance implementation with separate endpoint critical values and no finite population correction. The Yan–Su comparison uses a different formula.
- Wilson and calibrated difference use separate random draws. The calibrated difference and difference Wald intervals share draws.
- The target counts positive observations on scored chips. Repeated locations can contribute more than once. Points in the case figure are illustrative reconstructions.
- The 79% variance reduction concerns the fitted error model after removing its event component. It is not an estimate of the fraction of all real-world errors attributable to a particular mechanism.

## Additional analyses from saved results

At 100 points the Wilson median half-width was within 20% of the predicted total plus one pixel for 24/64 floods and 25/42 fires. Relative to the observed reference total, the counts were 15/64 and 12/42. The latter is a retrospective comparison. Thresholds in the sensitivity table are descriptive.

For the lowest and highest predicted water-share groups, the median absolute half-widths were 4.21 and 8.92 km². The corresponding reference-relative medians were 188.9% and 17.6%. The [development spatial comparison](SUPPORT_SENSITIVITY.md) addresses repeated geographic observations on eligible grids. Neither analysis changes C1–C3.

## Sample budgets and survey checks

The following analyses were added after the held-out evaluation. The archived population counts cover 107 floods and 165 fires on the original observation domain. Both zero-area fires contribute to overall coverage and stopping summaries. Relative-to-reference precision excludes those events.

**Table 2 and Figures 4–5.** For a median half-width within 20% of the reference total, the budgets below allocate 30% of points to mapped hazard and the rest to background. Each entry is a median across events, based on design-median widths within events. Probability-share groups are specific to each hazard. A single draw at one of these budgets may fail to reach the target.

| Development events with positive area | Low share | Middle share | High share |
|---|---:|---:|---:|
| Floods (107) | 1,885 | 245 | 85 |
| Burned areas (163) | 663 | 135 | 79 |

**Tables 3, S26 and S30–S32.** At the same total within each omitted fold, assigning the full predicted median need decreased overall attainment relative to even division. The subsequent square-root rule changed the average by +5.2 percentage points for floods (conditional 95% interval +1.1 to +9.2) and −0.1 for fires (−3.5 to +3.2). Low-share groups gained 18.2 and 10.3 percentage points. High-share groups lost 5.4 and 8.7. These exploratory comparisons use development events. They do not establish equivalence for fires or an optimal strategy. At half the summed requirements, the differences were −4.9 and −5.8 points respectively. The same direction held at one-quarter. We later compared 30 levels per hazard (Tables S31–S32). For floods at 0.90 times the baseline, the pointwise interval for the difference excluded zero. A band over the additional 51-level flood grid included zero at that budget. No general threshold follows from the comparison.

**Tables S27–S28.** In surveys starting at 50 and doubling up to 1,600 points with the Wilson-type interval and 30% allocation, 75.4% of flood surveys and 87.1% of fire surveys on positive-area events reached the stopping criterion based on the current estimate. At the same stopping time, 71.4% and 77.7% met the criterion using the true reference total. In low-share floods, assigning false water labels to background points with probability 0.5% reduced coverage among surveys meeting the stopping criterion from 89.18% to 55.65%. The error rate is a simulation setting.

**Table S29.** A separate curve fitted to equally allocated development samples predicted that 100 points would suffice for 14 held-out floods and 14 fires. Archived widths met the target for 12 and 9 of those events respectively. At 50 points none of the four fires predicted to meet the target did. These checks use summaries from the previously evaluated events. New locations, higher budgets and the stopping rule need their own assessment.

## Evidence and provenance

The public baseline `8b9982a` supported the spatial check with the supplied script. The author-controlled registration refers to private commit `6521440`. Public version `1bc437d` includes earlier plotting and spatial tools. The [attachment instructions](REPRODUCIBILITY.md#manuscript-attachment) map the archived files to the current figures and tables. The original GEOID-Flood revision and complete training environment remain unresolved. See [data limitations](DATA.md) and the [planning methods](METHODS.md#sample-planning).
