# Interpreting the ObsFlood paper results

The manuscript *Coverage and precision of area intervals for Sentinel-1 flood and burned-area maps* is by Ningsheng Liao, Haocheng Zhao, Bo Peng and Mi Zhu. The software citation and manuscript authorship are recorded separately in [CITATION.cff](../CITATION.cff).

## Which results were prespecified?

| Check | Quantity | What happened |
| --- | --- | --- |
| C1, primary | Share of held-out events covered without additional points | 52/64 floods and 38/42 fires. Floods missed the 82% minimum, so C1 failed. |
| C2 | Mean of event-level coverage over 200 draws at each budget | At 50 and 100 points, Wilson-type and calibrated difference intervals averaged 91–94% across the tested combinations. Both passed the screen. |
| C3 | Mean fraction of the reference hazard missed by the outer extent map | The screen passed with means of 8.1% for floods and 7.6% for burned area. Individual events can have higher losses. |

The nominal level is 90%. Passing the protocol screen does not establish equivalence to that level. The cross-fitting and refitting of calibration parameters limit the direct application of exchangeability arguments. The published workflow reports empirical coverage.

## Reading the interval names

- The held-out row named `design-based Normal` uses residuals from the difference estimator. The direct stratified-proportion Wald interval appears in development comparisons.
- Wilson denotes the limit-variance implementation with separate endpoint critical values and no finite population correction. The Yan–Su comparison uses a different formula.
- Wilson and calibrated difference use separate random draws. The calibrated difference and difference Wald intervals share draws.
- The target counts positive observations on scored chips. Repeated locations can contribute more than once. Points in the case figure are illustrative reconstructions.
- The 79% variance reduction concerns the fitted error model after removing its event component. It is not an estimate of the fraction of all real-world errors attributable to a particular mechanism.

## Additional analyses from saved results

At 100 points the Wilson median half-width was within 20% of the predicted total plus one pixel for 24/64 floods and 25/42 fires. Relative to the observed reference total, the counts were 15/64 and 12/42. The latter is a retrospective comparison. Thresholds in the sensitivity table are descriptive.

For the lowest and highest predicted water-share groups, the median absolute half-widths were 4.21 and 8.92 km². The corresponding reference-relative medians were 188.9% and 17.6%. The [development spatial comparison](SUPPORT_SENSITIVITY.md) addresses repeated geographic observations on eligible grids. Neither analysis changes C1–C3.

The public baseline is `8b9982a`. The author-controlled registration refers to the separate historical commit `6521440`. The manuscript attachment supplies stored summaries, counts, scripts and digest records. See [reproducibility](REPRODUCIBILITY.md) for file requirements and [data](DATA.md) for restrictions on extrapolation. The original GEOID-Flood revision and complete training environment remain unresolved.
