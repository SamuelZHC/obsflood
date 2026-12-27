# Methods and interpretation

ObsFlood evaluates uncertainty intervals for the area assigned by a reference product to water or burned area on the scored image chips of an event. We use archived labels to ask how many points a survey might need, how to allocate points between strata and when a survey could stop. The evaluation is empirical.

## Target and metrics

Each chip has 256 × 256 pixels at 10 m resolution. At most 64 eligible chips per event are selected by a deterministic hash. The scored domain uses the input-valid and reference-valid masks described in [DATA.md](DATA.md).

For that domain, `N` is the number of valid observation pixels, `A` the number with a positive reference label, and `P = sum(p_i)` the sum of calibrated map probabilities. `H` denotes the number of pixels in the thresholded hazard map. These are different quantities: `P` is the predicted area used to scale widths, while `H` defines the sampling strata. Multiplying a pixel count by 0.0001 converts it to km².

The original results count pixels with their chip identities. Repeated or partly overlapping chips may count the same location more than once. They do not necessarily represent the area of a unique geographic union. The domain is also not the complete disaster footprint. The reference target can include permanent water, and reference acquisition times may differ from the SAR overpass. Development-only support audits are described in [DATA.md](DATA.md); they do not revise the frozen confirmation results.

For an interval `[L, U]`, the half-width is `w = (U - L) / 2`. The historical evaluation uses the predicted-area scale

```text
hP = (U - L) / (2 * (P + 1 pixel)).
```

The planning analysis uses `hA = w / A` when `A > 0`. A survey can compare `w` with its current estimate `A_hat` during sampling. The full reference area `A` is available only for retrospective evaluation. For grouped width summaries, compute the median over draws within each event and then the median over events.

| Reported quantity | Random element | Meaning |
|---|---|---|
| Event coverage, without points | New event | Fraction of events whose reference area is inside the interval |
| Mean draw coverage, with points | Stratified sample within an event, then events | Each event's fraction of covered draws, averaged equally over events |
| Outer-map missed share | New event | Fraction of reference-positive pixels outside the outer map, averaged over events |

Two hundred draws of one event do not constitute two hundred independent disaster events. Resampling linked groups for an evaluation interval does not make calibration scores exchangeable.

## Mapping and calibration

The primary mapper is a U-Net with an ImageNet-pretrained ResNet-50 encoder. Its six channels are post-event VV/VH, pre-event VV/VH and two change channels. Flood change channels use the pre-event archive spread; burned-area changes use a fixed 1.5 dB scale. The training recipe is in [configs/r12.yaml](../configs/r12.yaml). The recorded study used three training seeds and a second architecture trained from scratch; source- and time-fold comparisons are development analyses.

Linked groups remain whole when assigned to folds: five folds for floods and three for burned area. An outer model excludes its test fold. An inner model excludes both that fold and one calibration fold. Inner models therefore train on `k−2` folds and outer models on `k−1`; this difference matters when interpreting calibration.

One threshold per flood collection and one temperature per fold are fitted from calibration events. The calibrated logit is `(logit − threshold) / temperature`; positive calibrated logits define the hard map. The same calibration events are subsequently used for interval scores. There is no separate probability-calibration split in the frozen pipeline.

## Interval constructions

**Pixel and ensemble baselines.** The independent-pixel baseline sums Bernoulli variances. Ensemble intervals use the spread of predicted areas across models, flips, training seeds or dropout passes. These are the particular constructions tested here; their poor coverage does not establish failure of every spatial uncertainty or Bayesian method. The dropout baseline did not receive the same threshold and temperature calibration. Similar IoU does not rule out a different area bias.

**Event-level interval.** The score is `log(A + c) − log(P + c)`, with `c = 1 pixel` for the primary interval. Lower and upper score order statistics are transformed back to the area scale and clipped to `[0, N]`. Symmetric, tuned-start and adaptive alternatives are comparators. The score construction is motivated by conformal prediction, but guarantees in an ideal exchangeable setting do not automatically apply to the implemented pipeline: model training sizes differ, calibration parameters are fitted on score events, and events within a linked group may be dependent. Interpret its measured coverage empirically.

**Reference-point design.** The hard map divides valid pixels into mapped hazard and background. Samples are drawn uniformly without replacement within each stratum. The frozen design allocates half the points to each stratum, with the extra point in the background when the budget is odd. A stratum smaller than its allocation is taken completely and the remainder is reassigned. Empty strata receive no samples. Reference points are sampled from existing masks; they are not an independent field-interpretation trial.

**Limit-variance stratified Wilson-type interval.** The implementation in [`design.py`](../obsflood/r12/design.py) combines Wilson bounds with stratum weights. Its lower and upper bounds use separate critical values, `g_L` and `g_U`. For each endpoint, the variance is evaluated at that endpoint and the critical-value equation is solved by 60 bisection iterations over `[z / sqrt(number of active strata), z]`.

- An empty stratum contributes zero weight.
- A completely sampled stratum contributes its known area and zero width.
- A nonempty stratum with no samples contributes its full unknown range; its point estimate is undefined.
- If every endpoint variance is zero, the critical-value ratio uses `g = z`.
- The frozen setting has `fpc=False`; the optional finite-population adjustment is a different setting.

This limit-variance form differs from the published Yan–Su form, which evaluates the variance at sample proportions. The discrepancy was recognized after confirmation; the frozen form and its results are retained. No universal coverage guarantee is claimed. Exact finite-population checks can exhibit undercoverage for particular populations, even when the average across the study's events is close to nominal.

**Calibrated difference estimator.** This starts with the sum of binned map probabilities and adds stratum-weighted sampled residuals `y − p`. Its studentized errors are calibrated across fully labelled past events, using repeated draws per calibration event. Ideal hierarchical-conformal arguments concern a fixed exchangeable scoring rule; the implementation is evaluated empirically for the same reasons as the event-level interval.

**Two different Normal/Wald baselines.** The direct stratified-proportion Wald interval uses sampled labels only and is computed in the development `design` stage. The confirmation rows named `design-based Normal` instead use the **difference estimator and its residual variance**. These rows must not be labelled as the direct stratified-proportion Wald interval. The difference-estimator variants share their draws; Wilson uses the same design and budget with a separate random stream. Event summaries can be compared event by event, but the two methods are not paired on identical point draws.

**Outer extent map.** A threshold is selected using the conformal risk-control rule. Its ideal target is an expected missed share, not a maximum loss for each event. The implemented cross-fitting has the qualifications above. C3 is a companion spatial product, distinct from an area-total interval.

## Frozen confirmation and subsequent analyses

The confirmation record binds commit `6521440da62129e0a9feb61a96dd3c2306ecb180`, the protocol, resolved configuration and pipeline files. The original read occurred on 19 November 2026. The record and repository history were author-controlled; matching hashes are evidence of consistency, not an independent timestamp certification. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for verification and availability.

| Check | Frozen criterion | Recorded outcome |
|---|---|---|
| C1: two-sided interval without points | Coverage ≥82%, with bootstrap upper endpoint ≥90%, for both hazards | Failed: floods 52/64 (81.25%); burned area 38/42 (90.48%) |
| C2: Wilson and calibrated difference, 50 and 100 points | Same screening criterion, for every specified combination | Passed; mean draw coverages approximately 91–94% |
| C3: outer extent map | Mean missed share ≤0.13 for both hazards | Passed; approximately 0.081 floods and 0.076 burned area |

These are prespecified screening rules, not equivalence tests proving 90% population coverage. C1's failure is retained. Its flood bootstrap interval includes 90%, so it also does not establish a statistically resolved departure from 90%.

At 100 points, Wilson's event-median half-width was within 20% of the predicted-area scale for only 24/64 held-out floods and 25/42 held-out burned-area events. Coverage and precision must therefore be reported together. Stored-result, alternative-allocation, label-noise and geographic-support audits added later are exploratory and do not replace the registered checks.

The error-budget analysis is descriptive: its event/chip/block variance components belong to a fitted logit-offset model. A normal prior makes offset fitting MAP/penalized estimation; the fitted sum need not equal the reference total exactly. Removing an event component reduced the model's predicted log-area variance by about 79% on floods; this is not a direct physical attribution of 79% of observed map error.

## Sample planning

[Planning code](../tools/planning/) uses original observation counts on the subset that passed the development support checks. The calibration and confirmation workflows above stay frozen. Planning and its diagnostics are exploratory.

### Fixed budgets and allocation

The two strata contain pixels labelled as hazard or background by the map. Allocate `floor(f n)` of `n` points to mapped hazard and the balance to background, with the small-stratum rules above. At fixed budgets from 25 to 6,400 points, the two stratum counts of sampled reference-positive pixels follow independent hypergeometric distributions. The code enumerates their joint probabilities. It drops at most `1e-9` probability in the tails per stratum and renormalizes. For the limit-variance interval, planning uses 60 bisections up to 400 points and 40 for higher budgets and the stopping simulations.

For each event, the budget targets a **median** half-width of `0.2 A`. The code interpolates log relative half-width against log budget. Group summaries keep out-of-range values below 25 or above 6,400. A paired ratio uses events for which both designs yield budgets inside that range. The target describes typical interval precision over repeated draws. A single interval may be wider than the target even if it contains the reference total.

### Before sampling

With a fixed observation domain, `P/N` is the mean map probability. Separate flood and fire terciles from all development events define the share groups. An observation on a boundary enters the higher group, with a relative comparison tolerance of `1e-6`. The planning curve relates log budget to log share by median regression, restricting fitted values and targets to the budget range. Prediction checks keep linked groups together and refit the relationship outside each evaluated fold.

The `H/N` curve is fitted separately on events where a mapped class exists. Its input is the fraction of pixels the map assigns to the hazard. Do not apply probability-based group cutpoints to this fraction. For `H = 0` the model with a negative exponent is undefined. Sample the single nonempty stratum. Table S26 compares fixed budgets using the development design, including a comparator distributing the same total points evenly within each evaluated fold.

### Sharing the same total across events

Each omitted fold spends the sum of the rounded-up predicted needs for that hazard. The original comparison used the predictions directly or distributed this total evenly. After seeing the difference we added weights equal to the square roots of the **continuous** predictions clipped to 25–6,400. Scale within each fold, cap each allocation to the same range and distribute leftover points by descending fractional remainder, breaking ties by anonymous event key. This weighting minimises mean squared relative half-width under the approximation that it is proportional to predicted need divided by budget. It need not maximise the number of events reaching a width target.

We also examined 0.25, 0.5, 2 and 4 times the fold total. At the two smaller budgets, even division outperformed square-root weighting on average for both hazards. Priority and price rules sometimes left points unused under the same cap. See the [algorithm notes](../tools/planning/README.md#across-event-allocation).

The subsequent comparison at 30 levels per hazard and a finer flood grid is documented in the [budget grid notes](../tools/planning/README.md#more-budget-levels).

The comparison using interpolated reference-informed needs and the one doubling predicted needs spend different totals. They are separate checks. New analyses do not change any prespecified conclusion. See Tables 3, S26 and S30–S32.

### During and after sampling

Keep all previous points and double the sample from 50 to 1,600. Stop when `w <= 0.2 A_hat` or the cap is reached. Coverage includes capped surveys that missed the tolerance. The simulations retain the first label assigned to a point, including when studying simulated errors. The diagnostics compare the stopping criterion with `w <= 0.2 A` on positive-area events. The Yan–Su sensitivity analysis also tests assigning 30% of points to mapped hazard for low and middle probability shares and 50% for high shares.

The separate equal-allocation check fits a development curve for the original 50% allocation and compares predicted and observed attainment at 50 and 100 points using archived event summaries. Those summaries cannot establish how the 30% allocation, higher budgets or sequential rule would perform on held-out events.

## Code map

The public command is `python -m obsflood paper`. Internal names `r12`, output directory `r12_full`, and configuration keys `r12.*` are retained for compatibility with recorded results, not as separate user workflows.

| Implementation | Role |
|---|---|
| `r12/core.py`, `stages.py`, `cli.py`, `report.py` | Run context, dependency graph, compatibility command and result reports |
| `r12/base.py`, `calib.py`, `hazards.py`, `protocols.py` | Fold models, probability calibration, burned-area inputs and alternative split designs |
| `r12/events.py`, `tables.py`, `units.py` | Cached prediction/label histograms and event or sub-event readings |
| `r12/methods.py`, `intervals.py`, `conformal.py`, `naive.py` | Interval formulae, development evaluation and baseline ladder |
| `r12/assisted.py`, `labels.py`, `design.py`, `wilson.py` | Sampling, difference estimators, direct design intervals and Wilson variants |
| `r12/extent.py`, `levels.py` | Inner/outer spatial products and nominal-level diagnostics |
| `r12/mixed.py`, `scale.py`, `budget.py`, `headroom.py`, `physics.py`, `explain.py` | Descriptive error models, variance scaling and covariates |
| `r12/confirm.py`, `preflight.py`, `sealed.py` | Frozen registration, protected-read checks and stored confirmation results |
| `r12/record.py`, `paper_audit.py` | Read-only-source record export/verification, stored-result summaries and explicitly scoped development-support audits added after the original read |
| `r12/noise.py`, `dropout.py`, `posthoc.py`, `sens.py`, `alloc.py` | Label perturbations, additional baselines and development/stored-result analyses |
| `r12/contrast.py`, `decide.py`, `figures.py`, `viz.py`, `plots_area.py` | Aggregation, original decision rules and figures |
| `core/`, `learn/`, `chips/` | Shared stage execution, grouping, network training and chip-set construction |
| `corpus/`, `inputs/`, `labels/`, `measure/`, `qa/`, `models/`, `data/` | Data ingestion, raster preparation, label guards, frozen measurement support, quality checks and shared model/data utilities |
| Top-level `config`, `runtime`, `io`, `schema`, `store`, `freeze`, `ledger`, `reserve`, `geo`, `native`, `evidence`, `console`, `synth`, and `evaluate/` | Configuration, paths, persistence, provenance/access controls, geometry, environment checks, logging, synthetic fixtures and timing support |
| Top-level `cli.py`, `__main__.py`, package initializers | Public command dispatch and Python package entry points |

Earlier research directions and historical guides belong to the local `legacy/` archive and are excluded from the clean public export. The working-tree protocol files remain at `docs/dev/*_SPEC.md` because execution code refers to those paths. They are not all byte-identical to the protocol at registration: the current R14 file includes a later explanatory note. Verification of the original read requires the exact registration-bound protocol/configuration snapshots, separately from these working-tree documents.

`configs/r12.yaml` inherits `core.yaml`, which in turn uses the shared data configuration. The retained `core.yaml`, `data.yaml` and `smoke.yaml` also support metadata/configuration digests and test fixtures; their presence is an active dependency, not an obsolete research direction. The implementation and accompanying documentation use the [MIT License](../LICENSE); software citation metadata is in [CITATION.cff](../CITATION.cff).
