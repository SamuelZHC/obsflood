# Round 12: contract

Written on 2026-11-18, before any round-12 model was trained. The rules below are fixed before a full-profile run;
a change after that is recorded in section 9 with its date and reason, and the affected verdicts are marked.

## 1. Question

Round 11 left three results for the main study (line B): intervals for the mapped hazard area built from pixels are
not calibrated; a split-conformal interval with the event as the unit is valid but about three times as wide as the
predicted area and under-covers the events with little hazard; the mixed-effects error model does not make it
sharper. Round 12 asks whether there is an event-level interval that is

1. markedly sharper than the symmetric one at the same coverage (gate M1),
2. sharper still when it adapts to label-free descriptors of the event (gate M2),
3. valid within groups a user can form without labels (gate M3),
4. stable when the base models are retrained (gate M4),
5. and how it behaves under a second architecture, an unseen label source and a later period (M5, reported),

and whether the variance components of the error explain the width that remains (gate M6).

The round also repeats the measurements of round 11 on the new folds (B0, D1, B1, B2, B3, B4, B5); they keep their
round-11 rules and their names.

## 2. Data, folds and scopes

Chip sets: the flood corpus `corpus_dev` with the reference sets, and burned area `fire_s1` (the train and
validation parts of ImpactMesh-Fire). The sealed corpus events and the official test part of ImpactMesh-Fire stay
closed: the stage `sealed` counts tiles and reads no label.

**Folds.** Whole linked groups per fold, balanced by the number of events first and by chips second (round 11
balanced by chips, which left one flood fold with a single event). Five folds for floods, three for burned area.
The folds do not depend on the training seed.

**Views and the cross-fitting rule** are those of round 11: with k folds, k outer models and k(k-1)/2 inner models;
an event of fold f is predicted for a user by the outer model of f; anything fitted "on the training events of fold
f" reads those events through the inner models that saw neither their fold nor f.

**Scopes.** A scope is one set of fold models with its calibration.

| Scope | Stages | What changes |
|---|---|---|
| floods, burned area (primary) | `base`, `calib`; `fbase`, `fcalib` | training seed 0, U-Net with a ResNet-50 encoder (ImageNet weights) |
| seeds 1 and 2 | `base_s1` ... `fcalib_s2` | the training seed (initial weights, sampling, augmentation); same folds |
| second architecture | `base_arch` ... `fcalib_arch` | a Vision Transformer trained from scratch; same folds, seed 0 |
| folds by label source (floods) | `base_source`, `calib_source` | one fold per label source: the sources with the most events (at most five, at least eight events each) get a fold, the others share one |
| folds by time (floods) | `base_time`, `calib_time` | four consecutive blocks of time with equal numbers of events; undated linked groups are left out |

With folds by label source, for an event whose source lies wholly in its fold, the outer model, the inner models
behind its calibration events, the cut and the temperature are all fitted without an event of that source (its cut
is then the global cut of the fold). A linked group that mixes sources goes to its majority source; the minority
events are counted and the stress test reads the wholly held-out sources apart.
With folds by time, everything used for the last block is earlier in time: the last block is the forward test.

The measurements B0 to B5 and D1 and the gate M6 run on the primary scopes only.

## 3. Stages

`env → chips → groups → hazards → (base, calib) for every scope → scale → headroom → naive → conformal → mixed →
tables → intervals → budget → labels → sealed → report`

## 4. The target and the event table

For an event: N scored (labelled) pixels, A hazard pixels in its labels, P the sum of the calibrated probabilities
of the outer view (the predicted area). The stage `tables` writes for every scope the event table: per event and
reading P and the label-free descriptors, per event A, and the members of the view and flip ensembles.

Descriptors (all computed from the map on the scored pixels, none from a label):

| Group | Descriptor |
|---|---|
| area | log of (predicted area + start) / scored pixels; log scored pixels; log number of chips |
| pixel uncertainty | log (sum of p(1-p) / P); log (P / area of the hard map); share of pixels with a centred logit within one unit of the cut |
| spatial | standard deviation of the predicted hazard share over the chips |

The spread of the area over the cross-fitted views of an event is not a descriptor: for a calibration event those
views include models trained on the tested fold, which the cross-fitting rule forbids. It remains a baseline.

## 5. Methods

Score: s = log(A + c) − log(P + c), c = max(1 pixel, κ N). κ is chosen per outer fold among {0, 1e-5, 1e-4, 1e-3,
1e-2} on the calibration events only, as the value with the smallest median width of the two-sided interval when
every calibration event is calibrated on the other inner folds.

All event-level intervals are cross-validation+ on the signed score over five inner folds of whole linked groups
(`obsflood/r12/methods.py`). Without a model this is split-conformal calibration with two tails.

| Name | Construction |
|---|---|
| symmetric (round 11) | quantile of the absolute score, c = 1 pixel: the reference of M1 |
| two-sided | two tails of the signed score, c = 1 pixel |
| **T**: two-sided, started log | two tails, c = max(1, κ N) |
| **TM**: by predicted share | T calibrated within the tercile of the predicted hazard share (cut points from the calibration events); a tercile with too few calibration events for the level uses all of them |
| adaptive: location | ridge regression of the score on the descriptors |
| **AD**: adaptive, location and scale | ridge regression of the score, and of the log absolute residual, on the descriptors; the fitted scale is clipped to its 5 % to 95 % range on the fitting events |
| quantile regression | conformalised quantile regression in CV+ form, linear and gradient boosting (comparators) |

Ridge penalties are chosen among {0.1, 1, 10, 100} by leave-one-out error on standardised descriptors.

Baselines that do not use the event as the unit: independent pixels; the t interval over the cross-fitted views;
over the four flips of the outer model; over the three training seeds (a deep ensemble); conformal sets of pixels
(stage `naive`); conformal chip intervals summed over the event.

Not in this pilot: a stochastic segmentation network (it needs its own training recipe) and Monte-Carlo dropout
(the base network has no dropout layer). Both are named as missing baselines in the report.

Relative width of every interval: (upper − lower) / (P + 1 pixel). Nominal level 90 %.

## 6. Gates

"Mean" is the mean over the training seeds of a hazard. A gate judged on fewer than 60 events of a hazard is undetermined. A gate needs floods and burned area; with one of them
missing it is undetermined unless the hazard that is present fails it.

| Gate | Rule |
|---|---|
| M1 | Mean coverage of T between 85 % and 95 %, and mean median width of T at most 0.60 of that of the symmetric interval, on both hazards |
| M2 | Mean coverage of AD between 85 % and 95 %, and mean median width of AD at most 0.85 of that of T, on both hazards |
| M3 | A candidate (T, TM, AD) is admissible when, on both hazards, its mean coverage is between 85 % and 95 % and its mean coverage in every tercile of the predicted hazard share is at least 80 % (the level minus 10 points). Pass when a candidate is admissible. The selected interval is the admissible candidate with the smallest width relative to T; when none is admissible it is the candidate inside the coverage band with the smallest width (T when none is) and the gate fails |
| M4 | For the selected interval, on both hazards: the coverage of every seed between 83 % and 97 %, and the largest median width at most 1.2 times the smallest. Undetermined with fewer than two seeds |
| M5 | Reported: the selected interval, T and the symmetric interval on the second architecture, with folds by label source (all events; the events whose source lies wholly in their fold), and with folds by time (all blocks; the last block) |
| M6 | For the held-out events of each hazard: the standard deviation of the log-area score predicted by the variance components fitted on the training events is within 20 % of the observed one (both taken as root mean squares about a centre from the training events: the stage `budget` gives the exact definition; score with a start of one pixel; the events with hazard in their labels and a positive prediction, which is a selection on the outcome and is counted). Reported with it: the predicted and observed spread as the unit grows from one chip to the event, and the share of each component |

B0, D1, B1, B2, B3, B4 and B5 keep the rules of the round-11 contract (`legacy/round11/docs/dev/R11_SPEC.md`,
sections 4 and 8), read on the primary scopes.

## 7. Decision

| Outcome | What the study becomes |
|---|---|
| M1, M2 and M3 pass | a method study: the adaptive event-level interval, with the ladder, the ablation of the descriptors, the stress tests and the error budget |
| M1 passes, M2 or M3 fails | an assessment study: the failure of pixel-level intervals and the two-sided event-level interval as the remedy, with what limits it |
| M1 fails | the symmetric interval of round 11 stays the remedy; the study is an assessment |
| B1 fails on the new folds | the area intervals are dropped; the measurements remain |

M4 and M6 do not change the outcome; they decide what can be claimed about stability and about the explanation.

## 8. What this round cannot show

The selected interval of M3 is chosen on the development events. Its coverage there is optimistic by an unknown
amount. The clean test is one read of the sealed corpus events and of the unseen events in the official test part
of ImpactMesh-Fire, after the pipeline is frozen and under its own contract. This pilot does not make that read.

The seeds share their folds, so their results are not independent replications of the whole design; M4 measures
the effect of retraining, not of redrawing the folds (the re-foldings of the stage `conformal` describe that).

The calibration events of a fold are read through inner models (trained on k − 2 folds) and the tested events
through outer models (trained on k − 1 folds). The scores of the two are therefore not exchangeable by
construction; the difference is larger with three folds (burned area) than with five. The stage `intervals` prints
the median score of both sides per fold so that the size of the shift is on record.

The start share is chosen by the median width over the calibration events. In simulation with purely
multiplicative errors this picks a positive start in most draws and moves a few points of coverage from the events
with the largest hazard share to those with the smallest. The plain two-sided interval (start one pixel) is always
reported next to T, and M3 reads the terciles.

The bands of the gates are wide because coverage is noisy at this sample size: for a perfectly calibrated interval
and 140 independent events the measured coverage falls between 87 % and 93 % in about three runs of four, and the
seeds share their events, so averaging over them does not help.

## 9. Changes

2026-11-18, before any round-12 model was trained, after an independent check of the code against this contract:

1. The spread over the cross-fitted views was removed from the descriptors (it broke the cross-fitting rule for
   the calibration events; with folds by time it used models trained on the last block).
2. The coverage band of M1, M2 and M3 was widened from 87–93 % to 85–95 % (the band of gate B2 in round 11), the
   floor of a tercile lowered from 83 % to 80 % and expressed relative to the level, and the band of a single seed
   in M4 set to 83–97 %. Reason: with the earlier numbers a perfectly calibrated interval failed M1 or M3 by
   chance in roughly one run of four at 140 events per hazard.
3. The inner folds no longer depend on the scope, so the seeds of a hazard share them.
4. Fitted location and scale models clip every descriptor to its range on the fitting events.
5. The stress test with folds by label source reads the events whose source lies wholly in their fold, instead of
   the events of the folds that carry a single source's name.
