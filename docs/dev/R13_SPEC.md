# Round 13: contract

Written on 2026-11-19, after the full-profile run of round 12 and before any stage below was run. Round 13 adds
stages to the round-12 package and run (`obsflood/r12`, run `r12_full`): every fold model, calibration and event
table of round 12 is reused, nothing is retrained except the small set network of gate P0. The rules of round 12
(`R12_SPEC.md`) stay in force: folds, views, the cross-fitting rule, the nominal level of 90 %, "mean" as the mean
over the three training seeds of a hazard, a gate on fewer than 60 events of a hazard is undetermined, a gate needs
floods and burned area.

## 1. Question

Round 12 left the study as an assessment: the two-sided event-level interval is valid and half as wide as the
symmetric one, and no label-free adaptation makes it sharper. Its table of reference points showed a gap: with 25
to 100 points per event the usual design-based intervals under-cover (53 to 87 %), and the one that covers is wider
than using no point at all. Round 13 asks

1. whether calibrating a label-assisted area estimate across events gives intervals that are valid for every number
   of points and sharper than both of its ends (gates R1 to R3),
2. whether a network that reads the points of an event adds anything to a network-free hierarchical estimate
   (gate P0, the one test of an architecture claim),
3. whether inner and outer extent maps can be given a risk guarantee with the event as the unit (gate R4),
4. and it reports intervals for fixed unit sizes (R5) and the explanatory analyses reviewers will ask for (R6).

## 2. Stages

`assisted` (P0, R1, R2, R3) → `extent` (R4) → `levels` (R5) → `explain` (R6). All read the chip summaries and the
event tables of the stage `tables`; `explain` also reads the outputs of `intervals` and `budget`.

## 3. Reference points and estimators (stage `assisted`)

Scopes: the primary scope and the two seed scopes of each hazard.

**Design.** The scored pixels of an event are split into two strata by the hard map (centred logit u ≥ 0, u < 0).
n points are drawn without replacement with equal allocation (n / 2 per stratum; a stratum smaller than its share
gives what it has and the rest goes to the other). Budgets n: 0, 25, 50, 100, 200, 400. The same rule is applied to
the calibration events of an outer fold (read through their training reading for the fold) and to its tested
events (target reading). A drawn point carries its chip, its logit bin and its label; draws are made from the chip
histograms of the summaries, which is exact for this design.

**Estimators of the hazard area from the map and n points** (all clipped to [0, scored pixels]):

| Name | Definition |
|---|---|
| map | P, the sum of the calibrated probabilities (uses no point) |
| difference | P + Σ_h N_h · mean of (y − p) over the points of stratum h |
| chip offsets | every chip with points gets the posterior-mode offset of its logits under a Normal(0, 5²) prior; the area is the sum of the shifted probabilities; chips without points are unchanged |
| shrinkage | event and chip offsets with Normal priors whose variances and mean are the variance components fitted on the training events of the fold (`mixed.fit_components`); posterior mode given the points; no network |
| network | the shrinkage offsets plus a correction from a set network (section 4) |

**Calibration across events.** For an estimator and a budget n the score of an event under a draw is
log(A + 1) − log(Â + 1). Every calibration event contributes K = 20 independent draws; the bounds are the pooled
empirical quantiles of all calibration scores at the conformal ranks of the number of calibration *events*
(floor((m + 1)(1 − level) / 2) / m and ceil((m + 1)(1 + level) / 2) / m for m events). A tested event is drawn 200
times; its interval under a draw is [(Â + 1) e^lower − 1, (Â + 1) e^upper − 1] clipped to [0, scored pixels].

The guarantee this construction can have is marginal over events and draws together. It is not a design-based
statement about the one event at hand; R3 measures how far it is from one.

**Comparators at the same points:** the design-based Normal interval of the difference estimator, and its version
with a t quantile and a variance floor (stage `labels`); at n = 0 the two-sided interval of round 12 (start one
pixel), which the "map" estimator reproduces.

Width of every interval: (upper − lower) / (2 (P + 1)), the half-width relative to the map's predicted area.

## 4. The set network (gate P0)

Inputs per chip: counts of its points by stratum and label, sums of their logits and residuals, the chip's
label-free descriptors (predicted share, ambiguity mass, log pixels), its shrinkage offset and posterior standard
deviation. An encoder maps each chip to a token; the mean of the tokens with the event's totals (n, event shrinkage
offset, event descriptors) forms the event code; a decoder maps (chip token, event code) to a correction of the
chip's shrinkage offset. The last layer starts at zero, so the untrained network is the shrinkage estimator.

Training, per outer fold and scope: on the training events of the fold through their training readings; each step
draws points for a batch of events at a budget drawn from {25, 50, 100, 200, 400}; the loss is the log-loss of all
labelled pixels of every chip under its corrected offset. Fixed in advance and run once: hidden width 64, two
layers per block, 3000 steps, batch of 16 events, Adam with learning rate 1e-3 and cosine decay, weight decay 1e-4,
network seed equal to the scope's training seed. No setting is tuned on the tested events.

## 5. Gates

| Gate | Rule |
|---|---|
| P0 | Network against shrinkage, both calibrated across events, mean over the seeds, on both hazards: at n = 50 and n = 100 the median half-width is at least 15 % smaller, or the pooled event IoU of the corrected map is at least 2.0 points higher with the lower end of its 95 % event-bootstrap interval above 0; and at n = 25 the half-width is at most 5 % larger. Fail: the study makes no architecture claim |
| R1 | For an estimator (difference, shrinkage): at every n > 0 and on both hazards, mean coverage between 85 % and 95 %, and coverage in the lowest tercile of the predicted hazard share at least 80 %. Pass when one of the two estimators meets it |
| R2 | For an estimator that meets R1: at every n > 0 the median half-width is at most 1.05 times that of n = 0; at n = 25 and 50 it is at least 30 % smaller than that of the t interval with a variance floor; at n = 400 it is at most 1.15 times that of the design-based Normal interval. The parts that hold are reported one by one; pass needs all three |
| R3 | Reported: the distribution over tested events of the share of their draws that are covered; the share of events below 75 %. "Approximately valid for most single events" may be written only when that share is at most 15 % |
| R4 | Outer map {u ≥ −λ_out}: loss of an event = hazard pixels outside it / hazard pixels (0 without hazard). Inner map {u ≥ λ_in}: pixels of it that are not hazard / its pixels (0 when empty). λ is the smallest value on a fixed grid with (m · mean calibration loss + 1) / (m + 1) ≤ 0.10. Pass: on both hazards the mean loss of the tested events is at most 0.13 for both maps (mean over seeds). Reported: the same with thresholds calibrated on pooled pixels, the ratio of outer to inner area, how often the labelled area lies between the two |
| R5 | Reported: two-sided intervals calibrated separately for units of 1, 4 and 16 chips and for the event |
| R6 | Reported: the interval score of every interval of round 12; the between-event share of the variance of the chip offsets with a bootstrap interval over linked groups, per seed and architecture; a cross-validated regression of the event score on the metadata the chip sets carry (label source, season, latitude, size, predicted share) |

When R1 passes with both estimators, the one with the smaller mean half-width over n = 25 to 100 (mean over the
hazards) is named the label-assisted interval of the study.

## 6. What this round cannot show

Everything is again chosen on the development events. A drawn point has no position inside its chip, so the block
level of the error model takes no part in the estimators or the network. The reference labels are treated as
truth. Incidence angle, land cover and terrain are not in the chip sets, so R6 has no physical covariate.

## 7. Changes

2026-11-19, while the stages were being written and before any of them ran on real data:

1. R4, inner map. Its loss (the share of the map that is not hazard) is not monotone in the threshold, and
   conformal risk control needs a monotone loss. The inner threshold is therefore calibrated on the running maximum
   of the loss over larger thresholds, which is never below the loss, so the bound on the contract's loss holds and
   the threshold is larger than it would otherwise be. The gate reads the contract's loss.
2. R4, no threshold. When no threshold on the grid meets the rule (fewer than nine calibration events, or losses
   too large) the maps are trivial and the losses zero; such a hazard is not judged instead of passing.
3. Score of the difference estimator. Its error is additive (of the order of N / sqrt(n)), and an estimate clipped
   at zero makes the log score explode. For the difference estimator the score is therefore the studentised error
   (A − Â) / ŝe, with ŝe the design standard error with the variance floor of the stage `labels` (never zero), and
   the interval is Â + ŝe · [lower, upper] clipped to [0, scored pixels]. This is the t interval with a variance
   floor with its two quantiles calibrated across events instead of taken from the t distribution. The other
   estimators keep the log score.
4. The set network is not calibrated on the events it was trained on. The training events of an outer fold are
   split into three inner folds of whole linked groups; three networks, each trained without one inner fold, give
   the calibration scores of that inner fold; a fourth, trained on all training events, is applied to the tested
   events. P0 also requires the mean coverage of the network's interval to lie between 85 % and 95 % at n = 25, 50
   and 100 on both hazards.
5. The lower pooled bound is the (K (r_lo − 1) + 1)-th smallest of the m K pooled scores (the mirror image of the
   upper one); the difference estimator uses the probabilities at the bin centres as its base, which makes it
   exactly design-unbiased; points enter the offset fits with their design weights.
6. After an independent review of the code: (a) R4 also requires that at most 10 % of the tested events have an
   empty inner map (a few wrongly labelled pixels at the highest logits can push the inner threshold until the map
   is empty, which keeps the loss at zero and is not a product), and a hazard whose mean loss already exceeds the
   limit fails even when a fold found no threshold. (b) A gate that reads a mean over the seeds is undetermined for
   a hazard when a configured seed scope did not finish, unless it already fails. (c) P0: the half-width clause
   must hold at both n = 50 and n = 100, or the IoU clause at both. (d) The named label-assisted interval is chosen
   among the estimators that pass R1 and all of R2 when there is one, otherwise among those that pass R1.
   (e) Noted, not changed: the pooled bounds are conservative when the score is mostly sampling noise (expected
   coverage about 93 % at 112 calibration events and 20 draws), which leaves little room below the 95 % ceiling of
   R1; the training loss of the network weighs chips equally, merges logit bins by four and uses at most 256 chips
   of an event per step; the prior of a fold is fitted on all its training events, including the calibration
   event it is then applied to.
7. R5 is a description without a guarantee below the event: the units of an event are dependent and events with
   many chips weigh more in the pooled quantile. The stage reports coverage per unit and averaged per event.
