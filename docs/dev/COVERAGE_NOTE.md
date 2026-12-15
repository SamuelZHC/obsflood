# Coverage of the intervals calibrated across events: statement and argument

This note states what the event-level intervals of rounds 12 and 13 guarantee, under which assumptions, and where
the implementation departs from them. It is the basis of the formal statement in the study. The argument is short
and rests on a published theorem, whose statement and conditions were checked against its full text on 2026-11-20
(Lee, Barber and Willett, arXiv 2306.06342, fourth version: Definition 1, equation (6), Theorem 1; conformal risk
control: Angelopoulos et al., arXiv 2208.02814, fourth version, Theorem 1).

## Setting

An event is a set of scored pixels with labels and a map. Events 1, ..., m are the calibration events and event
m + 1 is the tested event.

- **(A1) Exchangeable events.** The m + 1 events, each with everything computed from it by a fixed rule, are
  exchangeable.
- **(A2) Draws.** Given an event, its draws of n reference points are independent and follow the same sampling
  design (two strata by the hard map, equal allocation, without replacement). A calibration event has K draws, the
  tested event one. With n = 0 there is no draw and K = 1.
- **(A3) A fixed score.** s(event, draw) is a function that does not depend on the other events: the log ratio
  log(A + 1) − log(Â + 1), or the studentised error (A − Â) / ŝe, with Â and ŝe computed from the map and the
  drawn points of that event.

Let S_ik be the score of draw k of calibration event i, and S the score of the tested event's draw. With
r_up = ceil((m + 1)(1 + level) / 2) and r_lo = floor((m + 1)(1 − level) / 2), the bounds of the stage `assisted`
are

    U = the (K r_up)-th smallest of the m K pooled scores      (+infinity when r_up > m)
    L = the (K (r_lo − 1) + 1)-th smallest                     (−infinity when r_lo < 1)

## Proposition

Under (A1) to (A3), P(S > U) ≤ (1 − level) / 2 and P(S < L) ≤ (1 − level) / 2, hence
P(L ≤ S ≤ U) ≥ level. The probability is over the events and the draws together. Solving L ≤ s ≤ U for the hazard
area A gives the area interval, so the interval contains A with probability at least `level` in the same sense.

**Argument.** Put mass 1 / (m + 1) on every calibration event, spread evenly over its K scores, and mass
1 / (m + 1) at +infinity. U is the smallest value at which this mixture has cumulated at least (1 + level) / 2:
the K r_up smallest pooled scores carry mass K r_up / (K (m + 1)) = r_up / (m + 1) ≥ (1 + level) / 2. That is the
pooled-distribution quantile of hierarchical conformal prediction (Lee, Barber and Willett, 2023), whose coverage
theorem for a new group with exchangeable observations within groups gives P(S ≤ U) ≥ (1 + level) / 2. The lower
bound is the same statement for −S. The mixture above is their equation (6) with K calibration draws per group and
one observed draw of the test group (their repeated-measurements case); the theorem asks for hierarchical
exchangeability only: groups exchangeable, observations within a group exchangeable, group sizes exchangeable
(here they are equal).

What must hold and is easy to overlook: the draw of the tested event must be made like one calibration draw (the
same design and the same number of points n), and the score must not have been fitted on the calibration or the
tested events. The guarantee is marginal over calibration events, tested event and draw.

Where the implementation stands against the theorem: the theorem's threshold is the pooled score of rank
ceil(K (m + 1)(1 + level) / 2); the stage takes rank K ceil((m + 1)(1 + level) / 2), which is never smaller (2160
against 2147 for m = 112, K = 20 and a level of 90 %). The implemented bounds therefore lie at or outside those of
the theorem and the lower bound on coverage carries over. The upper bound on coverage that the theorem gives for
its own threshold does not carry over, and no statement is made here on how conservative the interval can be. With K = 1 and no draw this is split-conformal calibration with two tails,
which is the two-sided interval of round 12.

Two consequences are worth stating with it.

1. **The estimator is free.** Nothing in the argument uses a property of Â: any estimator, any design and any n
   give the same guarantee, and a poor estimator only makes the interval wide. This is why the difference
   estimator, the shrinkage estimate and the network could be compared at equal validity.
2. **What the guarantee is not.** It is not a statement about the one event at hand given its labels (the
   design-based sense of the accuracy-assessment literature), and not a statement conditional on any feature of
   the event. Gate R3 measures the first gap (the share of events whose draws are covered less than 75 % of the
   time), the tercile tables the second.

## Where the implementation departs from the assumptions

| Assumption | Departure | Evidence on its size |
|---|---|---|
| (A1) | Calibration events are read through inner fold models (trained on k − 2 folds), the tested event through an outer model (k − 1 folds) | Median scores of the two sides differ by up to 0.3 per fold with changing sign in round 12; measured coverage 88 to 93 % |
| (A1) | Events of one linked group are dependent; folds keep groups whole, the bootstrap resamples groups | — |
| (A1) | The development events are not a random sample of future events | Folds by label source and by time in round 12: 86 to 100 % per fold. The confirmation read: 90.5 % on the unseen burned-area events, 81.2 % [69.4, 91.4] on the sealed flood events without reference points; 91 to 94 % on both with 50 or 100 points |
| (A3) | The shrinkage prior of a fold is fitted on all its training events, including the calibration event it is applied to; cuts and temperatures likewise | Three numbers fitted on about 110 events; not measured |
| (A3) | The start share of round 12 and the selection among candidate intervals are chosen on the same events | The reason for the confirmation read |

The study states the proposition for the idealised setting and reports these departures next to the measured
coverage.

## The outer extent map

The same exchangeability over events with a loss per event bounded by 1 and non-increasing in the threshold gives,
for the threshold chosen by (m · mean calibration loss + 1) / (m + 1) ≤ α, an expected loss of the tested event of
at most α (conformal risk control, Angelopoulos et al., 2024). Their theorem also asks that the loss be
right-continuous in the threshold (automatic on a finite grid, where the infimum is attained) and that the loss at
the largest threshold be at most α for every event: the outer map at the largest threshold holds every scored
pixel, so its loss is 0; for the inner map the condition can fail, and a fold without a threshold is counted. For the inner map the rule is applied to the
running maximum of its loss over larger thresholds, which bounds the loss itself.
