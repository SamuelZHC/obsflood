# Round 14: contract

Written on 2026-11-19, after the full-profile run of round 13. Round 14 prepares the submission of the main study
(line B). Like round 13 it adds stages to the round-12 package and run (`obsflood/r12`, run `r12_full`); no model is
retrained. The rules of `R12_SPEC.md` and `R13_SPEC.md` stay in force.

Sections 2 to 4 hold stages that read no protected label. The confirmation read of the unseen events is the second
part (section 5, stage `confirm`); its rules were written after the stage `preflight` had reported and before any
protected label was opened.

## 1. What is added and why

| Stage | Check | Purpose |
|---|---|---|
| `design` | R7, reported | The interval that the accuracy-assessment literature recommends for a rare class under stratified sampling (a Wilson-type interval for the stratified proportion) is missing from the comparison of round 13. It is added on the same design and budgets |
| `physics` | R8, reported | Round 13 could explain almost none of the event-to-event error from label source, size, latitude and season, and had no physical covariate. This stage builds event-level covariates of the scene and the acquisition from what the chip sets and the label-free tile layers already hold, and repeats the regression |
| `preflight` | C0, reported | A label-free inventory of what a confirmation read would touch: how many sealed tiles, events and dependency clusters; how they are linked to the development events and their folds; which inputs and models exist; whether the official test part of the burned-area dataset is on disk and which of its events are unseen. It opens no label layer and writes no identifier |
| `confirm` | C1, C2, C3 | The one read of the events no stage has seen (section 5): the frozen intervals of rounds 12 to 14 on the sealed flood events and on the unseen burned-area events, under a registration written before the read. Skipped unless it is asked for |

## 2. Stage `design` (R7)

Scopes: the primary scope and the seed scopes of each hazard. Design and budgets as in `R13_SPEC.md` section 3
(two strata by the hard map, equal allocation, n = 25, 50, 100, 200, 400), 200 draws per tested event, drawn from
the chip histograms. No calibration event is used: these intervals are design-based.

| Interval | Definition |
|---|---|
| stratified Wilson | the Wilson score interval for a stratified proportion (Yan and Su 2010): the hazard share of the scored pixels is estimated by the stratum-weighted sample proportion, and the bounds solve the score equation with the stratified variance evaluated at the bound; the area interval is the share interval times the scored pixels |
| stratified Normal | the usual interval of the stratified estimator (for reference; round 12 measured it) |
| stratified exact | the conservative interval of the stage `labels` (for reference) |

Reported per hazard and budget, as means over the seeds: coverage, the median half-width relative to the map's
predicted area (the denominator of round 13), coverage in the lowest tercile of the predicted share, the share of
events covered in fewer than 75 % of their draws; next to them the rows of round 13 (calibrated difference
estimator, t interval with a variance floor, design-based Normal difference interval) read from the stage
`assisted`. No gate.

The stratified Wilson interval does not use the map's probabilities beyond the stratification; the difference
estimator does. Which is sharper at equal coverage is the question of the table.

## 3. Stage `physics` (R8)

Event-level covariates, all free of the event's labels:

| Group | Covariates | Source |
|---|---|---|
| backscatter before the event | median and spread of VV and VH and of VH − VV in the pre-event image over valid pixels | chip arrays |
| change | median and spread of the post − pre change, share of pixels with a strong decrease | chip arrays |
| acquisition | orbit direction, relative orbit, platform, hour of the pass; days between the nominal date and the pass; depth of the archive behind the change statistics | tile metadata of the processed radar layer (floods); chip metadata (burned area: what the time stamps allow) |
| land cover | shares of tree cover, shrub and grass, cropland, built-up, bare, permanent water, wetland | chip array where present |
| terrain | median height above nearest drainage, median slope, share of layover and shadow | chip arrays where present |
| position | absolute latitude, season, continent | chip metadata |

A covariate that only part of the chips carries is computed on the chips that carry it; its coverage (events with
at least half of their chips) is reported, and fits that use it are made on the covered events only, next to the
same fit without it on the same events. Nothing is imputed.

Reported per hazard for the primary scope: coverage of every group; the cross-validated R² (ridge, folds of linked
groups, bootstrap over linked groups) of the event score log((A + 1) / (P + 1)), of its absolute value, and of the
event's mean chip offset on each group and on all available groups; standardised coefficients; the same for the
second architecture. No gate. Incidence angle is not stored by the processing chain (it uses a constant) and is
not derived here.

## 4. Stage `preflight` (C0)

Reads: the frozen split, the scope record of the measurement seal, the manifest, file existence of tile layers, the
manifests of the development chip sets, the split lists of the burned-area download, the run's design files. Reads
no label layer of any protected tile, decodes no mask of the official test part, and writes counts only: no tile,
event, cluster or activation identifier appears in its outputs or its log.

Reported: for the sealed flood tiles of the scope record, the number of tiles, dataset-events and dependency
clusters per dataset; how many clusters and events also have chips in the development set, and through which of
their linked groups they would be assigned to an outer fold (one fold, several folds, none); which layers they
carry; whether a label layer is already on disk (existence only); whether the markers of an earlier registered
read exist; for burned area, whether the test part is on disk, the number of test events and patches that occur in
neither the train nor the validation part, and whether they agree with the dataset's hold-out list; for every
scope, whether all outer fold models are on disk.

## 5. The confirmation read

Written on 2026-11-19, after the stage `preflight` reported and before any protected label was opened. It fixes the
decisions that the preflight left open.

### 5.1 What is read

| Part | Events | Why they are unseen |
|---|---|---|
| floods | the tiles of the scope record of the measurement seal (10122 tiles, 64 dataset-events, 37 dependency clusters at the time of the preflight) | no chip of them is in `corpus_dev`; the label guard refuses them outside a registered session; the preflight found no marker, registration or access-log line of an earlier read, and none of the clusters linked to a development event |
| burned area | the activations of the official test part of ImpactMesh-Fire that occur in neither its train nor its validation part (42 activations; they equal the dataset's hold-out list) | `fire_s1` was built from the train and validation parts only; the ledger holds no record of the test part |

The tiles of the sealed roles of the frozen split (T1, T2) are not part of this read: they carry no radar layer.
The test activations that also occur in the train or validation part are not read: they are not unseen events.

### 5.2 The route

1. **Registration.** `python -m obsflood r12 register` writes `<runs_root>/ledger/r14_confirm/registration.json`.
   It binds: the commit (the working tree must be a clean commit that a remote branch holds, so the code and this
   contract are public before the read), the digest of this file, of the resolved configuration, of the frozen
   pipeline of each hazard (design, calibration, every outer fold model, event table, chip summaries of the primary
   scope) and of what would be read (the digest of the scope record; the digest of the unseen patch names). It
   opens nothing protected. The push is the external timestamp; no third party certifies it.
2. **Opt-in.** The stage `confirm` is skipped unless `r12.confirm.read` is true. It recomputes every field of the
   registration and stops when one differs.
3. **Marker.** Before a part opens anything, `STARTED_<part>.json` is created exclusively in the same folder. When
   the numbers of the part exist, `rows_<part>.json` and `DONE_<part>.json` are written. A part that is done is
   never read again: a later run of the stage reports the stored rows (checked against the digest in the marker),
   with or without the opt-in and whatever the code has become since.
4. **Ledger.** A record of the part (count and digest of the tile or patch names, the digest of the registration)
   is appended to the exposure ledger before the first label is decoded.
5. **Guard.** The sealed flood tiles are cut into chips by the chip builder of `corpus_dev`, with the chip settings
   `corpus_dev` was built with, inside a measurement session of the registration. The label guard is unchanged: it
   passes a sealed tile only inside that session and writes every access to the access log of the corpus. The
   labels layer already on disk is used: it was written by the decoder that wrote the labels of the development
   tiles, so the confirmation and the development events are labelled by the same code. The burned-area chips are
   built by the builder of `fire_s1` with its settings, restricted to the unseen activations.

An interrupted read. No number of a confirmation event is computed before every chip of its part exists, so a read
that stops shows none. It may be resumed under the same registration; every attempt is appended to
`attempts.jsonl`. If the code must change to finish it, a new registration is written with
`register --supersede "<reason>"`; the superseded registration, its marker and the reason are kept and are reported
with the result. A finished part cannot be registered again.

After the read the confirmation events count as exposed. The two chip sets (`corpus_confirm`, `fire_confirm`) stay
on disk; nothing fitted after the read may be reported as confirmed by these events.

### 5.3 Events, folds and the unit of analysis

An event is a dataset-event (floods) or an activation (burned area), as in the development sets. It is scored on
the chips the base stage would score: labelled chips that carry the inputs, at most `scoring.max_chips_per_event`
by the seeded hash of the chip name. An event without a labelled pixel is left out and counted.

Clusters of the confirmation set that the audit links to each other (its thresholds), or that share an event, form
a **unit**. The unit is what the bootstrap resamples.

The fold of a unit decides which outer model, cut, temperature and calibration events its events get:

- a unit tied to development events (the same cluster name, or a chip footprint that overlaps a development chip
  within the audit's thresholds; a pair without a date on a side counts as tied) through linked groups of exactly
  one outer fold takes that fold: nothing of that fold's model or calibration saw those groups;
- a unit tied to several outer folds is left out and counted (no model is clean for it);
- any other unit takes the fold `sha256("<fold seed>|confirm|<its smallest cluster name>") mod k`.

The label source of an event is its dataset; the cut is that source's cut in the fold, or the global cut of the
fold when the source has none. Each event is read through the outer model of its fold only, summarised as the stage
`tables` summarises a tested event. Only the primary scope of each hazard is used (training seed 0).

### 5.4 The frozen intervals

Nominal level 90 %. Everything is calibrated on the development events exactly as in rounds 12 and 13: for an
event of fold f the calibration events are the development events of the other folds, read through the inner models
that saw neither their fold nor f.

| Check | Interval | Definition |
|---|---|---|
| C1 (primary) | two-sided, start one pixel | `R12_SPEC.md` section 5: the two conformal tails of the signed score with c = 1 pixel. Round 12 selected the adaptive interval by half a percent; the plain interval is registered here because it has no fitted model and no chosen start |
| C2 | stratified Wilson, n = 50 and 100 | section 2 of this file; 200 draws per event |
| C2 | difference estimator, calibrated across events, n = 50 and 100 | `R13_SPEC.md` section 3, with the calibration draws of round 13 |
| C3 | outer extent map | `R13_SPEC.md`: conformal risk control at alpha = 0.10 on the event losses |

Reported with them, not judged: the symmetric interval of round 11 and the two-sided interval with the started log
(C1); the shrinkage estimator, the t interval with a variance floor and the design-based Normal interval (C2); the
inner map (C3: round 13 found it empty for a quarter to nearly half of the events).

### 5.5 The rule

Per hazard, over its scored events; intervals are 95 % percentile intervals of a bootstrap over units.

| Check | Passes on a hazard when |
|---|---|
| C1 | the coverage is at least 82 % and the upper end of its interval is at least 90 % |
| C2 | the same holds for the mean share of covered draws of both intervals at both budgets |
| C3 | the mean outer loss is at most 0.13 (the limit of R4) |

A hazard with fewer than 20 scored events is undetermined. A check passes when it passes on both hazards, fails
when it fails on one. Coverage above the level is not a failure; it is reported as conservative with the width.

What the rule can show. With about 40 units per hazard the interval of a coverage near 90 % is roughly ten points
wide on each side. The rule therefore excludes a gross failure (a true coverage near 75 % or below fails it in most
samples) and cannot tell 85 % from 90 %. That is the resolution of this confirmation set and is stated with the
result. The widths are compared with those of the development events in the report; no rule is put on them.

The verdict of the stage is that of C1. A failure of C1 on either hazard is reported as it is: the event-level
interval of the study is then not confirmed on unseen events, whatever the development coverage was.

### 5.6 Outputs

`<run>/pilot/confirm/`: `summary.csv` (per hazard, check, interval and budget: events, units, mean, interval,
median width), `events.csv` (one row per event, check and interval, with anonymous indices for the event and its
unit), `info.json` (counts, the digest and commit of the registration). No tile, event, cluster or patch name is
written or logged; names pass the log filter of the measurement seal, and an error of a part is reported by its
type and a filtered text.

## 6. Changes

2026-11-20, after the confirmation read, no rule or number changed: the interval that sections 2 and 5.4 call the
stratified Wilson interval "(Yan and Su 2010)" was checked against restatements of that article and is a variant of
it, not the published interval (the stratum variances are evaluated at the limit instead of the sample proportion,
and each bound has its own critical value). The results of R7 and C2 are those of the variant, as it was registered
and run. `R15_SPEC.md` section 5 defines both forms and the stage `wilson` reports them side by side.
