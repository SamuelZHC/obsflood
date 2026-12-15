# Corrections and remaining work before submission

This document separates verified repository corrections from work still required in the manuscript and experimental evidence. It does not amend the original registration or turn later analyses into prespecified checks. The original C1 flood failure remains part of the result.

## Corrections supported by the implementation audit

| Topic | Correct interpretation | Manuscript changes needed |
|---|---|---|
| Confirmation `design-based Normal` | Normal interval for a difference estimator using residual variance | Rename the held-out baseline in the abstract, main table, supplement, captions and cover letter; do not report it as the direct stratified-proportion Wald interval |
| Wilson vs difference draws | Same events, budget and design, but separate random streams | Remove claims of identical sampled point sets; keep comparisons of event summaries |
| Conformal/CRC guarantees | Ideal fixed exchangeable scoring rules motivate the methods; the implemented cross-fitting is evaluated empirically | Align the main text, supplement and tables; group bootstrap does not restore exchangeability |
| Wilson implementation | Frozen limit-variance variant with separate lower/upper critical values | Give the root equation, numerical procedure, zero-variance convention, empty/census-stratum handling and no-FPC setting; retain disclosure that it differs from Yan–Su |
| Area target | Reference-positive observation pixels on scored chips, potentially with repeated geographic support | Avoid equating this to a unique full-AOI or physical disaster area |
| Offset fitting | MAP/penalized fitting under a normal prior | Replace “maximum likelihood” and exact area-matching language; qualify the model-based 79% variance result |
| Example figure | Probability-sum area differs from thresholded map area; displayed point coordinates were reconstructed illustratively | Name each area correctly and disclose illustrative coordinates in the main caption |
| Dropout comparison | Similar IoU does not exclude different area bias or calibration | Restrict conclusions to the tested interval construction |

The current method documentation states these distinctions. It is not evidence that the submitted LaTeX/PDF has already been revised. Keep a separate manuscript revision and update all corresponding text and figures together.

## Stored-result analyses added after the review

The `paper audit --mode stored` workflow reads existing anonymous confirmation rows and development summary tables. It neither opens confirmation label arrays nor changes recorded checks. Its outputs are explicitly exploratory.

**Coverage and precision.** With 100 points, the recorded Wilson interval reaches 92.32% mean draw coverage on 64 held-out flood events. Only 24 have a median half-width within 20% of `P+1`; using reference area `A` retrospectively, only 15/64 do. The median half-width/A is 44.95%. For 42 held-out burned-area events the corresponding counts are 25/42 and 12/42, with median half-width/A 26.66%. Absolute half-width should accompany relative metrics. These figures do not justify 100 points as a generally sufficient budget.

**Fixed prediction-share groups.** Applying the development flood cutpoints, approximately 0.06513 and 0.16729, to held-out events produces groups of 17, 23 and 24, with C1 coverage 11/17, 20/23 and 21/24. The low-share proportion is 26.6% in confirmation versus 33.6% in development. Delete any explanation that confirmation failed because it contained more low-share events. Concentrated misses and changes within a group remain possible descriptions, not established mechanisms.

**Weights.** Equal event weighting gives flood C1 coverage 81.25%; averaging within each group and then weighting groups equally gives 78.38%. Burned-area values are 90.48% and 91.03%. These are different estimands. The registered event-weighted decision is retained; the group-weighted result is a sensitivity description.

**Budget lower bound.** For the particular two-stratum equal-allocation Wilson configuration without FPC or nonempty census strata, a lower bound on relative half-width gives a necessary prediction-share threshold of approximately 6.586% for 100 points and a 20% target. The bound is not a coverage theorem or a sufficient sample-size formula, and it does not apply unchanged to other allocations or census/FPC cases. Any addition to the manuscript must state these conditions and its post-review origin.

## Work that remains open

1. **Geographic support.** Partial overlaps were detected from development metadata. Complete-duplicate deletion does not resolve them. The support audit reports where a fixed same-grid/date union is possible and where it is not. A scientific sensitivity analysis of interval coverage on the revised support has not been established by that diagnostic alone. Preserve the original target and confirmation record.
2. **Data versions.** Complete the immutable raw-data manifest, including the GEOID release/revision and affected exclusions. The new `prepare corpus fetch-geoid --revision` option records future requests and prevents mixing them with unversioned historical destinations; it does not establish the original experimental revision. Public code does not establish that current upstream downloads reproduce the frozen data.
3. **Release evidence.** Publish an author-reviewed source snapshot, original protocol/configuration/registration artifacts, digest manifests, stable anonymous event/group tables, figure-generation inputs, environment details and a weights availability statement. `requirements-review.txt` records the current review's direct dependencies, not the original training environment or all transitive dependencies. A source export by itself is not all of these artifacts.
4. **Paper materials.** Finish affiliations, correspondence, CRediT, funding/acknowledgements, actual AI-use disclosure, repository availability and the final journal-format checks. The authors have selected [MIT](../LICENSE) for the code and documentation, with software metadata in [CITATION.cff](../CITATION.cff). Paper DOI, publication status and checkpoint locations must reflect their actual availability.
5. **Application claims.** Real independent interpretation, full-AOI support and costs have not been validated by mask sampling. A new deployment claim would require additional evidence. The paper can retain its retrospective evaluation scope without claiming those results.

## Revision priorities

First correct the method identities and guarantee language, then foreground the coverage–precision trade-off and repair the low-share explanation. Make the released numbers traceable through stable keys and digest checks. Complete the data-support and availability statements before claiming full reproducibility.

A new architecture comparison or complete retraining is not required to make these corrections. If an added experiment uses revised support, new calibration splits or independent interpretation, preregister its local analysis choices before inspecting its results and label it as an addition; it cannot inherit the original confirmation status.

Working-tree historical protocols remain at `docs/dev/*_SPEC.md` for compatibility, and may include later notes. The exact registration-bound copies are separate evidence. Do not rewrite either as though new terminology had been fixed before the read. Put corrections in the manuscript and current documentation while preserving the frozen copies and their digests.
