# Development support sensitivity

This is an additional, post-hoc development analysis. It does not replace the original confirmation record or make a new C1/C2/C3 decision. Among 107/140 eligible development floods and 165/187 eligible fires, only 12 floods and two fires lost valid observations. At 100 points the 12 floods showed a mean coverage change of +0.11 percentage points. In the two fires the changes were +2.59 and −2.81 percentage points. Sixteen fires with partial overlap did not meet the comparison criteria. The analysis cannot establish stability for those excluded events.

## Question and fixed choices

Compare the frozen limit-variance stratified Wilson interval on the original retained pixel observations and on the eligible unique native-grid support. Use the same eligible events in both arms, the saved maps and thresholds, equal allocation with the existing small-stratum census/reallocation rule, sampling without replacement, nominal coverage 0.90, and budgets of 50 and 100 points. The Wilson formula retains its original no-FPC setting and exact census handling.

The support rule is already implemented by `paper audit --mode support`: retain the first valid observation in sorted chip-ID order. Refuse events with unsupported or ambiguous geometry, overlap dates or conflicting valid labels. Report every refusal and the eligible fraction for each hazard. Eligibility does not establish representativeness of the excluded events.

## Execute

Use an environment with the project's review dependencies. Run from the repository root, with a new output directory for every command:

```bash
python -m obsflood paper audit \
  --runs-root /path/to/recorded_runs \
  --mode support --scope development --allow-development-arrays \
  --hazards flood fire \
  --out /path/to/new_support_audit

python tools/support_interval_sensitivity.py \
  --support-dir /path/to/new_support_audit \
  --runs-root /path/to/recorded_runs \
  --budgets 50 100 --level 0.90 \
  --out /path/to/new_wilson_sensitivity
```

Omitting `--max-events` from the audit is required for the full development inventory. A limited audit is useful for checking machinery but cannot establish the full-study eligible denominator. Neither command trains or performs model inference. The first reads development labels and saved outer predictions; the second reads only its saved count summaries. No confirmation label arrays are opened.

## Statistical calculation

For each stratum, enumerate the possible positive counts under its finite-population hypergeometric distribution. The product of the two stratum probabilities defines the sampling distribution. Apply the existing Wilson implementation to each count combination and sum the probabilities of covering the corresponding reference-positive total. This removes Monte Carlo error from the design-coverage calculation; floating-point arithmetic remains numerical.

Report the probability-weighted median half-width in pixels, km², relative to `P+1`, and relative to `A` where `A>0`. Summaries weight eligible events equally. Report original and unique arms on the same eligible event set, and separately show events with removed valid observations. These are comparisons of event summaries, not paired sampled pixel sets.

These exact enumerations are not a reproduction of the original 200-draw summaries and should not be substituted into the frozen result tables. Label results as an additional development sensitivity analysis. The 20% precision tolerance, if tabulated, is descriptive and does not constitute a universal accuracy standard. Design probabilities within a fixed event do not quantify generalisation uncertainty over future events.

## Interpretation and remaining work

The analysis can show whether repeated geographic observations materially affect Wilson coverage and width among eligible events. If no overlap-affected events are eligible, it cannot resolve the effect of overlap; successful execution is not scientific closure. Report all refusal reasons rather than treating refused events as unchanged or successful.

The support CSV contains outer-view summaries only. It cannot rebuild the calibration readings needed for C1, the calibrated difference interval or C3. Their complete recalibration on revised support remains a separate implementation task. Likewise, this analysis does not remove the 64-chip cap, establish full-AOI performance, recover missing historical source versions, or measure independent human interpretation.

For provenance, retain the audit CSV and metadata, the sensitivity outputs, code hashes and environment details. Preserve all original runs and registration files. Large-file record hashing is an independent integrity check, not a new experiment or a training reproduction.
