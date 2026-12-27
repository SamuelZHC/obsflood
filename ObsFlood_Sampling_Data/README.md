# ObsFlood sampling data

Anonymous stratum counts and event summaries for *Planning reference samples for area estimates from Sentinel-1 flood and burned-area maps*.

Ningsheng Liao, Haocheng Zhao, Bo Peng and Mi Zhu, Chongqing University of Technology.

The [public source](https://github.com/SamuelZHC/obsflood) includes the analysis programs in tools/planning. Use this directory as ARCHIVE for the four commands in that folder's README. Python 3.12, NumPy, SciPy and Matplotlib suffice. Set a new output directory outside this dataset. The complete manuscript attachment separately contains historical records, a verifier and additional analyses.

## Data dictionary

* development_followup/support_flood and support_fire give anonymous development-event keys, linked-group keys, fold and eligibility. Use only status ok for sample planning (107 floods and 165 fires, two with zero reference area). Refused records have no usable counts. Keys link rows, not individual people. Each observation is a valid pixel on the scored chips, including repeated locations. Each pixel represents 0.0001 square kilometres.
* In the original observation domain, N is the valid pixel count, A the reference-positive count, P the sum of probabilities and H the thresholded positive count. The mapped and rest columns count total and reference-positive pixels in the two strata. Water includes permanent water for some collections. The observations do not measure the entire disaster footprint.
* development_followup/wilson_* contain 544 verification rows for equal allocation at 50 or 100 points. The tables and reviewer_outputs directories contain aggregate precision and coverage data. The name figure8_s20 identifies historical input tables used to draw Figure 3.
* development_followup/record/registration contains only anonymous event summary rows, with an event key, linked unit, sample budget n and stored statistics. C1 supplies pred, true and pixels (P, A and N). C2 width is the median relative half-width w/(P+1) over 200 draws. C1 width is a full relative width. No underlying label arrays, model files, private registration or repository history are included.
* submission_evidence_20261215/stored_audit provides development cutpoints and held-out width summaries. planning_20261227/results contains design and simulation outputs. planning_20261227/diagnostics contains the seven follow-up tables. Probabilities and proportions use a 0 to 1 scale unless marked as percentages. The suffix pp indicates percentage points. Zero and infinity in points_needed_events.csv mark budgets outside the range 25 to 6400.
* See the paper for upstream datasets, processing, limitations and the distinction between prespecified checks and exploratory planning. The files here are derived statistics. This release does not redistribute the source imagery or the associated masks.

From inside the data directory, run `sha256sum -c SHA256SUMS` to check the files.
