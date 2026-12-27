# Reproduction and verification

Run commands from the repository root. For the study *Planning reference samples for area estimates from Sentinel-1 flood and burned-area maps*, start with the [manuscript attachment](#manuscript-attachment). The scripts under [tools/planning/](../tools/planning/) use the supplied counts and anonymous summaries. For model training and the original evaluation workflow use `python -m obsflood paper`. Historical command aliases, configuration keys and run names are preserved for compatibility with the original experiment.

The fixed public data snapshot predates the square-root comparison. Run the current diagnostics script before generating Table 3 to create the new allocation files from the same inputs. The [public sampling data](https://github.com/SamuelZHC/obsflood/releases/tag/sampling-data-2026-12-27) support all five [standalone planning commands](../tools/planning/README.md). Use the full manuscript attachment for historical records and the integrity verifier.

The evidence needed depends on the task.

| Task | Inputs |
|---|---|
| Verify supplied records and recompute planning results | Extracted manuscript attachment |
| Audit training outputs or reconstruct native-grid counts | Original run tree, prepared chips and saved development predictions as described below |
| Retrain the models | Dataset snapshots, preparation settings, encoder and compatible software environment |

## Environment and assets

Use Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m obsflood paper --help
python -m obsflood prepare --help
```

Install `.[fetch]` additionally when building online inputs. `pyproject.toml` and the requirements files specify dependency lower bounds, not a frozen environment. `environment.yml` provides a Conda setup with Python 3.12 but does not lock all package builds. Record the actual environment alongside any new run.

[requirements-review.txt](../requirements-review.txt) records the direct dependency versions installed in the Python 3.12.16 review environment on 15 December 2026. It is not the original training environment or a lock of transitive packages. Its header identifies optional fetch packages absent from that environment. Successful lightweight review checks therefore do not establish that every online reader/downloader has been exercised. Use an independent environment when reproducing these pins rather than changing an active experiment's environment.

Full reproduction needs raw dataset versions, the prepared corpus/chip sets, their frozen split and provenance records, and the required pretrained encoder. Existing-result analysis instead needs the corresponding saved results and, for some modes, cached development arrays. These assets are not included in a clean code export. Missing assets are not evidence that the published numerical checks have been reproduced. The manuscript attachment contains anonymous aggregates and scripts. Model weights and original imagery are excluded. See [DATA.md](DATA.md).

For machine-specific paths:

```bash
cp configs/local_paths.example.yaml configs/local_paths.yaml
python -m obsflood prepare paths
python -m obsflood prepare chips list
```

Edit the copied file for your installation before the checks. It is a local file and must not be included in the source release. Absence of the ImageNet encoder can trigger a training fallback; such a run is not the recorded primary configuration.

## Existing confirmation record

`record` reads an existing registration and stored artifacts. It never invokes `register`, opens a label session or loads a model for inference. Export to a new or empty directory separate from the source ledger and pilot directories:

```bash
python -m obsflood paper record --runs-root /path/to/recorded_runs --outdir /path/to/new_record_export
python -m obsflood paper record --verify /path/to/new_record_export
```

The source locations inferred for the full profile are `RUNS/ledger/r14_confirm` and `RUNS/r12_full/pilot`. Use `--registration-dir` and `--run-dir` when those locations differ. `--run-dir` accepts the pilot directory or its parent.

If the ledger does not contain the exact protocol and resolved-configuration snapshots, supply them explicitly:

```bash
python -m obsflood paper record --runs-root /path/to/recorded_runs --outdir /path/to/new_record_export_with_snapshots --protocol /path/to/protocol_at_read_R14_SPEC.md --configuration /path/to/resolved_configuration_at_read.json
```

Supplied snapshots must match the registration's digests. Do not substitute the current working-tree protocol: the R14 file now contains a later note. A missing snapshot is identified in the export manifest; exporting other stored files does not establish that all evidence is available.

The default checks small artifact digests and record/marker consistency. It reports pipeline content as **not checked**. To stream and hash the registered arrays and checkpoints as bytes, without decoding labels or performing inference, request it explicitly:

```bash
python -m obsflood paper record --runs-root /path/to/recorded_runs --outdir /path/to/new_verified_record --hash-pipeline
python -m obsflood paper record --verify /path/to/new_verified_record --run-dir /path/to/recorded_runs/r12_full/pilot --hash-pipeline
```

This can read large files. It checks the ordered aggregate against the stored registration; it does not run the pipeline. The export contains copied registration/marker/row artifacts, available confirmation summaries, `summary.md`, `export_manifest.json` and its SHA-256 file. Historical method keys in source rows remain unchanged; presentation labels identify the residual Normal row correctly as `Difference, design-based Wald`.

The original confirmation binds commit `6521440da62129e0a9feb61a96dd3c2306ecb180`. The expected registration SHA-256 is `958c62cbde50e4780ae6bb3fc0272f524cafa5df4ca51c235ee6adf1317f2673`; protocol and resolved-configuration digests begin `c964ff79` and `30b9642e`. Hash consistency does not prove the time of first label access. The original repository was private and the records were author-controlled. A current source export, which includes later audit commands, is not the original frozen code tree.

`paper register` is retained for constructing a prospective registered workflow. It writes a new record and is not the command for checking or exporting an existing one. Do not replace a completed original record to accommodate a revised analysis. The stored C1/C2/C3 decisions remain unchanged.

## Read-only audits of existing sources

Every audit writes to a new directory outside the recorded runs root. The default `stored` mode reads only:

```text
RUNS/r12_full/pilot/confirm/events.csv
RUNS/r12_full/pilot/alloc/mass_events.csv
```

```bash
python -m obsflood paper audit --runs-root /path/to/recorded_runs --out /path/to/new_stored_audit
```

The output is `fixed_development_cuts.csv`, `heldout_width_scales.csv`, `event_vs_group_weights.csv`, `keyed_confirmation.csv` and `metadata.json`. It checks anonymous event joins, fixes group cutpoints from development summaries and reports width scales and weighting alternatives. These are descriptive post-hoc analyses. The stable anonymous confirmation keys identify stored events/groups; they do not authorize publication of identifiable raw-data metadata.

The metadata overlap mode reads development designs, chip manifests and each selected chip's metadata, not its label array:

```bash
python -m obsflood paper audit --runs-root /path/to/recorded_runs --out /path/to/new_overlap_audit --mode overlap
```

It writes `development_overlap.csv` and `metadata.json`. Footprint overlap alone cannot measure reference-positive area bias.

The support mode additionally reads existing development label/valid arrays and cached outer-model predictions. It requires explicit array access and supports development data only:

```bash
python -m obsflood paper audit --runs-root /path/to/recorded_runs --out /path/to/new_support_audit --mode support --scope development --allow-development-arrays
```

It writes `development_unique_support.csv` and `metadata.json`, including original/unique `N`, `A`, `P`, hard-map counts and stratum counts. The union rule chooses the first valid observation in sorted chip-ID order only where its preconditions hold. Cross-CRS support, non-10-m or rotated grids, grid misalignment, missing/different overlap dates and conflicting overlap labels are refused and reported per event. Such events are not silently merged or imputed. This is an area/stratum audit; it does **not** recompute interval calibration or coverage on the revised support.

`--hazards flood fire` selects the hazards. `--max-events N` limits the overlap/support modes to the first N events per hazard in deterministic order; it does not apply to the stored-result mode. A limited run is not a complete audit. `--run-name` selects a directory other than `r12_full` when needed. Missing files or invalid schemas are errors. `complete_with_refusals` means the audit completed but some unique-support events were not eligible, not that those events passed.

The separate `tools/support_interval_sensitivity.py` consumes a completed support audit and compares the frozen Wilson interval on original and eligible unique support by enumerating the two-stratum hypergeometric sampling distribution. It reads only the saved support counts, reports refusals, and does not recalibrate C1, the difference interval or C3. The eligible comparison removed repeated valid observations from 12 floods and two fires. The original held-out results are unchanged. See [the fixed analysis choices and commands](SUPPORT_SENSITIVITY.md).

## Training and analysis execution

Preview the dependency graph before starting computation:

```bash
python -m obsflood paper run --profile full --dry-run
```

This prints a plan and starts no stages. It can create the run/log directory. A fresh full run can train the primary and variant networks; the original study used 104 fold models plus eight dropout models. It requires substantial data, disk space and GPU time. An existing run may reuse completed stages when their fingerprints match.

For a new reproduction with the required prepared assets and configured paths:

```bash
python -m obsflood paper run --profile full
```

Use a separate runs root for a new experiment and configure its chip-set location explicitly when reusing prepared data. Avoid treating a modified configuration in the original results directory as the frozen experiment. Missing optional scopes can yield skipped stages; inspect the report before claiming a full reproduction.

The synthetic end-to-end workflow creates artificial data and **trains small networks**:

```bash
python -m obsflood paper run --synthetic --runs-root runs_synthetic
```

Its verdicts are indicative machinery checks and have no scientific interpretation. The `quick` profile also changes folds, training and other settings. Neither is a reproduction of full-profile numerical results. `prepare synth` creates corpus fixtures and is a separate data-preparation utility; use its help to select output locations.

The following commands operate on existing finished study artifacts:

```bash
python -m obsflood paper report --profile full
python -m obsflood paper sens --profile full
python -m obsflood paper alloc --profile full
```

`report` rewrites the run report. `sens` and `alloc` compute development analyses and write their own output folders; unlike `record` and the stored audit, they can read cached arrays. They do not train dependencies. `sens --skip` and `alloc --skip` omit named parts as described by each command's help. Their additions are exploratory.

For stage execution, `--only STAGE` includes unfinished dependencies; on a fresh run this may train models. `--force STAGE` recomputes selected stages and `--force all` is broad. `--budget-hours H` stops starting stages after the budget; it does not interrupt a running stage. An interrupted stage can be resumed by the same command, but an interrupted model may restart training. Keep the ledger and completed confirmation artifacts intact.

## Output layout

```text
RUNS/
  chips/                         prepared input sets, unless chips_root is configured elsewhere
  ledger/r14_confirm/            original registration, markers and stored confirmation rows
  r12_full/pilot/
    report.md, report.json       reports of finished stages
    r12.log                     execution log
    base/, fbase/               primary fold models, designs and prediction caches
    calib/, fcalib/             fitted thresholds and temperatures
    tables/                     event and unit summaries
    intervals/, design/, assisted/   area-interval development results
    confirm/                    recorded confirmation summaries and anonymous event rows
    sens/, alloc/               subsequent development analyses
    figures/                    figures generated from result tables
```

Other profiles use `r12_quick` or a `_synthetic` suffix. Existing raw CSV columns have different width meanings: C1 stores full relative width, C2 stores relative half-width, and C3 stores an extent ratio. Do not divide all stored columns by two. Use the named audit/report functions rather than joining tables by incidental row numbers; older allocation and mass tables number events differently.

## Controlled background review

On Linux, the helper runs selected small tests, the default stored-result audit, a record export and verification in sequence:

```bash
python tools/run_review_background.py --out /path/to/new_review --runs-root /path/to/recorded_runs
python tools/run_review_background.py --status /path/to/new_review
```

Launch returns a queued status and process ID; it is not a passed result. Check `status.json` and the step logs through completion. The output directory must be new and separate from recorded runs. `--skip-tests` runs only the stored audit/export/verification steps.

The defaults use one CPU core, one thread per numerical backend, nice level 19, idle I/O priority and disabled CUDA. The tool requires Linux CPU affinity and `ionice`, at least 4 GiB of available RAM and 2 GiB of free disk. Each step has a 300-second timeout. `--min-memory-gb` can raise the RAM requirement; `--timeout` sets a per-step limit between 1 and 1800 seconds. A resource failure or timeout stops only the tool's own child process group and is recorded as stopped/failed. It does not stop another project's training process.

This helper does not launch training, full pipeline hashing, overlap/array-support audits or a confirmation read. A successful run means the selected lightweight checks completed; it does not establish complete experimental reproduction.

## Clean source export and release

The source and accompanying documentation are licensed under [MIT](../LICENSE); [CITATION.cff](../CITATION.cff) describes the software, without inventing a paper DOI. Prepare a snapshot as follows:

```bash
python tools/export_public.py --dry-run
python tools/export_public.py --out /path/to/ObsFlood-public
```

With no arguments, the exporter defaults to the same read-only preview. `--repo /path/to/source` selects another source tree. The destination must be new or empty; a destination inside the source repository is allowed only under `dist/exports/`. Supplying `--dry-run` previews even when `--out` is present.

The exporter selects approved UTF-8 source/configuration/documentation files and excludes Git metadata, `legacy/`, runs, datasets, checkpoints, local paths, caches, logs and binaries. It scans selected files for machine-specific home paths and high-confidence credential patterns. Findings report file, line and rule without printing matched credential values, and block actual export. There is no bypass flag. Review the selected paths and content: pattern matching is not a guarantee that every sensitive item has been detected. `export_manifest.json` lists relative file paths, byte counts and SHA-256 digests.

The private development repository's old commits may contain archived code or other excluded material. Adding a `.gitignore` entry does not remove that history. Create a new repository from the clean snapshot instead of pushing the old repository's branches or tags:

```bash
git -C /path/to/ObsFlood-public init -b main
git -C /path/to/ObsFlood-public add .
git -C /path/to/ObsFlood-public diff --cached --stat
git -C /path/to/ObsFlood-public diff --cached
```

After reviewing the staged content and manifest, the initial local commit can be created:

```bash
git -C /path/to/ObsFlood-public commit -m "Initial public source release"
```

These commands create a local release candidate and do not add a remote or push. The public destination and final upload remain separate actions. Keep the frozen original code snapshot, registration and numerical evidence as separately identified artifacts: the clean current source contains later audit utilities, while its exporter intentionally omits original run results and model weights.

## Verification boundary

The test suite includes statistical formulae, sampler/guard behavior and synthetic integration fixtures. Run a deliberately scoped selection when checking an edit; the whole synthetic pipeline is not a lightweight test. Passing tests does not prove conformal exchangeability, precise data-version recovery, or real-data reproduction.

The attachment supports recalculation from the supplied summaries and counts. Model weights and imagery are excluded. The historical GEOID-Flood version and full training environment remain unresolved. Regenerating all counts from the original imagery would require the original source manifest and training artifacts.

## Manuscript attachment

Extract `ObsFlood_Reproducibility_Materials.zip` from the paper's supplementary files. Set `EVIDENCE` below to the directory containing `MANIFEST.json`. Use a fresh output directory outside the extracted archive. The verifier checks for missing, modified and extra files, so keep outputs and Python caches separate.

The current repository reads both layouts automatically. Extract each archive into its own directory. Renaming folders invalidates the attachment manifest.

| Input | Attachment with short names | Earlier attachment and public data release |
|---|---|---|
| Planning results | `planning/results/` | `planning_20261227/results/` |
| Development cutpoints and held-out summaries | `submission_evidence/stored_audit/` | `submission_evidence_20261215/stored_audit/` |

For the [source snapshot cited in the paper](https://github.com/SamuelZHC/obsflood/tree/f95dd4e200d9a8e8f742f8e74f5ef5139e5d147d), use the public data release or the earlier attachment. The attachment with short names includes scripts adapted to those paths. The verifier and `figure_confirmation.py` require a full attachment. With the smaller data release, use the [planning commands](../tools/planning/README.md) to redraw Figures 3–5 from archived summaries.

### Verify and redraw the saved results

Run from the public source checkout. The planning workflow uses Python 3.11 or newer with NumPy, SciPy and Matplotlib. Install Liberation Sans for consistent figure typography.

```bash
python -m pip install numpy scipy matplotlib
EVIDENCE=/path/to/ObsFlood_Reproducibility_Materials
OUT=$(mktemp -d)
printf 'Results: %s\n' "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B "$EVIDENCE/tools/verify_attachment.py"
python -B "$EVIDENCE/development_followup/tools/tabulate.py"
python -B tools/figure_confirmation.py --tables-root "$EVIDENCE" --out "$OUT/heldout"
```

The verifier checks the supplied files and recomputes selected tables. The second command checks Tables S18–S19. The last command regenerates the held-out summaries, an earlier plot and Table S20. Its historical `figure8` filenames refer to the data behind **Figure 3** of the current paper. The current drawing comes from `figures.py`.

Use `python -B "$EVIDENCE/tools/verify_attachment.py" --grid` to recalculate the two budget grids. The attachment also supports `python -B "$EVIDENCE/tools/verify_attachment.py" --diagnostics` with NumPy and SciPy. This checks the nine additional diagnostic CSVs using the archived planning outputs. Reproducing their exact bytes may require the recorded package versions.

**Figure 2.** The map uses the 433 archived event centres rounded to 0.1 degree. With the research package installed, supply the Natural Earth 1:110 million land polygons in GeoJSON format and run the following from the same directory.

```bash
export EVIDENCE OUT
export LAND=/path/to/ne_110m_land.geojson
python -B - <<'PYTHON'
import csv
import os
from pathlib import Path

from obsflood.r12 import figures

with (Path(os.environ["EVIDENCE"]) / "figure_tables/fig_map.csv").open() as f:
    centres = [dict(row, lon=float(row["lon"]), lat=float(row["lat"])) for row in csv.DictReader(f)]
plt, _ = figures.setup(600)
figures.fig_map(None, plt, Path(os.environ["OUT"]) / "map",
                {"land": os.environ["LAND"], "tiff": False}, 0.9, centres=centres)
PYTHON
```

Figure 1 needs the original image chips and predictions. The attachment supplies its interval values, not image arrays. Point locations in the published illustration match the chip, reference label and score bin saved for each sampled point.

### Recompute the planning analysis

Run the following in the same shell. Adjust `--jobs` to the available CPU cores. To use the supplied results, skip the first two lines and set `RESULTS="$EVIDENCE/planning/results"` or `RESULTS="$EVIDENCE/planning_20261227/results"` according to the table above.

```bash
RESULTS="$OUT/results"
python -B tools/planning/planning.py --archive "$EVIDENCE" --out "$RESULTS" --jobs 4
python -B tools/planning/diagnostics.py --archive "$EVIDENCE" \
    --results "$RESULTS" --out "$OUT/diagnostics"
python -B tools/planning/budget_grid.py --archive "$EVIDENCE" --results "$RESULTS" --out "$OUT/grid" --jobs 4
python -B tools/planning/tables.py --grid "$OUT/grid" --diagnostics "$OUT/diagnostics" --results "$RESULTS" \
    --heldout "$EVIDENCE/development_followup/tables/heldout_precision.csv" --out "$OUT/tables"
python -B tools/planning/figures.py --results "$RESULTS" \
    --heldout "$OUT/heldout" --out "$OUT/figures"
```

To use only the attachment, follow its README and run its own scripts. To redraw the manuscript figures directly from archived summaries, pass `--heldout "$EVIDENCE/reviewer_outputs/figure8_s20"` to `figures.py`. The `tables.py` command reads a single held-out CSV file.

| Output | What to check |
|---|---|
| `results/record.json` | Event counts, numerical agreement with 544 stored design calculations at 50 and 100 points and an interpolation check |
| `figures/fig_heldout.pdf` | Figure 3, held-out coverage and grouped widths |
| `figures/fig_needed.pdf`, `figures/fig_examples.pdf` | Figures 4–5, sample budgets and worked surveys |
| `tables/` | Tables 2–3, S21–S25 and S30–S32, including multipart tables, and the worked examples in Section S5 |
| `grid/` | Even and square-root allocations at 30 budget levels per hazard and the 51-level flood check (Tables S31–S32) |
| `diagnostics/` | Additional checks for Section S5 and Tables S26–S31, covering fixed budgets, stopping, label errors and the retrospective equal-allocation comparison |

Compare outputs with `results/`, `latex/`, `figures/`, `grid/` and `diagnostics/` under the attachment's planning directory. Check numerical differences before rounding. Software versions and plot metadata can affect file digests. The original planning computation used Python 3.13.18, NumPy 2.5.5 and SciPy 1.18.1. The later review used Python 3.12.16 with the same NumPy and SciPy versions. See [methods](METHODS.md#sample-planning) for the design and [results](PAPER_CHANGES.md) for interpretation.

### Distinguish the recorded versions

- The private evaluation commit `6521440` records the prespecified checks. The public registration extract omits the private repository's remote branch list. The original digest remains in the historical manifest and start and completion records. The verifier reports `original_registration_verified=false` by default. To verify the original digest, supply the separately retained file with `--original-registration /path/to/registration.json`. Use `paper record --verify` for a complete original export.
- Public baseline [8b9982a](https://github.com/SamuelZHC/obsflood/tree/8b9982aba19dee47958d161f585999f587a952a8) plus the separately supplied support script produced the spatial comparison. For the historical rerun from saved counts, see the attachment's Wilson support instructions. For a new audit on local development arrays, see [support sensitivity](SUPPORT_SENSITIVITY.md).
- Public version [1bc437d](https://github.com/SamuelZHC/obsflood/tree/1bc437de245cb749c0e228c2ef622fe187114aa1) contains the earlier plotting and support utilities. Use the current release or the accompanying scripts for sample planning. All later analyses leave the original C1–C3 decisions unchanged.
