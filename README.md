# ObsFlood

**Coverage and precision of area intervals for Sentinel-1 flood and burned-area maps** [中文](README_ZH.md)

For the manuscript by Ningsheng Liao, Haocheng Zhao, Mi Zhu and Bo Peng, see [analysis notes](docs/PAPER_CHANGES.md). To reproduce Figure 8 and Tables S18–S20 from the accompanying archive, use the [attachment instructions](docs/REPRODUCIBILITY.md#manuscript-attachment).

Source code and accompanying documentation are licensed under the [MIT License](LICENSE). Software citation metadata is in [CITATION.cff](CITATION.cff).

Source repository: [SamuelZHC/obsflood](https://github.com/SamuelZHC/obsflood).

ObsFlood compares intervals for the area assigned by a reference product on an event's scored image chips, with no labels from the new event and with a small stratified sample of reference points. It covers 140 flood and 187 burned-area development events, followed by a frozen evaluation on 64 flood and 42 burned-area events.

The target is a reference-product area on a limited observation domain. It is not the physical disaster extent or necessarily the area of a unique geographic union. The reference masks supply simulated points; real independent interpretation was not evaluated.

## Main results and their limits

At nominal 90% coverage, the primary interval without points covered 52/64 held-out floods and 38/42 burned-area events. **The prespecified primary check C1 failed for floods.** With 50 or 100 points, the frozen Wilson-type and calibrated difference intervals reached approximately 91–94% mean draw coverage. At 100 points, however, only 24/64 flood and 25/42 burned-area events had a Wilson median half-width within 20% of the predicted-area scale. When the denominator was the reference total, the corresponding figures were 15/64 and 12/42. The observed reference total is available only retrospectively.

The implemented cross-fitting is evaluated empirically; ideal conformal guarantees do not automatically apply. The Wilson implementation is the frozen **limit-variance variant**, not the standard Yan–Su formula. The held-out baseline called `design-based Normal` is a **difference-estimator residual interval**, not the direct stratified-proportion Wald interval. Wilson and difference methods use separate point-sampling streams. See [methods](docs/METHODS.md) for these distinctions and [paper results](docs/PAPER_CHANGES.md) for the model and sampling comparisons.

## Install

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m obsflood paper --help
```

The optional `fetch` dependencies are needed for online corpus preparation, not for reviewing stored result tables:

```bash
python -m pip install -e '.[fetch]'
```

The dependency lower bounds describe supported packages. [requirements-review.txt](requirements-review.txt) records direct dependency versions observed during the December 2026 review; it is neither the original training lockfile nor a transitive lock. Raw data and trained checkpoints are not included in a clean source export. [Data](docs/DATA.md) and [reproducibility](docs/REPRODUCIBILITY.md) describe the required assets and current availability limits.

[CI](.github/workflows/tests.yml) checks interfaces and audits on Python 3.11 and 3.12. The Python 3.12 job also checks the Wilson support comparison on small synthetic populations using CPU PyTorch. See [GitHub Actions](https://github.com/SamuelZHC/obsflood/actions/workflows/tests.yml) for run status.

## Review existing results

The `paper` command is the public entry point. `r12` remains a compatibility alias; internal configuration keys and recorded directories retain their original names.

```bash
python -m obsflood paper record --help
python -m obsflood paper audit --help
python -m obsflood paper audit --runs-root /path/to/recorded_runs --out /path/to/new_audit
```

The default audit reads stored anonymous CSV rows and writes new descriptive tables. It does not train models, open held-out label arrays or revise the frozen decisions. The output directory must be new and outside the recorded runs root. Geographic-overlap and restricted development-support audits are separate modes; their inputs and limits are documented in [the reproduction guide](docs/REPRODUCIBILITY.md).

## Run the study

Copy and edit the machine-path example, then inspect the plan:

```bash
cp configs/local_paths.example.yaml configs/local_paths.yaml
python -m obsflood paper run --profile full --dry-run
```

A full run requires the prepared datasets and pretrained encoder listed in [DATA.md](docs/DATA.md), and can train many models. The complete synthetic run also trains models; it is not a lightweight installation check. `--only` resolves dependencies and can start training on a fresh output tree. Use the detailed [reproduction guide](docs/REPRODUCIBILITY.md) before launching either.

Completed stages can be reused and reports regenerated. The original confirmation record and exposure ledger must be preserved. A new analysis or source cleanup does not make previously exposed events unseen again.

## Repository map

| Path | Purpose |
|---|---|
| `obsflood/` | Paper workflow, statistical methods, data preparation and shared execution code; [module roles](docs/METHODS.md#code-map) |
| `configs/` | Paper settings, inherited core/data configuration, fixture settings and a local-path template |
| `tests/` | Formula, sampling, guard and synthetic integration checks; tests do not reproduce the real-data study |
| `tools/` | Clean source export and controlled review/background utilities |
| [docs/METHODS.md](docs/METHODS.md) | Target, estimators, metrics, implementation qualifications and recorded outcomes |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Installation, audit, execution, result layout and verification |
| [docs/DATA.md](docs/DATA.md) | Data classes, domains, overlap, required assets and version limitations |
| [docs/PAPER_CHANGES.md](docs/PAPER_CHANGES.md) | Recorded outcomes and exploratory comparisons |
| `docs/dev/*_SPEC.md` | Working-tree historical protocols at their original paths; these are not substitutes for registration-bound snapshots |

## Prepare a public source snapshot

```bash
python tools/export_public.py --dry-run
python tools/export_public.py --out /path/to/ObsFlood-public
```

The exporter defaults to preview without `--out`. It excludes `.git`, `legacy/`, local machine configuration, datasets, checkpoints, caches and run outputs, and writes a file-digest manifest. Build a new Git repository from the reviewed export rather than publishing the private repository's existing history: `.gitignore` does not remove historical files. The [release workflow](docs/REPRODUCIBILITY.md#clean-source-export-and-release) stops before any push.

The clean source snapshot is separate from the paper's numerical evidence and original frozen code. Dataset and pretrained-asset terms remain those of their providers. The manuscript attachment supplies anonymous results and count-based checks. The software release contains no model weights or original imagery.
