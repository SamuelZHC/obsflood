# ObsFlood

**Planning reference samples for area estimates from Sentinel-1 flood and burned-area maps**

Ningsheng Liao, Haocheng Zhao, Bo Peng and Mi Zhu · [中文](README_ZH.md)

How many points should an analyst check before reporting water or burned area? ObsFlood compares intervals with and without new labels, estimates the effort required for a given interval width and simulates surveys that add points in stages.

The measured area is the sum of reference-labelled pixels on at most 64 scored image chips per event. Some flood datasets include permanent water. Overlapping chips can count a location more than once. We draw labels from existing masks. This design measures sampling uncertainty on those observations and leaves the cost and reliability of independent human interpretation open.

We completed the [held-out evaluation](docs/METHODS.md#frozen-confirmation-and-subsequent-analyses) on 19 November 2026 (Supplement S2). The [first public code snapshot](https://github.com/SamuelZHC/obsflood/tree/8b9982aba19dee47958d161f585999f587a952a8) is dated 15 December. Later that month we used archived counts and summaries to explore sample sizes and allocation rules (Supplement S5).

For the planning analyses alone, download **ObsFlood_Sampling_Data.zip** from the [sampling data release](https://github.com/SamuelZHC/obsflood/releases/tag/sampling-data-2026-12-27). Unzip it and use the [five standalone commands](tools/planning/README.md) with the extracted data directory. The full attachment below also includes the historical record and its verifier.

## Reproduce the sample planning results

The current scripts recognise both [attachment layouts](docs/REPRODUCIBILITY.md#manuscript-attachment). Extract each archive separately and keep its directory names intact.

Use a checkout of this [source repository](https://github.com/SamuelZHC/obsflood) and the extracted manuscript attachment `ObsFlood_Reproducibility_Materials.zip`. The CPU workflow uses the supplied counts and event summaries. It requires neither training nor imagery. Run the following from the repository root with Python 3.11 or newer. Replace the example path with the directory containing the attachment's `MANIFEST.json`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib
EVIDENCE=/path/to/ObsFlood_Reproducibility_Materials
python -B "$EVIDENCE/tools/verify_attachment.py"
OUT=$(mktemp -d)
python -B tools/planning/diagnostics.py --archive "$EVIDENCE" --out "$OUT/diagnostics"
printf 'Results: %s\n' "$OUT/diagnostics"
```

The verifier checks the archive and regenerates selected tables. The diagnostics command uses the archived planning results by default. To recalculate the budgets first, redraw **Figures 3–5** and reproduce **Tables 2–3 and S18–S32**, follow the [reproduction guide](docs/REPRODUCIBILITY.md#manuscript-attachment). Keep all new outputs outside the attachment.

## What the study found

- **Prespecified evaluation.** After development on 140 floods and 187 fires, the interval without points covered 52/64 held-out floods and 38/42 fires. The primary check C1 failed for floods. With 50 or 100 points split equally between mapped hazard and background, the Wilson-type and calibrated difference intervals averaged 91–94% coverage at a nominal 90%. A subsequent check found that at 100 points only 15 floods and 12 fires had a median Wilson-type half-width within 20% of the reference area.
- **Exploratory planning.** We used archived stratum counts for 107 development floods and 165 fires. Two fires had zero reference area and were excluded from reference-relative precision calculations. With 30% of points allocated to the mapped class, the median estimated budget for a median half-width of 20% rose from 85 to 1,885 points for floods and from 79 to 663 for fires across the high to low predicted-share groups. These budgets describe a typical draw. An individual survey can need many more points.
- **Sharing the summed predicted requirements.** Giving each event its predicted median requirement improved precision for low-share maps but reduced mean attainment overall. In a subsequent comparison, weighting by the square root of predicted need raised attainment from 65.8% to 71.1% across floods relative to even division. Both rules gave about 58.7% across fires. Compared with even division, square-root allocation improved both low-share groups and reduced attainment in both high-share groups. At half or a quarter of this total, even division gave higher mean attainment for both hazards.
- **Stopping.** In simulations, a survey started at 50 points and doubled up to 1,600. The analyst could compare half-width with the current estimate. Retrospective evaluation also compares it with the known reference area. Neither test alone determines whether the interval covers that area.

See [paper results](docs/PAPER_CHANGES.md), [methods](docs/METHODS.md) and [data limitations](docs/DATA.md). The budget and stopping analyses followed the held-out evaluation. They leave the original C1–C3 decisions unchanged.

## Run the mapping workflow

For the full package, install the additional dependencies and inspect the commands. The numerical review above can run separately.

```bash
python -m pip install -e '.[test]'
python -m obsflood paper --help
python -m obsflood paper record --help
python -m obsflood paper audit --help
```

Add `python -m pip install -e '.[fetch]'` for online corpus preparation. To plan a full run, copy and edit the machine-specific path template before previewing the dependencies.

```bash
cp configs/local_paths.example.yaml configs/local_paths.yaml
python -m obsflood paper run --profile full --dry-run
```

A full run requires prepared datasets and an encoder. The full and synthetic runs can both train networks. Selecting a stage with `--only` can also start training to satisfy dependencies. For archived runs, the [read-only audits](docs/REPRODUCIBILITY.md#read-only-audits-of-existing-sources) use the separate recorded run tree. Historical command aliases and configuration keys are preserved for compatibility with recorded runs.

[requirements-review.txt](requirements-review.txt) lists direct dependencies from a review environment. The original training environment and the GEOID-Flood revision remain incompletely recorded. The source release excludes imagery, masks and model weights. The manuscript attachment supports recomputation from derived data.

## Repository map

| Path | Purpose |
|---|---|
| [tools/planning/](tools/planning/) | Sample budgets, allocation, stopping, robustness checks and manuscript outputs |
| [obsflood/](obsflood/) | Data preparation, mapping, sampling and frozen evaluation workflow. See the [code map](docs/METHODS.md#code-map). |
| [configs/](configs/) | Study settings, shared data settings, synthetic fixtures and local path template |
| [tests/](tests/) | Formula, sampling, data-access and integration checks. See [CI](.github/workflows/tests.yml) and [run status](https://github.com/SamuelZHC/obsflood/actions/workflows/tests.yml). |
| [tools/](tools/) | Support comparison, held-out summaries, controlled review and [clean source export](docs/REPRODUCIBILITY.md#clean-source-export-and-release) |
| [docs/dev/](docs/dev/) | Historical working protocols. Use the registration-bound snapshots in the attachment to verify the original evaluation. |

Source and documentation use the [MIT License](LICENSE). Dataset and pretrained-asset terms remain those of their providers. See [CITATION.cff](CITATION.cff) for software and manuscript attribution.
