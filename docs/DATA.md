# Data and spatial support

The paper evaluates reference-product areas on scored chips. It does not observe the physical disaster footprint directly. Complete masks are available to the retrospective evaluator, which uses them to compute the target area and simulate point sampling; the intended sampled-label setting would require an interpreter to apply the same reference protocol to a probability sample.

## Study populations

| Hazard and set | Events | Linked groups | Scored chips |
|---|---:|---:|---:|
| Flood development | 140 | 95 | 4,530 |
| Flood confirmation | 64 | 37 | 2,969 |
| Burned-area development | 187 | 185 | 5,492 |
| Burned-area confirmation | 42 | 39 | 1,058 |

The five flood development collections contribute 67 ImpactMesh-Flood, 26 GEOID-Flood, 26 Kuro Siwo, 14 C2S-MS and 7 Sen1Floods11 events. Burned-area development uses the training and validation activations of ImpactMesh-Fire. The confirmation part uses flood events previously set apart and ImpactMesh-Fire test activations absent from its training and validation parts.

| Collection | Positive reference class used | Temporal interpretation |
|---|---|---|
| ImpactMesh-Flood | Released flood and permanent-water classes combined | CEMS-derived product, not necessarily water present at the SAR overpass; treatment of flood traces is not fully documented |
| GEOID-Flood | Released flood delineation plus the dataset's permanent-water layer | Reference-product date may differ from the acquired SAR date |
| Kuro Siwo | Flood and permanent water combined | Expert SAR labels associated with the collection imagery |
| C2S-MS | Released water class | No separate permanent-water class in this binary reference |
| Sen1Floods11 | Water in hand-labelled chips | Reference labels and source imagery follow the collection's protocol |
| [ImpactMesh-Fire](https://huggingface.co/datasets/ibm-esa-geospatial/ImpactMesh-Fire) | Released CEMS burn-scar mask | We used the dataset's `pre_event` and `post_event` acquisitions. The time labels alone do not establish when scar delineation was completed. |

The processing acquisition lies 1–4 days after the recorded collection date for 19/26 Kuro Siwo development events and 1–9 days after it for 11/26 GEOID-Flood development events. Those are offsets from the dataset's recorded date, not a complete measurement of reference-to-overpass delay.

## Domains and filtering

Scoring keeps at most 64 eligible 256 × 256 chips per event, using a seeded hash. Before that limit, chips must have labels and the required model inputs. Pixel validity combines reference validity with input validity: flood chips use the post-event SAR validity/finite mask; fire chips also constrain pre- and post-event finite values and accepted ranges. The published code, chip-set metadata and resolved configuration define the exact filters.

The cap excludes some available support in 37/140 flood and 45/187 burned-area development events. The 37 capped flood events contain 22,220 input-bearing chips, of which 2,368 are scored; the largest contains 5,066. The fire builder also has an earlier cap of 256 chips per event. A count of capped events is not a sensitivity analysis of complete-AOI area intervals.

For an operational study, the valid target domain must be fixed before drawing labels. The present retrospective domain depends partly on reference-valid masks, so transferring it to a setting with only a few interpreted labels requires an independently specified domain. The complete reference mask is not assumed available to the operational user.

## Spatial dependence and overlap

Events with chips overlapping by at least 10% of the smaller footprint within 30 days are linked. Linked groups are kept intact in folds and used for confirmation uncertainty resampling. For floods, the preflight link check precedes the protected label read. For fire, the geometric link check occurs during the registered confirmation workflow after chip construction and before scoring. The stored confirmation metadata reports no links to development groups. This is not evidence that every relevant relation was independently audited before any fire label was decoded.

Within an event, the original area totals count observation pixels by chip identity. Exact duplicate and partly overlapping footprints are therefore relevant even if folds are correctly separated. The earlier development sensitivity removed 37 exactly repeated flood chips; it did not resolve all partial overlaps or establish unique geographic support.

A subsequent metadata-only audit found partial, non-identical overlaps in 39/140 flood and 18/187 fire development events. In the most affected fire event, the partial-overlap geometric repeated area was 34.90% of summed chip footprint area. This calculation used same-CRS, axis-aligned 10 m UTM rectangles. It did not inspect valid or positive pixels and must not be described as a 34.90% bias in reference area or interval coverage. Cross-CRS geographic unions were not computed.

The development support audit is restricted to comparable grids/dates and consistent overlap labels. It reports unsupported or conflicting events rather than choosing an undocumented merge rule. Its purpose is to examine how a defined unique support changes stored prediction/reference totals. The separate [Wilson comparison](SUPPORT_SENSITIVITY.md) uses these counts on the eligible development subset. The original confirmation estimates still refer to the scored observations.

## Inputs to sample planning

The manuscript attachment supplies anonymous development counts in `development_followup/support_flood/` and `development_followup/support_fire/`. The [planning workflow](REPRODUCIBILITY.md#manuscript-attachment) uses the `*_original` columns of eligible rows. These represent observations before the spatial deduplication experiment. They cover 107 of 140 floods and 165 of 187 fires. The remaining events lack comparable counts under the support rules above.

Two eligible fires have zero reference area. They contribute to coverage and stopping summaries for all events. Relative-to-reference precision requires a positive reference area, leaving 107 floods and 163 fires. Comparisons requiring both positive reference area and a nonempty mapped hazard stratum use 103 floods and 151 fires.

## Required local assets

The source distribution contains no raw imagery, reference masks or trained fold checkpoints. For full reproduction, obtain the original datasets under their providers' terms and configure their locations in `configs/local_paths.yaml`, based on [the example](../configs/local_paths.example.yaml). In particular:

- `paths.obsflood.corpus_root` identifies the built corpus and its frozen split/access metadata.
- `paths.obsflood.chips_root`, when supplied, identifies prepared chip sets; the default is below the runs root.
- `paths.obsflood.impactmesh_fire` identifies the ImpactMesh-Fire archives.
- `paths.official_assets.resnet50_imagenet` identifies the pretrained encoder file. A fallback to random initialization is not a reproduction of the recorded primary configuration.

The main prepared sets are `corpus_dev` and `fire_s1`; `corpus_confirm` and `fire_confirm` are artifacts of the recorded confirmation workflow. Optional reference and benchmark sets support auxiliary measurements. Their absence must be reported as missing/skipped, not silently interpreted as a complete study.

## Version and availability status

Provider names and mutable download URLs alone do not identify an immutable experimental dataset. The GEOID fetch code records file digests and now accepts an explicit upstream revision for both the shard index and shards:

```bash
python -m obsflood prepare corpus fetch-geoid --scope dev --revision DATASET_COMMIT --list
```

Replace `DATASET_COMMIT` with a verified full commit hash from the dataset repository; tags and branches are also accepted but are mutable references. `--list` previews the requested download selection using the configured corpus and destination; remove it to perform the download. The default remains `main` for compatibility and is explicitly unresolved. Use a new configured destination when changing the source revision, rather than mixing it with historical files.

The new `.obsflood_geoid_source.json` sidecar binds a new destination to a source request. `.obsflood_geoid_sources.jsonl` appends request provenance, the index digest, extracted-shard digests and reuse counts. `requested_revision` records the request; `revision_status` distinguishes `requested_commit`, `unresolved` and `offline_unverified`, while `resolved_commit` remains unset. These controls do not retrospectively determine the source of existing files. An explicit new revision is refused for a populated historical destination with no revision binding.

The precise GEOID release/revision used by every recorded experiment is still unknown. A data-repository revision cannot be inferred from a code-repository revision, and adding a download option does not resolve the historical provenance gap.

Before archival release, the authors need to supply a dataset manifest containing release/revision, download date, file inventory and SHA-256 digests, together with any dataset-specific exclusions and transforms. Dataset upgrades must be evaluated separately on development data; they must not silently replace the inputs of the frozen confirmation.

No persistent public dataset mirror or trained-weight download is asserted by these documents. The clean code export is not a complete data-and-weight archive. Access to the recorded local artifacts is required for `paper record` pipeline verification, rebuilding model outputs and reconstructing the original image-based examples. The attachment contains the numerical inputs for Figures 3–5. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

ObsFlood source code and accompanying documentation use the [MIT License](../LICENSE). That license does not relicense third-party datasets, imagery or pretrained assets, and it does not grant dataset redistribution rights. Follow each provider's terms.
