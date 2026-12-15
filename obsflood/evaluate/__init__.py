"""Evaluation: predictions, event histograms on a fixed logit grid, metrics, strata, operating points, statistics.

hist      score grid (EDGES, NBINS, bin_of), task scores from 3-class logits, evaluation strata (65 by default:
          observability, cover, terrain, d' bins, two-sided change, edge distance, exclusion type, label timing,
          endpoint strata), EventHist
timing    the label timing class of a tile (same_pass, near, far, unknown), label-free
metrics   counts, IoU/F1/precision/recall, AP with whole tie groups, matched-FPR and F1 thresholds, ECE, AUC
stats     keyed random streams, cluster bootstrap on histogram sums, paired comparisons, sign flips, Holm, MDE
predict   per-tile probability maps and event histograms of a trained cell (plus archive and fill variants)
fill      the fill variant: exclusion areas filled to the shoreline water level at the CAL operating point
pseudo    store views of the noflood (pseudo scenes from the latest archive frame) and no_optical variants
inject    injection-recovery (Q2): flood signals injected into the noflood pseudo scenes, the cell's detection
          next to label-free reference observers, kept as histograms
score     operating points from CAL, test metrics pooled / per event / per stratum
cli       'evaluate predict|score|compare'

The package imports nothing at module level so that 'python -m obsflood --help' stays fast; import the modules.
"""
