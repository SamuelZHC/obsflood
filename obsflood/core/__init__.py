"""The layer shared by the chip-set commands and every pilot round.

    run         the run context (config, profile, synthetic mode, output folders, chip sets, corpus)
    options     the command-line options of a run (standard library only)
    engine      the stage engine: registry, identity, reuse, skip and error handling, the runner
    folds       event-grouped cross-validation folds and seeded chip subsets
    design      folds over the events of a chip set; the input sets and the chips that carry them
    audit       chip footprints, overlaps across clusters and the linked groups the folds use
    score       per-chip records of a water prediction pooled per event
    archs       the architectures a round compares
    thresholds  threshold searches and logistic recalibration of a water logit; Otsu and split-based thresholds
    anchors     physical anchors of a chip (no label is read)
    paired      variance decomposition and paired comparisons of per-event scores

This package imports nothing at import time, so that the command-line parser stays light.
"""
from __future__ import annotations
