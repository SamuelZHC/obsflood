"""Tile datasets: input groups, normalisation, augmentation and dataset-balanced sampling.

inputs     input groups -> channels from the store layers (chain 'unified' or 'native'), archive statistics and frames
           upsampled from the archive grid, the one-hot landcover prior, the auxiliary per-pixel layers of the batch
           contract, layer filtering
normalize  per-channel mean/std from a fold's training tiles (nan-aware, pixel subsample), JSON round trip
dataset    TileDataset: training crops with flips, rot90, speckle and gain; full tiles padded to /32 for evaluation;
           labels only through the store's LabelGuard; the label protocol from the manifest (manifest_protocols);
           collate() pads spatial sizes and frame counts
sampler    dataset-balanced tile weights (none | sqrt | equal), a keyed deterministic sampler

Batch contract (models, losses and evaluation rely on it; obsflood/models/__init__.py repeats it): x (B, C, H, W)
float32 normalised with 0 for invalid values (groups post, pre, archive, terrain, optical, landcover; channel names in
data/inputs.py); valid (B, H, W) bool (post SAR valid); label (B, H, W) int64 schema codes (0 D, 1 O, 2 N, 3 W,
255 U); obs, cover, refwater (B, H, W) int64; dprime, dprime_vh (B, H, W) float32 signed VV / VH d' (positive =
darker than the archive; NaN -> 0) and dprime_valid, dprime_vh_valid (B, H, W) bool; geom (B, H, W) int64 terrain
layover (1) / shadow (2) bits (0 without terrain); hand, slope (B, H, W) float32 (NaN -> 0) and terrain_valid;
dem (B, 1, H, W) metres minus the tile median (NaN -> 0); dem_abs (B, 1, H, W) absolute metres (NaN -> 0; valid where
terrain_valid) when the model needs 'dem_abs'; frames (B, K, 2, H, W) and frames_valid (B, K) when it needs
'archive_frames'; raw (B, 6, H, W) un-normalised dB when it needs 'raw'; rung, r3 (B, H, W) int64 (255 no data)
and lfdr_w (B, H, W) float32 under the need 'evidence' (training losses and logs only); asserts, dataset_id, index,
protocol (B,) int64 (protocol: index in data.dataset.LABEL_SOURCES); evaluation batches add pad (B, 4) int64 = (top,
left, height, width).

The modules import torch only where they need it (dataset, sampler); importing the package is cheap.
"""
