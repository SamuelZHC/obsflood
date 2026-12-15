"""Labels: what a label asserts and what the SAR can observe.

interface      D/O/N/W/U codes from water masks, the targets a label supports (W, N, NR), the amodal trust table
observability  label-free d' (archive-normalised darkening), obs strata, land cover and reference water ('derived')
cems           CEMS rapid-mapping products of development activations: download behind a deny-list, strict
               parsing, rasterisation ('cems' layer) and provenance (tables/provenance.csv)
twins          tiles of different datasets labelling the same ground (tables/twins.csv), C2S-MS self-twins
cli            'labels derive | cems | twins --scope'

Importing the package is cheap; the modules import heavy optional packages (pyshp, rasterio) where they need them.
"""
