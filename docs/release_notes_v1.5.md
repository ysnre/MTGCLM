# MTGCLM v1.5 — release notes

Station-trained cloud mask for Meteosat Third Generation FCI over Türkiye. This release corresponds to the submitted
manuscript and supersedes v1.4. Zenodo archive (all versions): https://doi.org/10.5281/zenodo.24112649 — this version:
https://doi.org/10.5281/zenodo.25894348

## New since v1.4 (December 2026)
- Pre-registrations: `docs/onkayit_katman2.md` (analyses R21–R27) and `docs/onkayit_ileriye_donuk.md` (evaluation on
  July–November 2026 with frozen models, thresholds and label policy; SHA-256 checksums of the weights).
- Leave-own-station-out evaluation of the AWOS fields (R21, `awos_leave_own_out.py`).
- Distance to the training stations, temporal buffer, one label per station and hour, out-of-fold comparison with the
  products on all 183 days, temporal agreement and IMS snow at the stations (R22–R27, `revision2_analyses.py`).
- Exploratory check of the IMS snow analysis against the FCI snow signature (`ims_fci_check.py`).
- Corrected count of the label stations: 179 distinct stations, 132 of them used (`station_counts.py`).

## Zenodo record (v1.5)
- As v1.4 (row index, splits, run results including seeds 4–7, analysis tables, three weights, cloud occurrence frequency
  maps), plus the new analysis tables `awos_leave_own_out`, `station_distance`, `station_distance_bins`, `block_buffer`,
  `one_label_per_hour`, `products_cv_oof`, `temporal_agreement`, `ims_station_snow`, `ims_fci_check` and
  `station_counts`. Models, splits and maps are unchanged.

## Data
Unchanged from v1.4: no original data values are redistributed. Contains modified EUMETSAT Meteosat data (2025–2026).
