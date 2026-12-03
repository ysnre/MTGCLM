# MTGCLM v1.4 — release notes

Station-trained cloud mask for Meteosat Third Generation FCI over Türkiye. This release corresponds to the submitted
manuscript and supersedes v1.3. Zenodo archive (all versions): https://doi.org/10.5281/zenodo.24112649 — this version:
https://doi.org/10.5281/zenodo.24785858

## New since v1.3 (second internal review, 27 Nov – 1 Dec 2026)
- Nested seed-and-block bootstrap for paired differences (`seed_nested_boot.py`), with four further training seeds for the
  input-contrast models (`artifacts_v3_seeds/`; main tables keep three seeds).
- Product coverage bias (`coverage_bias.py`), profile of METAR clear reports removed by the label policy
  (`removed_metar_profile.py`), breakdown by station elevation, coast, slope and land cover (`surface_breakdown.py`;
  ESA WorldCover 2021 reduced to the model grid in Google Earth Engine, not redistributed), shared product cache
  (`ref_rows_cache.py`).
- Independent snow analysis test with the daily 1-km IMS snow and ice analysis (`ims_snow_test.py`; IMS files from NSIDC
  G02156, not redistributed) and an exploratory pixel snow-signature diagnostic (`snow_signature_pixels.py`).
- Radar mechanism: echo at the station pixel versus detection of cloudy reports (`radar_mechanism.py`).
- Pre-registration of every new analysis in `docs/revizyon_onkayit.md` before it was run.

## Zenodo record (v1.4)
- As v1.3 (row index, splits, run results, analysis tables, three weights, cloud occurrence frequency maps), plus the
  results of seeds 4–7 (`results/artifacts_v3_seeds/`) and the new analysis tables. The sampled pixel values of the
  snow-signature diagnostic are not included (they contain FCI radiances).

## Data
Unchanged from v1.3: no original data values are redistributed. Contains modified EUMETSAT Meteosat data (2025–2026).
