# Data - State of Aadhaar 2019, in-depth survey

This directory should hold the four in-depth-survey CSVs the notebooks use:

| File | Contents |
|---|---|
| `20191118-over-sample-hh.csv` | Household file, over-sampled vulnerable groups |
| `20191118-over-sample-mem.csv` | Member file, over-sampled |
| `20191118-random-sample-hh.csv` | Household file, random sample |
| `20191118-random-sample-mem.csv` | Member file, random sample |

## Status: not bundled, original links dead

The files are **not** in this repo. They were downloaded in 2021 from a
public S3 bucket; all four links now return **HTTP 404** (checked
4 December 2026 with `curl -I`), and no copy of the files exists on disk
anywhere accessible to this repo. Nothing in the notebooks could be re-run
against the real data for that reason, and no sample could be recovered -
the notebooks contain only aggregate outputs (charts, classification
reports), no raw rows.

## How to obtain the originals

The survey itself is public. The State of Aadhaar 2019 edition was run by
Dalberg (anchored by Dalberg, with Omidyar Network India and IDinsight
behind the initiative; Kantar Public conducted the fieldwork, July–
September 2019). The raw dataset of 167,000+ households was released as a
free public dataset:

- Data dashboard and dataset: <https://dalberg.com/stateofaadhaar/data-dashboard/>
- Reports page: <https://dalberg.com/stateofaadhaar/download-reports/>
- Contact for the dataset: `info@stateofaadhaar.in`

Ask for the **in-depth survey** files (the four `20191118-*.csv` files
above: over-sample and random-sample, household and member). The pulse
survey (147,868 households) is a different, larger file set and is not what
these notebooks use.

## About the survey

- **Pulse survey:** 147,868 households, 28 states and union territories,
  10–15 minutes.
- **In-depth survey (this repo):** 19,209 households, 16 states + 1 union
  territory, 45–60 minutes, stratified random sampling with deliberate
  over-sampling of vulnerable groups.
- Key columns used here: `xr_has_aadhaar` (target), `zh_state`,
  `zh_state_district`, `xr_gender_final`, `zr_elderly`, `zh_homeless`,
  `zh_laborer`, `zh_migrant_laborer`, `zr_third_gender`,
  `zh_secc_classification`, `zh_caste`, `zh_religion`, school-admission
  Aadhaar columns, and age buckets `zr_age_bucket1`–`zr_age_bucket4`.

## Once you have the files

Place the four CSVs in this directory and run either notebook, or:

```bash
python -m scripts.run_comparison
```

No other setup is needed - the loader checks for all four files and fails
with a clear message if any is missing.
