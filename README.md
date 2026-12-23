# WellLog

WellLog is an engineering analysis prototype for automated wireline depth alignment and quality control. It executes the original `data.py` algorithm and presents its calculated collar matches, correction models, held-out validation results and QC flags in a Streamlit dashboard.

## Engineering problem

Repeat wireline passes can contain depth offsets caused by tool motion, depth references and acquisition conditions. A depth shift can make equivalent formations appear different even when the underlying measurements are comparable. WellLog uses Casing Collar Locator (CCL) events as discrete depth markers and Gamma Ray (GR) as an independent log for alignment validation.

## Methodology

The protected algorithm in `data.py` loads two DLIS logging passes, cleans sentinel depth values, finds their overlapping interval and detects CCL peaks above its existing threshold. Collars are paired by sequence and the observed correction is reference depth minus repeat depth. It then evaluates a global median correction, a linear regression correction, local interpolation, and leave-one-collar-out validation for the baseline and each correction model.

Gamma Ray Pearson correlation is calculated over the algorithm’s valid common interval, including its existing large-gap exclusion. Collars whose local held-out error exceeds the algorithm’s existing QC threshold are flagged for review. The dashboard does not add or silently change algorithmic thresholds.

## Application architecture

`engine.py` is an execution adapter. Because the original script has a fixed input filename and top-level plotting, the adapter copies it and the uploaded file into a temporary directory, runs it, extracts the resulting DataFrames and scalar metrics, and removes the temporary directory. `app.py` renders the extracted results with Streamlit and Plotly. `data.py` is intentionally unchanged.

## Inputs and outputs

The uploader accepts `.DLS` and `.DLIS` files, including uppercase extensions. The algorithm requires two logging passes with `DEPTH`, `GR` and `CCL` channels. The dashboard exports corrected repeat measurements while retaining original `DEPTH`, corrected depths, `GR` and `CCL`, plus model-performance and collar/QC CSV files.

## Installation and execution

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py
```

The local `WESTMEREENIE18SBT.DLS` file is a development fixture and is ignored by Git. Raw oilfield data should only be published with verified redistribution permission.

## Validation and limitations

Validation is performed by the original leave-one-out collar procedure. Results from one well do not establish universal performance across different wells, logging tools or operating conditions. Unsupported channel layouts, corrupted files, insufficient or mismatched collars, invalid depths and non-overlapping passes are reported as analysis errors. WellLog is an engineering analysis prototype, not a certified commercial wireline interpretation system.

The local `WESTMEREENIE18SBT.DLS` fixture reproduced 8 matched collars and 1 QC flag during release testing. Held-out RMSE was 11.11 cm for the baseline, 7.13 cm for global, 7.50 cm for linear and 6.76 cm for local correction. Gamma Ray correlation was 0.9752 baseline, 0.9843 global, 0.9858 linear and 0.9846 local. These are fixture-specific results, not a general performance claim. Dataset attribution is not asserted because the provenance of the local fixture has not been independently verified.
