# RENOIR workflows

This repository contains code and configuration for interface prediction and
thermal-field reconstruction, with workflows for low through high heat-flux
conditions, model comparisons, and associated analyses. See the
[workflow and interpretation notes](docs/WORKFLOW_SCOPE.md).

This is a **code-only** release. It does not include experimental datasets,
sample measurements, prediction arrays, saved results, trained models,
checkpoints, or pickle files. Training and inference require compatible
external inputs; inference with a trained model also requires weights obtained
or trained separately. Supplying inputs and retraining does not guarantee an
exact reconstruction of archived results.

## Install and inspect

Use Python 3.10 or newer from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

The main command-line help does not require a dataset or weights:

```bash
python -m renoir_pipeline tr --help
python -m renoir_pipeline thermal --help
python -m renoir_pipeline interpolation --help
```

The TR workflow covers preparation, training and autoregressive prediction.
The thermal workflow contains TR-to-IR and IR-to-heat-flux stages; the
interpolation workflow combines predictions for endpoint conditions. Inputs,
checkpoint paths, physical coordinates and output destinations must be supplied
for the corresponding operations. Models produced by training are local
outputs and are not included here.

Interpolation commands require the physical coordinates of the endpoints and
target. Training the signed net heat-flux model requires `--reference-flux`.
Values supplied at runtime may be recorded in local output metadata; keep
those outputs private if the values are confidential.

The analysis code covers footprint-birth candidates and void statistics,
model comparison, the LDC operator control, and the analytic Poiseuille
reference generator. Some historical
analysis scripts also refer to files and paths from the original research
workspace, including helpers that are not included here; they require
adaptation before use outside that workspace.

## Interpreting results

Footprint diameters are two-dimensional mask measurements; a physical
conversion requires an independently verified TR pixel calibration. Archived
predictions and reported numbers cannot be independently reproduced from this
repository alone because the external measurements, selected weights and,
for some results, original dense trajectories are not included. See
[the workflow and interpretation notes](docs/WORKFLOW_SCOPE.md).

No project-wide software license has been selected. The presence of this code
does not itself grant redistribution rights for experimental data, trained
weights, or third-party materials.
