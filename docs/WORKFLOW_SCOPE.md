# Workflow scope and interpretation

This code-only repository covers RENOIR interface prediction and associated
thermal-field reconstruction across low through high heat-flux conditions.
It does not contain experimental datasets, sample measurements, saved
predictions, trained checkpoints, or serialized pickle files. Case labels
identify relative operating conditions; physical values must be supplied
separately when a calculation requires them.

## Workflows

- Prepare experimental bottom-view TR sequences, train phase models and
  generate autoregressive footprint predictions.
- Use TR-to-IR and IR-to-heat-flux stages with compatible external inputs.
- Combine endpoint predictions or model parameters for interpolation and
  extrapolation using user-supplied physical coordinates.
- Run comparisons with FNO and DeepONet, footprint and void-fraction
  analyses, and selected single-phase flow benchmarks.

Thermal output definitions and preprocessing differ by workflow. Consult the
source and configuration for the precise target definition before comparing
numerical values.

## Data and reproduction boundary

Experimental measurements and checkpoint files are not provided. External
inputs must be supplied by a user who has appropriate access and redistribution
rights. Full training or inference cannot start from the code alone. A fresh
run can differ from archived results due to checkpoint selection, random state
and backend differences. Some archived results retained reductions without the
original dense trajectory, so exact trajectory replay is not established.
Some historical analysis scripts refer to original workspace paths and helpers
not included here and require adaptation. Detector defaults should be checked
against the intended analysis settings. Input paths stored in checkpoints may
also need adaptation to the local data location.

## Physical interpretation

An area-equivalent diameter from an 8-connected TR vapor footprint describes
a two-dimensional region on the mask grid. It is not a three-dimensional
bubble departure diameter. Pixel-to-mm conversion requires an independently
verified calibration for the particular TR grid. Likewise, a peak in the
surface-void-fraction spectrum describes fluctuations of that aggregate
signal; it is not automatically the departure frequency of an individual
bubble. Candidate birth counts depend on the detector and tracking context
and are not automatically confirmed physical nucleation events.

No project-wide software license has been selected. Third-party code or data
retain their applicable terms.
