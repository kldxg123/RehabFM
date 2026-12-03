# Revision reproducibility supplement

This directory adds executable public-data examples and statistical checks to the descriptor multitask study. The original study code remains in `studies/descriptor_multitask`.

## Run the summary audit

Install NumPy, then run from this directory:

```sh
python verify_public_results.py
```

The audit checks all release file hashes and reconstructs the two HAPT paired 95% intervals from nine volunteer-level sufficient summaries. Three readout seeds are averaged within each window before volunteers are resampled. It reproduces the 10,000-draw percentile bootstrap with seed 20261124. The original six-source and EEG interval endpoints are preserved as archived estimates. Their paired intervals require the registered predictions for independent reconstruction.

## Run from public raw recordings

`gaitpdb_public/` contains a portable raw-force descriptor extractor, the runnable 300-tree example, dependency requirements, executed aggregate metrics and a descriptor-agreement receipt. See its README for the official version, download command, grouping and eligibility rules. This demonstration uses its own participant-code split and reproduces 61/84 record decisions and 25/39 participant-code votes. Its endpoint and split differ from the submitted task.

## Released evidence

* `public_cohort_summaries/` contains only public-source aggregate results. The HAPT volunteer codes are table pseudonyms. No signal samples, window-level labels or fitted estimators are included.
* `public_source_input_geometry.csv` reports source widths, selected widths, padding and index digests for the external task adapters. Column slots retain source-specific order. Anatomical naming requires the source schema; equal slots do not establish physiological correspondence.
* `recorded_environment.json` records the executed study environment. It is an observation, not a requirement to use an unavailable future package version. The NumPy audit uses standard current NumPy operations.

The HAPT frozen-random comparison was performed after inspecting that same cohort in the registered last-block experiment. The random backbone was initialized once with seed 0 and kept frozen for all three tree seeds. The `random_last` adaptation control updates the third block. E4 `random_token` changes only the task embedding. The eleven archived comparisons retain their source directions, including EEG pretrained-minus-target-only and six-source target-only-minus-pretrained.

Full-budget gains over frozen random features and statistics alone are supported on the six-source fixed benchmark. HAPT and EEG frozen-feature intervals permit gains and losses. The tested last-block adaptation schedule reduced accuracy on all three full-budget comparisons. Source-level identity linkage, undisclosed individual inputs and complete historical search-time records remain outside what these public summaries can establish.

Data terms remain those of the original sources. GaitPDB is attributed in its example README. HAPT is the UCI Human Activities and Postural Transitions dataset, DOI 10.24432/C54G7M, CC BY 4.0. This release makes no grant over third-party recordings. Code follows the containing repository's terms and third-party notices.
