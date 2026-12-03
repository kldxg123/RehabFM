# Gait in Parkinson's Disease: raw force recordings to a patient-grouped readout

Download the public [Gait in Parkinson's Disease version 1.0.0](https://physionet.org/content/gaitpdb/1.0.0/) dataset (Hausdorff, DOI 10.13026/C24H3N) from PhysioNet. The repository lists the Open Data Commons Attribution License v1.0 and provides the required PhysioNet citation. No hospital data, weights, preprocessing caches or fixed-benchmark manifests are needed.

## Run

In a Python 3.11 environment, from the directory containing this README:

```sh
python -m pip install -r requirements.txt
wget -r -N -c -np https://physionet.org/files/gaitpdb/1.0.0/
python run.py physionet.org/files/gaitpdb/1.0.0 expected_run.json
```

An existing raw directory containing the 306 trial files and SHA256SUMS.txt works as the first argument. Choose a new output filename for each run. The command validates each raw recording against the source manifest, rebuilds the descriptors, trains 300 ExtraTrees on the training records and writes summary metrics. aggregate.json is the executed run. Class 0 is a control and class 1 is Parkinson's disease; matrix rows are reference classes.

## What the example reproduces

The published recordings contain 16 individual force channels and two whole-foot force totals at 100 Hz. The source adapter reads the left- and right-foot totals (columns 18 and 19 counting the time column as 1). Complete 5-s windows are standardized per channel within each recording. The first 12 windows supply ordered amplitude, adjacent-difference, window-dynamics, spectral, channel-correlation and trajectory summaries. The 341-value descriptor uses the source project's spatial extractor for these two channels. Independent comparison with the original force adapter and spatial extractor found exact float32 agreement on all 285 eligible recordings (341 values each, maximum absolute difference 0; descriptor_check.json). There is no label-dependent operation before the split.

For this demonstration, complete study/cohort/participant filename prefixes define groups. An exact duplicate feature vector is retained once within a code. If the same vector appears under distinct codes, all records from all implicated codes are excluded before splitting. This check identifies exact duplicates; it does not provide demographic linkage or detect all near-duplicates. The study/cohort/subject grouping is stronger than grouping by a bare numeric suffix in the historical adapter. We allocate 25% of the remaining codes to the test set with class stratification, seed 20261202. Each test code contributes a patient-code majority vote, with ties resolved to control.

Of 306 files, 21 were shorter than 60 s. Three descriptor rows repeated an earlier row. Excluding all four codes implicated in cross-code repeats removed six additional unique rows, leaving 276 records. The fresh training split used 192 records from 114 codes. On the remaining 84 records from 39 codes, the classifier predicted 61 records and 25 code-level votes correctly. See aggregate.json for the class-specific errors.

The archived submitted GaitPDB experiment used 3,221 native columns, a different registered split and 63 fixed test records. The public worked example executes one descriptor family and a single-source tree readout on a newly defined split. It cannot reproduce that submitted per-task score or the 22-task shared model.
