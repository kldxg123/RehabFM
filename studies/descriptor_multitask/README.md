# Descriptor-based multitask rehabilitation classification

This directory accompanies the three-figure BioScience Trends manuscript. The repository root and v0.1.1 describe the earlier waveform/coordinate encoder and its 58.00% hybrid result. The current study selects and scales task-specific native descriptors on fitting data and sends descriptor blocks through a shared Transformer or residual MLP. OOF-selected readouts combine neural and statistical predictions. These are separately trained designs.

Run `python studies/descriptor_multitask/check_counts.py` from the repository root with Python 3 to recount the two pooled accuracies and per-task outcomes against adapted ExtraTrees. Table 1 task counts, Table 2 comparisons, Table 3 controls, Table 4 transfer budgets and Table 5 paired intervals are in `results/`. In verified_aggregates.json, summary pairs give external records correct and in-house patients correct. Figure 1 illustrates the archived model implementations. Figures 2 and 3 use the respective classification and transfer aggregates.

## Reproduction scope

The Python sources are study snapshots with machine-specific absolute paths replaced by environment variables. Set REHABFM_STUDY_ROOT, REHABFM_PSUL_ROOT and REHABFM_PSUL_CACHE only when using an authorized copy of the original study layout. The snapshots retain the study's module imports, private fold inputs, frozen contracts, and intermediate-model dependencies. They document model fitting and inference. A complete raw-data replay requires additional inputs and environment setup. The public counts check does not refit models, validate patient identities or reconstruct group-bootstrap intervals.

The fixed benchmark had been inspected during development. Transfer to the six held-out sources used labeled target training groups with a frozen backbone. Clinical data, record-level predictions, patient identifiers, trained weights and optimizer states are excluded.
