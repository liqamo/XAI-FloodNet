# Reporting from existing runs

Once all three models have native and filtered test records for both datasets, run `python -m results.reporting.generate_three_model_final` from the project root. It expects paper_final_gpu_v1 for U-Net and Swin-U-Net and ultralight_final_gpu_v1 for UltraLight. Generated tables may include absolute paths. Review them before sharing. The [public table](../metrics/README.md) omits these paths.

## Earlier two-model workflow

The following utilities default to paper_prelim_v1. They require local artifacts beyond the public CSV.


These utilities are read-only with respect to experimental artifacts. They consume the
saved raw TEST JSON/manifests/predictions and frozen E0--E6 outputs. They never run model
inference or post-processing.

`consolidate_results.py` first checks exact E0/raw confusion counts, dataset/model/sample
identity, shared sample IDs, completeness of all E1--E6 mask sets, and equality between
validation-selected and TEST-recorded frozen parameters. It then writes one 28-row,
16-column table in CSV and JSON plus an integrity report.

`prepare_qualitative.py` repeats those checks and scores every sample using raw and E6
masks over valid pixels only. Per dataset it deterministically chooses four unique cases:

- strong baseline: maximum mean raw IoU across U-Net and Swin-U-Net among flood-containing samples;
- false-positive reduction: maximum summed FP reduction, preferring less TP removal;
- little effect: minimum summed number of changed valid pixels among flood-containing samples;
- failure/trade-off: maximum summed TP removal.

All ties use lexicographically smallest sample ID. Selection writes JSON (including
per-model evidence) and CSV. Figure rendering is opt-in through `--render`; it uses only
manifest-referenced imagery, saved ground truth/valid masks, raw predictions, and E6
predictions. Sentinel-2 RGB is used when available, otherwise Sentinel-1 band 1. A DEM,
slope view, or no terrain panel can be requested. Rendering is intentionally off by
default so candidates can be reviewed before paper figures are created.
