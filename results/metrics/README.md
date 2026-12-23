# Native test metrics

[native_test.csv](native_test.csv) contains seven variants for each of three models on two datasets. The source was the local three-model report in `outputs/reporting/three_model_final_v1/postprocessing_three_model_comparison.csv`. The public table replaces absolute source paths with run IDs. E0 comes from each model's `evaluation/test_metrics.json`. Filtered rows correspond to `outputs/postprocessing/<dataset>/<run>/test_application/test_results.json`.

Deltas use the matching E0 as reference. False-positive reduction is a percentage of E0 false positives. Recall change is an absolute difference. Empty baseline delta fields have no comparison. See [results](../../docs/results.md) and [filter definitions](../../docs/postprocessing.md).

Run `python -m unittest discover -s tests -p "test_published_metrics.py"` from the repository root to verify completeness and metric arithmetic with Python alone. This does not rerun inference.
