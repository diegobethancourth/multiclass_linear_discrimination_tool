Repeat of the WS3 Test evaluation in the WS2 environment (Python 3.13, scikit-learn 1.9.1), run 2026-12-02
with WS3's own program, unchanged:

    python code/03_final_evaluation.py --partition test --confirm-locked

Compared with outputs/ws3/results: F1_overall_test, F2_per_class_test, F3_confusion_matrix_test,
F5_mcnemar_test and test_predictions are identical (all 2,032 row-level predictions match).
evaluation_audit.json shows no version warnings. Nothing was refit or tuned; no decision used Test.
