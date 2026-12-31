# Inductive 24-hour landmark evaluation

The original graph experiment masked validation/test labels but used a single
graph. Here the training, validation and test graphs are physically separated
for each of the original ten patient folds. The three inward-only template
variants (SPHN timestamps, CARE-SM timestamps, compiled CARE-SM) keep their
existing layer depths and model settings. Shared value/class nodes never
receive patient messages; the runner rejects shared-subject or cross-patient
triples. Thus inference on a split cannot use other patients' features via
shared nodes. This implementation does not cover bidirectional SPHN 2026.1
or the ontology hierarchy arms.

Train-only distinct literal statistics and train-observed fixed shared term
embeddings are reused on validation/test. Unknown shared terms use zero
vectors, and an unseen relation fails closed. These changes, and fold-local
random initialization, differ from the published transductive configuration;
differences should not be attributed uniquely to graph partitioning.

Run inside the authorised MIMIC-IV environment with the existing repro
Python/GPU dependencies and derived 24-hour template graphs:

    PYTHONPATH=repro python -m unittest discover -s repro/tests -p 'test_inductive.py'
    EPOCHS=2 RUN_FOLDS=1 bash followup/kg/inductive_runs.sh
    bash followup/kg/inductive_runs.sh

The first command tests graph isolation and train-only transformations. The
second is a smoke run (different run names); the third is the full experiment.
Inspect logs for failures, and do not interpret incomplete folds. Defaults
use ~/mimic-iv/derived/graphs_L24 and ~/mimic-iv/derived/inductive/results.
No per-patient predictions, IDs, class counts or data are written by the runner.
Only transfer reviewed aggregate metrics under applicable data use rules.

From the repository root:

    python followup/kg/aggregate_inductive.py ~/mimic-iv/derived/inductive/results followup/results/mimic24 ~/mimic-iv/derived/inductive/summary.json

The summary compares every inductive variant to the existing 24-hour
transductive counterpart and gradient boosting via paired corrected
resampled t intervals. This comparison uses the same fold order, but is a
sensitivity analysis rather than a controlled isolation-only ablation.
Validate the full neural training run before any manuscript claims.
