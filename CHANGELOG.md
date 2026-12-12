# Changelog

## Research release — Recursive Predictive-State Memory

- Added RPSM as the default architecture with a recurrent predictive core, bounded adaptive key/value basis, residual ring, confidence signal, and forkable state.
- Added causal full-context predictive-closure distillation and basis-occupancy regularization.
- Added finite-candidate counterexample search and bounded correction insertion.
- Added paired counterfactual branching dataset and shared-prefix branch execution/training.
- Added streaming continuation with explicit memory state.
- Preserved MOSAIC and Predictive Posterior Memory as selectable baselines.
- Updated training CLI, checkpoint metadata, README, research notes, and benchmark report.
- Added integration tests for branch isolation and counterfactual training.

## Previous research iterations

Earlier MOSAIC and PPM components remain in the repository as baselines and historical research artifacts. See repository history for earlier changes.
