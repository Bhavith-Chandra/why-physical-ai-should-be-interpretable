# Changelog

## 1.0.0 (2026-11-30)

Initial public release accompanying the paper.

- Pendulum world-model experiments: 5 seeds × 2 training conditions
- Probe, intervention, planner and runtime-monitor analyses
- Triangulation suite and executable claim validation (21 claims)
- Paper source in two layouts (preprint and NeurIPS)

### Corrections made before release

- Weight initialization is now seeded before model construction. An earlier run seeded only the batch order; it is kept in `code/results_unseeded_init/` as an independent replication.
- The angle-readout error is reported as measured (about 1.7 mrad on ground-truth frames), not as exact.
